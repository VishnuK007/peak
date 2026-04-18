import torch
import triton
import triton.language as tl

__all__ = ["run"]


def _baseline(a, b, bias=None):
    out = torch.matmul(a, b)
    return out if bias is None else out + bias


def _can_use_triton(a, b):
    if not (torch.is_tensor(a) and torch.is_tensor(b)):
        return False
    if a.device.type != "cuda" or b.device.type != "cuda":
        return False
    if a.device != b.device:
        return False
    if a.ndim != 2 or b.ndim != 2:
        return False
    if a.shape[1] != b.shape[0]:
        return False
    if a.dtype != b.dtype:
        return False
    if a.dtype not in (torch.float16, torch.bfloat16):
        return False
    if any(s < 0 for s in a.stride()) or any(s < 0 for s in b.stride()):
        return False
    if a.dtype == torch.bfloat16:
        major, _ = torch.cuda.get_device_capability(a.device)
        if major < 8:
            return False
    return True


def _bias_is_fusable(bias, out_dtype, n):
    if bias is None or not torch.is_tensor(bias):
        return False
    if bias.device.type != "cuda":
        return False
    if bias.ndim != 1:
        return False
    if bias.dtype != out_dtype:
        return False
    if bias.numel() != n:
        return False
    if any(s < 0 for s in bias.stride()):
        return False
    return True


def _reduce_grad_to_shape(grad, shape):
    if shape is None:
        return None
    shape = tuple(shape)
    if tuple(grad.shape) == shape:
        return grad
    if len(shape) > grad.ndim:
        raise RuntimeError("Cannot reduce gradient to a higher-rank shape.")
    target = (1,) * (grad.ndim - len(shape)) + shape
    reduce_dims = tuple(i for i, (g, s) in enumerate(zip(grad.shape, target)) if s == 1 and g != 1)
    if reduce_dims:
        grad = grad.sum(dim=reduce_dims, keepdim=True)
    if len(shape) == 0:
        return grad.reshape(())
    if grad.ndim != len(shape):
        grad = grad.reshape(target)
        grad = grad.reshape(shape)
    else:
        grad = grad.reshape(shape)
    return grad


_MATMUL_CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=2),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=2),
]


@triton.autotune(configs=_MATMUL_CONFIGS, key=["M", "N", "K"])
@triton.heuristics({"EVEN_K": lambda args: args["K"] % args["BLOCK_K"] == 0})
@triton.jit
def _matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_bias,
    stride_cm,
    stride_cn,
    OUT_DTYPE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)

    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k_tiles = tl.cdiv(K, BLOCK_K)
    for k_tile in range(0, k_tiles):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
        else:
            k_remaining = K - k_tile * BLOCK_K
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_remaining),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < k_remaining) & (offs_n[None, :] < N),
                other=0.0,
            )
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_n * stride_bias, mask=offs_n < N, other=0.0).to(tl.float32)
        acc += bias[None, :]

    if OUT_DTYPE == 0:
        out = acc.to(tl.float16)
    else:
        out = acc.to(tl.bfloat16)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, out, mask=c_mask)


def _triton_forward(a, b, bias):
    M, K = a.shape
    _, N = b.shape

    if M == 0 or N == 0:
        return _baseline(a, b, bias)

    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    out_dtype = 0 if a.dtype == torch.float16 else 1

    fused_bias = _bias_is_fusable(bias, a.dtype, N)
    bias_arg = bias if fused_bias else c
    bias_stride = bias.stride(0) if fused_bias else 0

    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)

    _matmul_kernel[grid](
        a,
        b,
        c,
        bias_arg,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        bias_stride,
        c.stride(0),
        c.stride(1),
        OUT_DTYPE=out_dtype,
        HAS_BIAS=fused_bias,
    )

    if bias is not None and not fused_bias:
        c = c + bias
    return c


class _TritonMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, bias):
        ctx.has_bias = bias is not None
        ctx.bias_shape = None if bias is None else tuple(bias.shape)
        ctx.save_for_backward(a, b)
        return _triton_forward(a, b, bias)

    @staticmethod
    def backward(ctx, grad_out):
        a, b = ctx.saved_tensors
        grad_a = grad_b = grad_bias = None

        if ctx.needs_input_grad[0]:
            grad_a = torch.matmul(grad_out, b.transpose(0, 1))
        if ctx.needs_input_grad[1]:
            grad_b = torch.matmul(a.transpose(0, 1), grad_out)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = _reduce_grad_to_shape(grad_out, ctx.bias_shape)

        return grad_a, grad_b, grad_bias


def run(*inputs):
    if len(inputs) == 2:
        a, b = inputs
        bias = None
    elif len(inputs) == 3:
        a, b, bias = inputs
    else:
        raise TypeError(f"run expected 2 or 3 inputs, got {len(inputs)}")

    if not _can_use_triton(a, b):
        return _baseline(a, b, bias)

    needs_grad = torch.is_grad_enabled() and (
        a.requires_grad
        or b.requires_grad
        or (torch.is_tensor(bias) and bias.requires_grad)
    )

    if needs_grad:
        return _TritonMatmul.apply(a, b, bias)
    return _triton_forward(a, b, bias)