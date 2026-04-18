import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_M * grid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(grid_m - first_pid_m, GROUP_M)

    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if EVEN_K:
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
            a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
            acc += tl.dot(a, b)
    else:
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            )
            acc += tl.dot(a, b)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _bias_add_1d_kernel(
    c_ptr,
    bias_ptr,
    M,
    N,
    stride_cm,
    stride_cn,
    stride_bias,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    bias = tl.load(bias_ptr + offs_n * stride_bias, mask=offs_n < N, other=0.0)
    c = tl.load(c_ptrs, mask=mask, other=0.0)
    tl.store(c_ptrs, c + bias[None, :], mask=mask)


def _supported_dtype(dtype: torch.dtype) -> bool:
    return dtype in (torch.float16, torch.bfloat16, torch.float32)


def _has_negative_stride(x: torch.Tensor) -> bool:
    return any(s < 0 for s in x.stride())


def _select_config(M: int, N: int, K: int, dtype: torch.dtype):
    if dtype == torch.float32:
        if M <= 32 and N <= 32:
            return dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=2)
        if M >= 128 and N >= 128:
            return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
        if M >= 128 and N >= 64:
            return dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
        if M >= 64 and N >= 128:
            return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
        if M <= 32:
            return dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=2)
        if N <= 32:
            return dict(BLOCK_M=64, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=2)
        return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)

    if M <= 32 and N <= 32:
        return dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=3)
    if M >= 128 and N >= 128:
        return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=8, num_stages=3)
    if M >= 128 and N >= 64:
        return dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)
    if M >= 64 and N >= 128:
        return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)
    if M <= 32:
        return dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=4)
    if N <= 32:
        return dict(BLOCK_M=64, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=4)
    return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=4)


def _matmul_triton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    M, K = a.shape
    Kb, N = b.shape
    if K != Kb:
        raise RuntimeError(f"incompatible shapes: {a.shape} and {b.shape}")

    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    if M == 0 or N == 0 or K == 0:
        return out.zero_()

    cfg = _select_config(M, N, K, a.dtype)
    grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]),)

    _matmul_kernel[grid](
        a,
        b,
        out,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=cfg["BLOCK_M"],
        BLOCK_N=cfg["BLOCK_N"],
        BLOCK_K=cfg["BLOCK_K"],
        GROUP_M=cfg["GROUP_M"],
        EVEN_K=(K % cfg["BLOCK_K"] == 0),
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out


def _bias_add_1d_triton_(out: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    M, N = out.shape
    grid = (triton.cdiv(M, 32), triton.cdiv(N, 128))
    _bias_add_1d_kernel[grid](
        out,
        bias,
        M,
        N,
        out.stride(0),
        out.stride(1),
        bias.stride(0),
        BLOCK_M=32,
        BLOCK_N=128,
        num_warps=4,
        num_stages=2,
    )
    return out


def run(*inputs):
    if len(inputs) == 2:
        a, b = inputs
        bias = None
    elif len(inputs) == 3:
        a, b, bias = inputs
    else:
        raise TypeError(f"run expects 2 or 3 inputs, got {len(inputs)}")

    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("a and b must be tensors")

    if (
        not a.is_cuda
        or not b.is_cuda
        or a.device != b.device
        or a.ndim != 2
        or b.ndim != 2
        or a.dtype != b.dtype
        or not _supported_dtype(a.dtype)
        or _has_negative_stride(a)
        or _has_negative_stride(b)
    ):
        out = torch.matmul(a, b)
        return out + bias if bias is not None else out

    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.device != a.device or _has_negative_stride(bias):
            out = torch.matmul(a, b)
            return out + bias
        if bias.dtype != a.dtype:
            out = torch.matmul(a, b)
            return out + bias

    out = _matmul_triton(a, b)

    if bias is None:
        return out

    if bias.ndim == 1 and bias.numel() == out.shape[1]:
        return _bias_add_1d_triton_(out, bias)

    return out + bias