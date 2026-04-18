import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        ],
        key=["M", "N", "K"],
    )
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
    ):
        pid = tl.program_id(axis=0)

        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)

        pid_in_group = pid % num_pid_in_group
        pid_m = first_pid_m + (pid_in_group % group_size_m)
        pid_n = pid_in_group // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_block in range(0, tl.cdiv(K, BLOCK_K)):
            k_curr = k_block * BLOCK_K + offs_k
            a_ptrs = a_ptr + offs_m[:, None] * stride_am + k_curr[None, :] * stride_ak
            b_ptrs = b_ptr + k_curr[:, None] * stride_bk + offs_n[None, :] * stride_bn

            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & (k_curr[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=(k_curr[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            )

            acc += tl.dot(a, b)

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc, mask=c_mask)


def _can_use_triton_matmul(a: torch.Tensor, b: torch.Tensor) -> bool:
    if not _TRITON_AVAILABLE:
        return False
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
        return False
    if a.device.type != "cuda" or b.device.type != "cuda":
        return False
    if a.device != b.device:
        return False
    if a.dim() != 2 or b.dim() != 2:
        return False
    if a.shape[1] != b.shape[0]:
        return False
    if a.dtype != b.dtype:
        return False
    if a.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if a.numel() == 0 or b.numel() == 0:
        return False
    if any(s < 0 for s in a.stride()) or any(s < 0 for s in b.stride()):
        return False
    return True


def _triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)

    grid = lambda META: (
        triton.cdiv(m, META["BLOCK_M"]) * triton.cdiv(n, META["BLOCK_N"]),
    )

    _matmul_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
    )
    return c


def _dispatch_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if _can_use_triton_matmul(a, b):
        return _triton_matmul(a, b)
    return torch.matmul(a, b)


class _MatmulFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        ctx.set_materialize_grads(False)
        return _dispatch_matmul(a, b)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a, b = ctx.saved_tensors
        grad_a = grad_b = None

        if grad_output is None:
            return None, None

        need_grad_a, need_grad_b = ctx.needs_input_grad

        if a.dim() == 2 and b.dim() == 2:
            if need_grad_a:
                grad_a = _dispatch_matmul(grad_output, b.transpose(0, 1))
            if need_grad_b:
                grad_b = _dispatch_matmul(a.transpose(0, 1), grad_output)
            return grad_a, grad_b

        with torch.enable_grad():
            a_req = a.detach().requires_grad_(need_grad_a)
            b_req = b.detach().requires_grad_(need_grad_b)
            out = torch.matmul(a_req, b_req)
            grads = torch.autograd.grad(
                out,
                [x for x, need in ((a_req, need_grad_a), (b_req, need_grad_b)) if need],
                grad_outputs=grad_output,
                allow_unused=True,
            )

        idx = 0
        if need_grad_a:
            grad_a = grads[idx]
            idx += 1
        if need_grad_b:
            grad_b = grads[idx]

        return grad_a, grad_b


class ModelNew(nn.Module):
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return _MatmulFunction.apply(A, B)