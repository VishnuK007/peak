import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    _AUTOTUNE_CONFIGS = [
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
            num_stages=4,
            num_warps=8,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
            num_stages=4,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
            num_stages=4,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
            num_stages=4,
            num_warps=4,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8},
            num_stages=3,
            num_warps=8,
        ),
        triton.Config(
            {"BLOCK_M": 256, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
            num_stages=3,
            num_warps=8,
        ),
    ]

    @triton.autotune(configs=_AUTOTUNE_CONFIGS, key=["M", "N", "K"])
    @triton.jit
    def _bmm_kernel(
        A_ptr,
        B_ptr,
        C_ptr,
        M,
        N,
        K,
        stride_ab,
        stride_am,
        stride_ak,
        stride_bb,
        stride_bk,
        stride_bn,
        stride_cb,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        pid_b = tl.program_id(axis=1)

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

        a_ptrs = (
            A_ptr
            + pid_b * stride_ab
            + offs_m[:, None] * stride_am
            + offs_k[None, :] * stride_ak
        )
        b_ptrs = (
            B_ptr
            + pid_b * stride_bb
            + offs_k[:, None] * stride_bk
            + offs_n[None, :] * stride_bn
        )

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        k_remaining = K
        while k_remaining > 0:
            k_mask = offs_k < k_remaining
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & k_mask[None, :],
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=k_mask[:, None] & (offs_n[None, :] < N),
                other=0.0,
            )
            acc += tl.dot(a, b)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
            k_remaining -= BLOCK_K

        c_ptrs = (
            C_ptr
            + pid_b * stride_cb
            + offs_m[:, None] * stride_cm
            + offs_n[None, :] * stride_cn
        )
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc, mask=c_mask)


def _is_supported_float_tensor(x: torch.Tensor) -> bool:
    return x.is_floating_point() and x.dtype in (torch.float16, torch.bfloat16, torch.float32)


def _can_use_triton_bmm(A: torch.Tensor, B: torch.Tensor) -> bool:
    if not _HAS_TRITON:
        return False
    if A.device.type != "cuda" or B.device.type != "cuda":
        return False
    if A.ndim != 3 or B.ndim != 3:
        return False
    if A.shape[0] != B.shape[0] or A.shape[2] != B.shape[1]:
        return False
    if A.dtype != B.dtype:
        return False
    if not _is_supported_float_tensor(A) or not _is_supported_float_tensor(B):
        return False
    return True


def _bmm_triton_forward(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    batch, M, K = A.shape
    _, _, N = B.shape

    if batch == 0 or M == 0 or N == 0:
        return torch.empty((batch, M, N), device=A.device, dtype=A.dtype)
    if K == 0:
        return torch.zeros((batch, M, N), device=A.device, dtype=A.dtype)

    C = torch.empty((batch, M, N), device=A.device, dtype=A.dtype)

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        batch,
    )

    _bmm_kernel[grid](
        A,
        B,
        C,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        A.stride(2),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        C.stride(0),
        C.stride(1),
        C.stride(2),
    )
    return C


class _BMMFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        use_triton = _can_use_triton_bmm(A, B)
        ctx.use_custom_backward = A.is_floating_point() and B.is_floating_point() and not A.is_complex() and not B.is_complex()
        if ctx.use_custom_backward and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            ctx.save_for_backward(A, B)

        if use_triton:
            return _bmm_triton_forward(A, B)
        return torch.bmm(A, B)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.use_custom_backward:
            return None, None

        A, B = ctx.saved_tensors
        grad_A = grad_B = None

        if ctx.needs_input_grad[0]:
            grad_A = torch.bmm(grad_output, B.transpose(1, 2))
        if ctx.needs_input_grad[1]:
            grad_B = torch.bmm(A.transpose(1, 2), grad_output)

        return grad_A, grad_B


class ModelNew(nn.Module):
    """
    Performs batched matrix multiplication (C = A * B) where A, B, and C have the same batch dimension.
    """

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        if A.is_complex() or B.is_complex():
            return torch.bmm(A, B)
        return _BMMFunction.apply(A, B)


__all__ = ["ModelNew"]