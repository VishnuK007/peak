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
    @triton.jit
    def _bmm_kernel(
        A,
        B,
        C,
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
        USE_FP32: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        bid = tl.program_id(axis=1)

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
            A
            + bid * stride_ab
            + offs_m[:, None] * stride_am
            + offs_k[None, :] * stride_ak
        )
        b_ptrs = (
            B
            + bid * stride_bb
            + offs_k[:, None] * stride_bk
            + offs_n[None, :] * stride_bn
        )

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            k_mask = offs_k < K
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

            if USE_FP32:
                if ALLOW_TF32:
                    acc = tl.dot(a, b, acc, input_precision="tf32")
                else:
                    acc = tl.dot(a, b, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)

            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
            offs_k += BLOCK_K

        c = acc if C.dtype.element_ty == tl.float32 else acc.to(C.dtype.element_ty)

        c_ptrs = (
            C
            + bid * stride_cb
            + offs_m[:, None] * stride_cm
            + offs_n[None, :] * stride_cn
        )
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, c, mask=c_mask)


def _can_use_triton_bmm(A: torch.Tensor, B: torch.Tensor) -> bool:
    if not _TRITON_AVAILABLE:
        return False
    if not (A.is_cuda and B.is_cuda):
        return False
    if A.device != B.device:
        return False
    if A.layout != torch.strided or B.layout != torch.strided:
        return False
    if A.dim() != 3 or B.dim() != 3:
        return False
    if A.shape[0] != B.shape[0] or A.shape[2] != B.shape[1]:
        return False
    if A.dtype != B.dtype:
        return False
    if A.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if A.dtype == torch.bfloat16:
        major, _ = torch.cuda.get_device_capability(A.device)
        if major < 8:
            return False
    return True


def _bmm_triton(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    batch, M, K = A.shape
    _, _, N = B.shape

    if batch == 0 or M == 0 or N == 0:
        return torch.bmm(A, B)

    C = torch.empty((batch, M, N), device=A.device, dtype=A.dtype)

    if A.dtype == torch.float32:
        block_m, block_n, block_k = 64, 64, 32
        num_warps, num_stages = 4, 2
        use_fp32 = True
        allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    else:
        block_m, block_n, block_k = 64, 128, 32
        num_warps, num_stages = 4, 2
        use_fp32 = False
        allow_tf32 = False

    grid = (
        triton.cdiv(M, block_m) * triton.cdiv(N, block_n),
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
        USE_FP32=use_fp32,
        ALLOW_TF32=allow_tf32,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=8,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return C


class ModelNew(nn.Module):
    """
    Performs batched matrix multiplication (C = A * B) where A, B, and C have the same batch dimension.
    """

    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        if _can_use_triton_bmm(A, B):
            return _bmm_triton(A, B)
        return torch.bmm(A, B)