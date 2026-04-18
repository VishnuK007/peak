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
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=8, num_stages=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=8, num_stages=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=8, num_stages=4),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _bmm_kernel(
        A_ptr,
        B_ptr,
        C_ptr,
        batch,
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

        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_batch = num_pid_m * num_pid_n

        batch_id = pid // num_pid_in_batch
        pid_in_batch = pid % num_pid_in_batch

        group_size = GROUP_M * num_pid_n
        group_id = pid_in_batch // group_size
        first_pid_m = group_id * GROUP_M
        group_m_size = tl.minimum(num_pid_m - first_pid_m, GROUP_M)

        pid_m = first_pid_m + (pid_in_batch % group_m_size)
        pid_n = (pid_in_batch % group_size) // group_m_size

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = (
            A_ptr
            + batch_id * stride_ab
            + offs_m[:, None] * stride_am
            + offs_k[None, :] * stride_ak
        )
        b_ptrs = (
            B_ptr
            + batch_id * stride_bb
            + offs_k[:, None] * stride_bk
            + offs_n[None, :] * stride_bn
        )

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, tl.cdiv(K, BLOCK_K)):
            k_offsets = k0 * BLOCK_K + offs_k
            a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (k_offsets[None, :] < K), other=0.0)
            b = tl.load(b_ptrs, mask=(k_offsets[:, None] < K) & (offs_n[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c = acc.to(tl.float32)
        c_ptrs = (
            C_ptr
            + batch_id * stride_cb
            + offs_m[:, None] * stride_cm
            + offs_n[None, :] * stride_cn
        )
        tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def _can_use_triton(A: torch.Tensor, B: torch.Tensor) -> bool:
    if not _HAS_TRITON:
        return False
    if not (A.is_cuda and B.is_cuda):
        return False
    if A.dim() != 3 or B.dim() != 3:
        return False
    if A.shape[0] != B.shape[0] or A.shape[2] != B.shape[1]:
        return False
    if A.dtype != B.dtype:
        return False
    if A.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        return False
    return True


def _bmm_triton(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    batch, M, K = A.shape
    _, Kb, N = B.shape
    if K != Kb:
        raise RuntimeError("Incompatible shapes for batched matrix multiplication")

    A_ = A.contiguous()
    B_ = B.contiguous()
    C = torch.empty((batch, M, N), device=A_.device, dtype=torch.float32)

    grid = lambda META: (batch * triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)

    _bmm_kernel[grid](
        A_,
        B_,
        C,
        batch,
        M,
        N,
        K,
        A_.stride(0),
        A_.stride(1),
        A_.stride(2),
        B_.stride(0),
        B_.stride(1),
        B_.stride(2),
        C.stride(0),
        C.stride(1),
        C.stride(2),
    )
    return C


class ModelNew(nn.Module):
    """
    Performs batched matrix multiplication (C = A * B) where A, B, and C have the same batch dimension.
    """

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        if _can_use_triton(A, B):
            return _bmm_triton(A, B)
        return torch.bmm(A, B)