import torch
import torch.nn as nn
import triton
import triton.language as tl
from functools import lru_cache


def _is_dense_batched_contiguous(x: torch.Tensor) -> bool:
    if x.dim() != 3:
        return False
    s0, s1, s2 = x.stride()
    d0, d1, d2 = x.shape
    return s2 == 1 and s1 == d2 and s0 == d1 * d2


def _can_use_triton_bmm(a: torch.Tensor, b: torch.Tensor) -> bool:
    if not (a.is_cuda and b.is_cuda):
        return False
    if a.device != b.device:
        return False
    if a.dim() != 3 or b.dim() != 3:
        return False
    if a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        return False
    if a.numel() == 0 or b.numel() == 0:
        return False
    if a.dtype != b.dtype:
        return False
    if a.dtype not in (torch.float16, torch.bfloat16):
        return False
    if a.requires_grad or b.requires_grad:
        return False
    if any(s < 0 for s in a.stride()) or any(s < 0 for s in b.stride()):
        return False
    if not (_is_dense_batched_contiguous(a) and _is_dense_batched_contiguous(b)):
        return False
    return True


def _should_use_triton_bmm(a: torch.Tensor, b: torch.Tensor) -> bool:
    if not _can_use_triton_bmm(a, b):
        return False

    _, m, k = a.shape
    _, _, n = b.shape

    work = m * n * k

    if work <= 1_048_576:
        return True
    if k <= 128 and work <= 2_097_152 and max(m, n) <= 128:
        return True
    if k <= 256 and work <= 1_572_864 and min(m, n) <= 64:
        return True
    return False


@lru_cache(maxsize=128)
def _select_kernel_config(m: int, n: int, k: int):
    bk = 16 if k <= 32 else 32

    if max(m, n) <= 32:
        return 32, 32, bk, 8, 2, 2
    if n <= 32:
        return 64, 32, bk, 8, 4, 2
    if m <= 32:
        return 32, 64, bk, 8, 4, 2
    if m <= 64 and n <= 64:
        return 64, 64, bk, 8, 4, 2 if k <= 64 else 3
    if n >= 128 and m >= 64:
        return 64, 128, 32, 8, 8, 3
    if m >= 128 and n >= 64:
        return 128, 64, 32, 8, 8, 3
    if n > m and n >= 96:
        return 64, 128, 32, 8, 4, 3
    if m > n and m >= 96:
        return 128, 64, 32, 8, 4, 3
    return 64, 64, 32, 8, 4, 3


@triton.jit
def _bmm_contig_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    FULL_M: tl.constexpr,
    FULL_N: tl.constexpr,
    EVEN_K: tl.constexpr,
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

    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)

    a_batch_ptr = a_ptr + bid * M * K
    b_batch_ptr = b_ptr + bid * K * N
    c_batch_ptr = c_ptr + bid * M * N

    a_ptrs = a_batch_ptr + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = b_batch_ptr + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if EVEN_K:
        if FULL_M:
            if FULL_N:
                for _ in range(0, K, BLOCK_K):
                    a = tl.load(a_ptrs, eviction_policy="evict_first")
                    b = tl.load(b_ptrs, eviction_policy="evict_last")
                    acc += tl.dot(a, b)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K * N
            else:
                n_mask = offs_n < N
                for _ in range(0, K, BLOCK_K):
                    a = tl.load(a_ptrs, eviction_policy="evict_first")
                    b = tl.load(
                        b_ptrs,
                        mask=n_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    acc += tl.dot(a, b)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K * N
        else:
            m_mask = offs_m < M
            if FULL_N:
                for _ in range(0, K, BLOCK_K):
                    a = tl.load(
                        a_ptrs,
                        mask=m_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    b = tl.load(b_ptrs, eviction_policy="evict_last")
                    acc += tl.dot(a, b)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K * N
            else:
                n_mask = offs_n < N
                for _ in range(0, K, BLOCK_K):
                    a = tl.load(
                        a_ptrs,
                        mask=m_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    b = tl.load(
                        b_ptrs,
                        mask=n_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    acc += tl.dot(a, b)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K * N
    else:
        if FULL_M:
            if FULL_N:
                for k_start in range(0, K, BLOCK_K):
                    k_mask = k_start + offs_k < K
                    a = tl.load(
                        a_ptrs,
                        mask=k_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    b = tl.load(
                        b_ptrs,
                        mask=k_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    acc += tl.dot(a, b)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K * N
            else:
                n_mask = offs_n < N
                for k_start in range(0, K, BLOCK_K):
                    k_mask = k_start + offs_k < K
                    a = tl.load(
                        a_ptrs,
                        mask=k_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    b = tl.load(
                        b_ptrs,
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    acc += tl.dot(a, b)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K * N
        else:
            m_mask = offs_m < M
            if FULL_N:
                for k_start in range(0, K, BLOCK_K):
                    k_mask = k_start + offs_k < K
                    a = tl.load(
                        a_ptrs,
                        mask=m_mask[:, None] & k_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    b = tl.load(
                        b_ptrs,
                        mask=k_mask[:, None],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    acc += tl.dot(a, b)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K * N
            else:
                n_mask = offs_n < N
                for k_start in range(0, K, BLOCK_K):
                    k_mask = k_start + offs_k < K
                    a = tl.load(
                        a_ptrs,
                        mask=m_mask[:, None] & k_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    )
                    b = tl.load(
                        b_ptrs,
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_last",
                    )
                    acc += tl.dot(a, b)
                    a_ptrs += BLOCK_K
                    b_ptrs += BLOCK_K * N

    c_ptrs = c_batch_ptr + offs_m[:, None] * N + offs_n[None, :]
    if FULL_M and FULL_N:
        tl.store(c_ptrs, acc, eviction_policy="evict_first")
    else:
        tl.store(
            c_ptrs,
            acc,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
            eviction_policy="evict_first",
        )


def _triton_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    batch, m, k = a.shape
    _, _, n = b.shape

    out = torch.empty((batch, m, n), device=a.device, dtype=a.dtype)
    block_m, block_n, block_k, group_m, num_warps, num_stages = _select_kernel_config(m, n, k)
    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n), batch)

    _bmm_contig_kernel[grid](
        a,
        b,
        out,
        m,
        n,
        k,
        FULL_M=(m % block_m == 0),
        FULL_N=(n % block_n == 0),
        EVEN_K=(k % block_k == 0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def _bmm_dispatch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.dim() == 3 and b.dim() == 3 and a.shape[0] == 1 and b.shape[0] == 1 and a.shape[2] == b.shape[1]:
        return torch.mm(a[0], b[0]).unsqueeze(0)
    if _should_use_triton_bmm(a, b):
        return _triton_bmm(a, b)
    return torch.bmm(a, b)


class ModelNew(nn.Module):
    """
    Performs batched matrix multiplication (C = A * B) where A, B, and C have the same batch dimension.
    """

    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return _bmm_dispatch(A, B)


batch_size = 128
m = 128 * 4
k = 256 * 4
n = 512 * 4


def get_inputs():
    A = torch.rand(batch_size, m, k)
    B = torch.rand(batch_size, k, n)
    return [A, B]


def get_init_inputs():
    return []