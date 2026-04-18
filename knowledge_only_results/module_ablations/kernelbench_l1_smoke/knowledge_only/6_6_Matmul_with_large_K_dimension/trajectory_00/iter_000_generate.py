import torch
import torch.nn as nn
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
):
    pid = tl.program_id(0)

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

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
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
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        offs_k += BLOCK_K

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _matmul_splitk_partial_kernel(
    a_ptr,
    b_ptr,
    p_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ps,
    stride_pm,
    stride_pn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_sk = tl.program_id(1)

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
    rk = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k_chunks = tl.cdiv(K, BLOCK_K * SPLIT_K)
    for chunk_idx in range(0, num_k_chunks):
        k_start = (chunk_idx * SPLIT_K + pid_sk) * BLOCK_K
        offs_k = k_start + rk

        a = tl.load(
            a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc += tl.dot(a, b)

    p_ptrs = (
        p_ptr
        + pid_sk * stride_ps
        + offs_m[:, None] * stride_pm
        + offs_n[None, :] * stride_pn
    )
    tl.store(p_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def _reduce_splitk_kernel(
    p_ptr,
    c_ptr,
    M,
    N,
    stride_ps,
    stride_pm,
    stride_pn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid = tl.program_id(0)

    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in range(0, SPLIT_K):
        p = tl.load(
            p_ptr + s * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn,
            mask=mask,
            other=0.0,
        )
        acc += p

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=mask)


def _ceil_div(x, y):
    return (x + y - 1) // y


def _choose_meta(dtype, M, N, K):
    if dtype in (torch.float16, torch.bfloat16):
        block_m, block_n, block_k = 64, 64, 64
        num_warps, num_stages = 4, 3
    else:
        block_m, block_n, block_k = 64, 64, 32
        num_warps, num_stages = 4, 2

    group_m = 4
    num_tiles = _ceil_div(M, block_m) * _ceil_div(N, block_n)
    k_tiles = _ceil_div(K, block_k)

    split_k = 1
    if K >= 16384 and num_tiles <= 64 and k_tiles > 1:
        target_programs = 256
        desired = max(1, _ceil_div(target_programs, max(1, num_tiles)))
        for cand in (16, 8, 4, 2):
            if desired >= cand and k_tiles >= cand:
                split_k = cand
                break

    return {
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "BLOCK_K": block_k,
        "GROUP_M": group_m,
        "SPLIT_K": split_k,
        "num_warps": num_warps,
        "num_stages": num_stages,
    }


def _triton_matmul_2d(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    M, K = A.shape
    Kb, N = B.shape
    if K != Kb:
        return torch.matmul(A, B)

    if M == 0 or N == 0 or K == 0:
        return torch.matmul(A, B)

    meta = _choose_meta(A.dtype, M, N, K)
    BLOCK_M = meta["BLOCK_M"]
    BLOCK_N = meta["BLOCK_N"]
    BLOCK_K = meta["BLOCK_K"]
    GROUP_M = meta["GROUP_M"]
    SPLIT_K = meta["SPLIT_K"]
    num_warps = meta["num_warps"]
    num_stages = meta["num_stages"]

    C = torch.empty((M, N), device=A.device, dtype=A.dtype)

    tiles = _ceil_div(M, BLOCK_M) * _ceil_div(N, BLOCK_N)

    if SPLIT_K == 1:
        grid = (tiles,)
        _matmul_kernel[grid](
            A,
            B,
            C,
            M,
            N,
            K,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            GROUP_M=GROUP_M,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return C

    partial = torch.empty((SPLIT_K, M, N), device=A.device, dtype=torch.float32)

    grid_partial = (tiles, SPLIT_K)
    _matmul_splitk_partial_kernel[grid_partial](
        A,
        B,
        partial,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        partial.stride(0),
        partial.stride(1),
        partial.stride(2),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=GROUP_M,
        SPLIT_K=SPLIT_K,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    grid_reduce = (tiles,)
    _reduce_splitk_kernel[grid_reduce](
        partial,
        C,
        M,
        N,
        partial.stride(0),
        partial.stride(1),
        partial.stride(2),
        C.stride(0),
        C.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        SPLIT_K=SPLIT_K,
        num_warps=4,
        num_stages=1,
    )
    return C


def _use_triton(A: torch.Tensor, B: torch.Tensor) -> bool:
    if not (torch.is_tensor(A) and torch.is_tensor(B)):
        return False
    if A.ndim != 2 or B.ndim != 2:
        return False
    if not (A.is_cuda and B.is_cuda):
        return False
    if A.device != B.device:
        return False
    if A.dtype != B.dtype:
        return False
    if A.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if any(s < 0 for s in A.stride()) or any(s < 0 for s in B.stride()):
        return False
    return True


class ModelNew(nn.Module):
    """
    Simple model that performs a single matrix multiplication (C = A * B) with a large K dimension.
    """

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        if _use_triton(A, B):
            return _triton_matmul_2d(A, B)
        return torch.matmul(A, B)