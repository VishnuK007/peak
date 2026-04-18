import math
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

        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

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
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc, mask=mask)

    @triton.jit
    def _matmul_splitk_kernel(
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
        stride_pz,
        stride_pm,
        stride_pn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        pid_z = tl.program_id(axis=1)

        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n

        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)

        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_z * BLOCK_K + tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for _ in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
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

            a_ptrs += BLOCK_K * SPLIT_K * stride_ak
            b_ptrs += BLOCK_K * SPLIT_K * stride_bk
            offs_k += BLOCK_K * SPLIT_K

        p_ptrs = p_ptr + pid_z * stride_pz + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(p_ptrs, acc, mask=mask)


_SUPPORTED_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
}


def _can_use_triton_matmul(a: torch.Tensor, b: torch.Tensor) -> bool:
    if not _TRITON_AVAILABLE:
        return False
    if not (a.is_cuda and b.is_cuda):
        return False
    if a.device != b.device:
        return False
    if a.ndim != 2 or b.ndim != 2:
        return False
    if a.shape[1] != b.shape[0]:
        return False
    if a.dtype != b.dtype:
        return False
    if a.dtype not in _SUPPORTED_DTYPES:
        return False
    if a.numel() == 0 or b.numel() == 0:
        return False
    if any(s < 0 for s in (a.stride(0), a.stride(1), b.stride(0), b.stride(1))):
        return False
    return True


def _round_split_k(v: int) -> int:
    if v >= 16:
        return 16
    if v >= 8:
        return 8
    if v >= 4:
        return 4
    if v >= 2:
        return 2
    return 1


def _select_config(a: torch.Tensor, b: torch.Tensor):
    m, k = a.shape
    _, n = b.shape

    block_m = 64
    block_n = 64
    block_k = 64
    group_m = 4
    num_warps = 8
    num_stages = 4

    num_tiles = ((m + block_m - 1) // block_m) * ((n + block_n - 1) // block_n)
    num_k_tiles = (k + block_k - 1) // block_k

    split_k = 1
    if num_tiles > 0 and num_k_tiles > 1 and k >= 4096:
        sm_count = torch.cuda.get_device_properties(a.device).multi_processor_count
        target_programs = max(1, sm_count * 2)
        raw_split = (target_programs + num_tiles - 1) // num_tiles
        split_k = _round_split_k(raw_split)
        split_k = min(split_k, 16, num_k_tiles)

        partial_elems = split_k * m * n
        if partial_elems > 8_388_608:
            split_k = 1

    return block_m, block_n, block_k, group_m, num_warps, num_stages, split_k


def _matmul_triton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape

    block_m, block_n, block_k, group_m, num_warps, num_stages, split_k = _select_config(a, b)

    if split_k > 1:
        partial = torch.empty((split_k, m, n), device=a.device, dtype=torch.float32)

        grid = (
            triton.cdiv(m, block_m) * triton.cdiv(n, block_n),
            split_k,
        )

        _matmul_splitk_kernel[grid](
            a,
            b,
            partial,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            partial.stride(0),
            partial.stride(1),
            partial.stride(2),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=group_m,
            SPLIT_K=split_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        out = partial.sum(dim=0)
        if a.dtype != torch.float32:
            out = out.to(a.dtype)
        return out

    out = torch.empty((m, n), device=a.device, dtype=a.dtype)

    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)

    _matmul_kernel[grid](
        a,
        b,
        out,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def _matmul_dispatch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if _can_use_triton_matmul(a, b):
        return _matmul_triton(a, b)
    return torch.matmul(a, b)


class _MatmulAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        return _matmul_dispatch(a, b)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a, b = ctx.saved_tensors
        grad_a = grad_b = None

        if ctx.needs_input_grad[0]:
            grad_a = torch.matmul(grad_output, b.transpose(-2, -1))
        if ctx.needs_input_grad[1]:
            grad_b = torch.matmul(a.transpose(-2, -1), grad_output)

        return grad_a, grad_b


class ModelNew(nn.Module):
    """
    Simple model that performs a single matrix multiplication (C = A * B) with a large K dimension
    """

    def __init__(self):
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return _MatmulAutograd.apply(A, B)