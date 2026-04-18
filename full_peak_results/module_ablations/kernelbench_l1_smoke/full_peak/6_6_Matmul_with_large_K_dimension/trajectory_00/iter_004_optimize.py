import functools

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
    EVEN_K: tl.constexpr,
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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    for k_tile in range(0, num_k_tiles):
        offs_k = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        if EVEN_K:
            a = tl.load(
                a_ptrs,
                mask=offs_m[:, None] < M,
                other=0.0,
                cache_modifier=".cg",
            )
            b = tl.load(
                b_ptrs,
                mask=offs_n[None, :] < N,
                other=0.0,
                cache_modifier=".cg",
            )
        else:
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                other=0.0,
                cache_modifier=".cg",
            )
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
                cache_modifier=".cg",
            )

        acc = tl.dot(a, b, acc)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _matmul_splitk_kernel(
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
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)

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

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k_tiles = tl.cdiv(K, BLOCK_K * SPLIT_K)
    for k_tile in range(0, num_k_tiles):
        offs_k = (k_tile * SPLIT_K + pid_k) * BLOCK_K + tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        if EVEN_K:
            a = tl.load(
                a_ptrs,
                mask=offs_m[:, None] < M,
                other=0.0,
                cache_modifier=".cg",
            )
            b = tl.load(
                b_ptrs,
                mask=offs_n[None, :] < N,
                other=0.0,
                cache_modifier=".cg",
            )
        else:
            a = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                other=0.0,
                cache_modifier=".cg",
            )
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
                cache_modifier=".cg",
            )

        acc = tl.dot(a, b, acc)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.atomic_add(c_ptrs, acc, mask=c_mask)


def _is_supported_low_precision(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.is_cuda
        and b.is_cuda
        and a.device == b.device
        and a.dim() == 2
        and b.dim() == 2
        and a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and a.shape[1] == b.shape[0]
        and a.numel() > 0
        and b.numel() > 0
        and a.is_contiguous()
        and b.is_contiguous()
    )


@functools.lru_cache(maxsize=None)
def _get_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _choose_config(a: torch.Tensor, b: torch.Tensor):
    M, K = a.shape
    _, N = b.shape

    block_m = 64 if M >= 64 else 32
    block_n = 64 if N >= 64 else 32
    block_k = 64
    group_m = 8 if block_m == 64 else 4

    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    sm_count = _get_sm_count(a.device.index if a.device.index is not None else torch.cuda.current_device())

    if K >= 262144:
        max_split_k = 8
    elif K >= 65536:
        max_split_k = 4
    elif K >= 16384:
        max_split_k = 2
    else:
        max_split_k = 1

    target_ctas = sm_count + sm_count // 2
    split_k = 1
    while split_k < max_split_k and tiles * split_k < target_ctas:
        split_k *= 2

    num_warps = 4 if block_m * block_n <= 4096 else 8
    num_stages = 4 if split_k > 1 and K >= 65536 else 3
    return block_m, block_n, block_k, split_k, group_m, num_warps, num_stages


def _triton_matmul_low_precision(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    M, K = a.shape
    _, N = b.shape

    block_m, block_n, block_k, split_k, group_m, num_warps, num_stages = _choose_config(a, b)
    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)

    if split_k == 1:
        out = torch.empty((M, N), device=a.device, dtype=a.dtype)
        even_k = (K % block_k) == 0
        _matmul_kernel[(tiles,)](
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
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=group_m,
            EVEN_K=even_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out

    out_fp32 = torch.zeros((M, N), device=a.device, dtype=torch.float32)
    even_k = (K % (block_k * split_k)) == 0
    _matmul_splitk_kernel[(tiles, split_k)](
        a,
        b,
        out_fp32,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        out_fp32.stride(0),
        out_fp32.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        GROUP_M=group_m,
        EVEN_K=even_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out_fp32.to(dtype=a.dtype)


class _TritonMatmulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        return _triton_matmul_low_precision(a, b)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a, b = ctx.saved_tensors
        grad_a = grad_b = None

        if ctx.needs_input_grad[0]:
            grad_a = torch.matmul(grad_output, b.transpose(0, 1))
        if ctx.needs_input_grad[1]:
            grad_b = torch.matmul(a.transpose(0, 1), grad_output)

        return grad_a, grad_b


def _matmul_dispatch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if _is_supported_low_precision(a, b):
        if a.requires_grad or b.requires_grad:
            return _TritonMatmulFn.apply(a, b)
        return _triton_matmul_low_precision(a, b)
    return torch.matmul(a, b)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return _matmul_dispatch(A, B)


M = 256
N = 256
K = 131072 * 4


def get_inputs():
    A = torch.rand(M, K)
    B = torch.rand(K, N)
    return [A, B]


def get_init_inputs():
    return []