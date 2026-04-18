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

    offs_m0 = pid_m * BLOCK_M
    offs_n0 = pid_n * BLOCK_N
    offs_m = offs_m0 + tl.arange(0, BLOCK_M)
    offs_n = offs_n0 + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    a_block_ptr = tl.make_block_ptr(
        base=a_ptr,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        offsets=(offs_m0, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    b_block_ptr = tl.make_block_ptr(
        base=b_ptr,
        shape=(K, N),
        strides=(stride_bk, stride_bn),
        offsets=(0, offs_n0),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0),
    )

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    for _ in range(0, num_k_tiles):
        if EVEN_K:
            a = tl.load(
                a_block_ptr,
                boundary_check=(0,),
                padding_option="zero",
                cache_modifier=".cg",
            )
            b = tl.load(
                b_block_ptr,
                boundary_check=(1,),
                padding_option="zero",
                cache_modifier=".cg",
            )
        else:
            a = tl.load(
                a_block_ptr,
                boundary_check=(0, 1),
                padding_option="zero",
                cache_modifier=".cg",
            )
            b = tl.load(
                b_block_ptr,
                boundary_check=(0, 1),
                padding_option="zero",
                cache_modifier=".cg",
            )
        acc = tl.dot(a, b, acc)
        a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K))
        b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K, 0))

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _matmul_splitk_partials_kernel(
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
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K_SPLIT: tl.constexpr,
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

    offs_m0 = pid_m * BLOCK_M
    offs_n0 = pid_n * BLOCK_N
    offs_m = offs_m0 + tl.arange(0, BLOCK_M)
    offs_n = offs_n0 + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k_start = pid_k * BLOCK_K
    a_block_ptr = tl.make_block_ptr(
        base=a_ptr,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        offsets=(offs_m0, k_start),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    b_block_ptr = tl.make_block_ptr(
        base=b_ptr,
        shape=(K, N),
        strides=(stride_bk, stride_bn),
        offsets=(k_start, offs_n0),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0),
    )

    num_k_tiles = tl.cdiv(K, BLOCK_K * SPLIT_K)
    for _ in range(0, num_k_tiles):
        if EVEN_K_SPLIT:
            a = tl.load(
                a_block_ptr,
                boundary_check=(0,),
                padding_option="zero",
                cache_modifier=".cg",
            )
            b = tl.load(
                b_block_ptr,
                boundary_check=(1,),
                padding_option="zero",
                cache_modifier=".cg",
            )
        else:
            a = tl.load(
                a_block_ptr,
                boundary_check=(0, 1),
                padding_option="zero",
                cache_modifier=".cg",
            )
            b = tl.load(
                b_block_ptr,
                boundary_check=(0, 1),
                padding_option="zero",
                cache_modifier=".cg",
            )
        acc = tl.dot(a, b, acc)
        a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K * SPLIT_K))
        b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K * SPLIT_K, 0))

    p_ptrs = (
        p_ptr
        + pid_k * stride_ps
        + offs_m[:, None] * stride_pm
        + offs_n[None, :] * stride_pn
    )
    p_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(p_ptrs, acc, mask=p_mask)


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
    base_ptrs = p_ptr + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn
    for s in range(0, SPLIT_K):
        vals = tl.load(base_ptrs + s * stride_ps, mask=mask, other=0.0)
        acc += vals

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=mask)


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


def _choose_config(a: torch.Tensor, b: torch.Tensor):
    M, K = a.shape
    _, N = b.shape

    if M >= N:
        block_m = 128 if M >= 128 else 64
        block_n = 64 if N >= 64 else 32
    else:
        block_m = 64 if M >= 64 else 32
        block_n = 128 if N >= 128 else 64

    block_k = 64
    group_m = 4 if block_m >= 128 else 8

    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)

    if K >= 262144 and tiles <= 32:
        split_k = 8
        num_warps = 8 if block_m * block_n >= 8192 else 4
        num_stages = 4
    elif K >= 65536 and tiles <= 64:
        split_k = 4
        num_warps = 8 if block_m * block_n >= 8192 else 4
        num_stages = 4
    elif K >= 16384 and tiles <= 64:
        split_k = 2
        num_warps = 4
        num_stages = 3
    else:
        split_k = 1
        num_warps = 8 if block_m * block_n >= 8192 else 4
        num_stages = 3

    if tiles >= 128:
        block_m = 64
        block_n = 64
        block_k = 64
        group_m = 8
        if K >= 65536 and tiles <= 256:
            split_k = 4
            num_warps = 4
            num_stages = 4
        else:
            split_k = 1
            num_warps = 4
            num_stages = 3

    return block_m, block_n, block_k, split_k, group_m, num_warps, num_stages


def _triton_matmul_low_precision(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    M, K = a.shape
    _, N = b.shape

    block_m, block_n, block_k, split_k, group_m, num_warps, num_stages = _choose_config(a, b)
    even_k = (K % block_k) == 0
    even_k_split = (K % (block_k * split_k)) == 0

    if split_k == 1:
        out = torch.empty((M, N), device=a.device, dtype=a.dtype)
        grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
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
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=group_m,
            EVEN_K=even_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out

    partials = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n), split_k)
    _matmul_splitk_partials_kernel[grid](
        a,
        b,
        partials,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        GROUP_M=group_m,
        EVEN_K_SPLIT=even_k_split,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    reduce_grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    _reduce_splitk_kernel[reduce_grid](
        partials,
        out,
        M,
        N,
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        num_warps=4,
        num_stages=2,
    )
    return out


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