import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel_contiguous(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    FULL_M: tl.constexpr,
    FULL_N: tl.constexpr,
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
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    for k_tile in range(0, num_k_tiles):
        offs_k = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)

        a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]

        if FULL_M:
            if EVEN_K:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, mask=offs_k[None, :] < K, other=0.0)
        else:
            if EVEN_K:
                a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            else:
                a = tl.load(
                    a_ptrs,
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                    other=0.0,
                )

        if FULL_N:
            if EVEN_K:
                b = tl.load(b_ptrs)
            else:
                b = tl.load(b_ptrs, mask=offs_k[:, None] < K, other=0.0)
        else:
            if EVEN_K:
                b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
            else:
                b = tl.load(
                    b_ptrs,
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                    other=0.0,
                )

        acc = tl.dot(a, b, acc)

    c_ptrs = c_ptr + offs_m[:, None] * N + offs_n[None, :]
    if FULL_M and FULL_N:
        tl.store(c_ptrs, acc)
    else:
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc, mask=c_mask)


@triton.jit
def _matmul_splitk_store_kernel_contiguous(
    a_ptr,
    b_ptr,
    partials_ptr,
    M,
    N,
    K,
    PARTIALS_STRIDE_K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    FULL_M: tl.constexpr,
    FULL_N: tl.constexpr,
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
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k_tiles = tl.cdiv(K, BLOCK_K * SPLIT_K)
    for k_tile in range(0, num_k_tiles):
        offs_k = (k_tile * SPLIT_K + pid_k) * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)

        a_ptrs = a_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = b_ptr + offs_k[:, None] * N + offs_n[None, :]

        if FULL_M:
            if EVEN_K:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, mask=offs_k[None, :] < K, other=0.0)
        else:
            if EVEN_K:
                a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            else:
                a = tl.load(
                    a_ptrs,
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                    other=0.0,
                )

        if FULL_N:
            if EVEN_K:
                b = tl.load(b_ptrs)
            else:
                b = tl.load(b_ptrs, mask=offs_k[:, None] < K, other=0.0)
        else:
            if EVEN_K:
                b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
            else:
                b = tl.load(
                    b_ptrs,
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                    other=0.0,
                )

        acc = tl.dot(a, b, acc)

    p_ptrs = partials_ptr + pid_k * PARTIALS_STRIDE_K + offs_m[:, None] * N + offs_n[None, :]
    if FULL_M and FULL_N:
        tl.store(p_ptrs, acc)
    else:
        p_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(p_ptrs, acc, mask=p_mask)


@triton.jit
def _reduce_splitk_kernel_contiguous(
    partials_ptr,
    out_ptr,
    M,
    N,
    PARTIALS_STRIDE_K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    FULL_M: tl.constexpr,
    FULL_N: tl.constexpr,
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
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if FULL_M and FULL_N:
        for sk in tl.static_range(0, SPLIT_K):
            p_ptrs = partials_ptr + sk * PARTIALS_STRIDE_K + offs_m[:, None] * N + offs_n[None, :]
            acc += tl.load(p_ptrs)
        out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
        tl.store(out_ptrs, acc)
    else:
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        for sk in tl.static_range(0, SPLIT_K):
            p_ptrs = partials_ptr + sk * PARTIALS_STRIDE_K + offs_m[:, None] * N + offs_n[None, :]
            acc += tl.load(p_ptrs, mask=mask, other=0.0)
        out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
        tl.store(out_ptrs, acc, mask=mask)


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

    block_m = 64 if M >= 64 else 32
    block_n = 64 if N >= 64 else 32
    block_k = 64
    group_m = 8 if block_m == 64 else 4

    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)

    if K >= 262144 and tiles <= 32:
        split_k = 8
    elif K >= 65536 and tiles <= 64:
        split_k = 4
    elif K >= 16384 and tiles <= 64:
        split_k = 2
    else:
        split_k = 1

    max_workspace_bytes = 32 * 1024 * 1024
    while split_k > 1 and split_k * M * N * 4 > max_workspace_bytes:
        split_k //= 2

    num_warps = 4
    num_stages = 4 if split_k > 1 and K >= 65536 else 3
    return block_m, block_n, block_k, split_k, group_m, num_warps, num_stages


def _triton_matmul_low_precision(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    M, K = a.shape
    _, N = b.shape

    block_m, block_n, block_k, split_k, group_m, num_warps, num_stages = _choose_config(a, b)
    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    full_m = (M % block_m) == 0
    full_n = (N % block_n) == 0

    if split_k == 1:
        out = torch.empty((M, N), device=a.device, dtype=a.dtype)
        even_k = (K % block_k) == 0
        _matmul_kernel_contiguous[(tiles,)](
            a,
            b,
            out,
            M,
            N,
            K,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=group_m,
            FULL_M=full_m,
            FULL_N=full_n,
            EVEN_K=even_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out

    partials = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32)
    partials_stride_k = M * N
    even_k = (K % (block_k * split_k)) == 0

    _matmul_splitk_store_kernel_contiguous[(tiles, split_k)](
        a,
        b,
        partials,
        M,
        N,
        K,
        partials_stride_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        GROUP_M=group_m,
        FULL_M=full_m,
        FULL_N=full_n,
        EVEN_K=even_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    _reduce_splitk_kernel_contiguous[(tiles,)](
        partials,
        out,
        M,
        N,
        partials_stride_k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        GROUP_M=group_m,
        FULL_M=full_m,
        FULL_N=full_n,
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