import torch
import torch.nn as nn
import triton
import triton.language as tl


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
    EVEN_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)

    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k_tiles = tl.cdiv(K, BLOCK_K * SPLIT_K)
    for k_tile in range(0, num_k_tiles):
        k_start = (k_tile * SPLIT_K + pid_k) * BLOCK_K
        offs_k = k_start + tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        if EVEN_K:
            a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
            b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
        else:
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

        acc = tl.dot(a, b, acc, allow_tf32=ALLOW_TF32)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    if SPLIT_K == 1:
        tl.store(c_ptrs, acc, mask=c_mask)
    else:
        tl.atomic_add(c_ptrs, acc, mask=c_mask)


def _can_use_triton_matmul(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.is_cuda
        and b.is_cuda
        and a.dim() == 2
        and b.dim() == 2
        and a.device == b.device
        and a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and a.shape[1] == b.shape[0]
        and a.numel() > 0
        and b.numel() > 0
    )


def _choose_config(a: torch.Tensor, b: torch.Tensor):
    M, K = a.shape
    _, N = b.shape
    dtype = a.dtype

    if dtype == torch.float32:
        block_m, block_n, block_k = 32, 64, 32
        num_warps = 4
        num_stages = 3
    else:
        block_m, block_n, block_k = 64, 64, 32
        num_warps = 4
        num_stages = 3

    tiles = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    if K >= 65536 and tiles <= 64:
        split_k = 8
    elif K >= 16384 and tiles <= 64:
        split_k = 4
    else:
        split_k = 1

    return block_m, block_n, block_k, split_k, num_warps, num_stages


def _triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not _can_use_triton_matmul(a, b):
        return torch.matmul(a, b)

    M, K = a.shape
    _, N = b.shape

    block_m, block_n, block_k, split_k, num_warps, num_stages = _choose_config(a, b)
    even_k = (K % block_k) == 0
    allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if a.dtype == torch.float32 else False

    if split_k > 1:
        out_fp32 = torch.zeros((M, N), device=a.device, dtype=torch.float32)
    else:
        out_fp32 = torch.empty((M, N), device=a.device, dtype=torch.float32)

    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n), split_k)

    _matmul_splitk_kernel[grid](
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
        EVEN_K=even_k,
        ALLOW_TF32=allow_tf32,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    if a.dtype == torch.float32:
        return out_fp32
    return out_fp32.to(dtype=a.dtype)


class _TritonMatmulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(a, b)
        return _triton_matmul(a, b)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a, b = ctx.saved_tensors
        grad_a = grad_b = None

        if ctx.needs_input_grad[0]:
            grad_a = torch.matmul(grad_output, b.transpose(0, 1))
        if ctx.needs_input_grad[1]:
            grad_b = torch.matmul(a.transpose(0, 1), grad_output)

        return grad_a, grad_b


class ModelNew(nn.Module):
    """
    Simple model that performs a single matrix multiplication (C = A * B) with a large K dimension
    """
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return _TritonMatmulFn.apply(A, B)


M = 256
N = 256
K = 131072 * 4


def get_inputs():
    A = torch.rand(M, K)
    B = torch.rand(K, N)
    return [A, B]


def get_init_inputs():
    return []