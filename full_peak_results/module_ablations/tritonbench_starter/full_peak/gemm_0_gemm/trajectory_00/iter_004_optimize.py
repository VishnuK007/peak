import functools

import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel_contig(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bk,
    stride_cm,
    stride_bias,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_M * grid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(grid_m - first_pid_m, GROUP_M)

    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :]

    if not EVEN_M:
        m_mask = offs_m < M
    if not EVEN_N:
        n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if EVEN_K:
        if EVEN_M and EVEN_N:
            for _ in range(0, K, BLOCK_K):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * stride_bk
        elif EVEN_M:
            for _ in range(0, K, BLOCK_K):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * stride_bk
        elif EVEN_N:
            for _ in range(0, K, BLOCK_K):
                a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                b = tl.load(b_ptrs)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * stride_bk
        else:
            for _ in range(0, K, BLOCK_K):
                a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * stride_bk
    else:
        k_remaining = K
        if EVEN_M and EVEN_N:
            for _ in range(0, K, BLOCK_K):
                k_mask = offs_k < k_remaining
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * stride_bk
                k_remaining -= BLOCK_K
        elif EVEN_M:
            for _ in range(0, K, BLOCK_K):
                k_mask = offs_k < k_remaining
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * stride_bk
                k_remaining -= BLOCK_K
        elif EVEN_N:
            for _ in range(0, K, BLOCK_K):
                k_mask = offs_k < k_remaining
                a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * stride_bk
                k_remaining -= BLOCK_K
        else:
            for _ in range(0, K, BLOCK_K):
                k_mask = offs_k < k_remaining
                a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K * stride_bk
                k_remaining -= BLOCK_K

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
    out = acc.to(c_ptr.dtype.element_ty)

    if HAS_BIAS:
        if EVEN_N:
            bias = tl.load(bias_ptr + offs_n * stride_bias)
        else:
            bias = tl.load(bias_ptr + offs_n * stride_bias, mask=n_mask, other=0.0)
        out = out + bias[None, :]

    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out)
    elif EVEN_M:
        tl.store(c_ptrs, out, mask=n_mask[None, :])
    elif EVEN_N:
        tl.store(c_ptrs, out, mask=m_mask[:, None])
    else:
        tl.store(c_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _matmul_kernel_strided(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_M * grid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(grid_m - first_pid_m, GROUP_M)

    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    if not EVEN_M:
        m_mask = offs_m < M
    if not EVEN_N:
        n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if EVEN_K:
        if EVEN_M and EVEN_N:
            for _ in range(0, K, BLOCK_K):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        elif EVEN_M:
            for _ in range(0, K, BLOCK_K):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        elif EVEN_N:
            for _ in range(0, K, BLOCK_K):
                a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                b = tl.load(b_ptrs)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
        else:
            for _ in range(0, K, BLOCK_K):
                a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
    else:
        k_remaining = K
        if EVEN_M and EVEN_N:
            for _ in range(0, K, BLOCK_K):
                k_mask = offs_k < k_remaining
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
                k_remaining -= BLOCK_K
        elif EVEN_M:
            for _ in range(0, K, BLOCK_K):
                k_mask = offs_k < k_remaining
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
                k_remaining -= BLOCK_K
        elif EVEN_N:
            for _ in range(0, K, BLOCK_K):
                k_mask = offs_k < k_remaining
                a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
                k_remaining -= BLOCK_K
        else:
            for _ in range(0, K, BLOCK_K):
                k_mask = offs_k < k_remaining
                a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc += tl.dot(a, b)
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk
                k_remaining -= BLOCK_K

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    out = acc.to(c_ptr.dtype.element_ty)

    if HAS_BIAS:
        if EVEN_N:
            bias = tl.load(bias_ptr + offs_n * stride_bias)
        else:
            bias = tl.load(bias_ptr + offs_n * stride_bias, mask=n_mask, other=0.0)
        out = out + bias[None, :]

    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out)
    elif EVEN_M:
        tl.store(c_ptrs, out, mask=n_mask[None, :])
    elif EVEN_N:
        tl.store(c_ptrs, out, mask=m_mask[:, None])
    else:
        tl.store(c_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


def _supported_dtype(dtype: torch.dtype) -> bool:
    return dtype in (torch.float16, torch.bfloat16, torch.float32)


def _has_negative_stride(x: torch.Tensor) -> bool:
    return any(s < 0 for s in x.stride())


def _is_fast_layout(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.stride(1) == 1 and b.stride(1) == 1


def _should_use_torch(M: int, N: int, K: int, dtype: torch.dtype, fast_layout: bool) -> bool:
    work = M * N * max(K, 1)
    if work <= 24576:
        return True
    if dtype == torch.float32 and work <= 49152:
        return True
    if not fast_layout and work <= 196608:
        return True
    return False


@functools.lru_cache(maxsize=256)
def _select_config(M: int, N: int, K: int, dtype: torch.dtype, fast_layout: bool):
    if dtype == torch.float32:
        if M <= 16 and N <= 16:
            return dict(BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, GROUP_M=2, num_warps=1, num_stages=1)

        if K <= 16:
            if M >= 64 and N >= 64:
                return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=16, GROUP_M=4, num_warps=4, num_stages=1)
            if M >= 32 and N >= 64:
                return dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=16, GROUP_M=4, num_warps=2, num_stages=1)
            if M >= 64 and N >= 32:
                return dict(BLOCK_M=64, BLOCK_N=32, BLOCK_K=16, GROUP_M=4, num_warps=2, num_stages=1)
            return dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=16, GROUP_M=4, num_warps=2, num_stages=1)

        if M <= 32:
            if N >= 64:
                return dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=2)
            return dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=2)

        if N <= 32:
            if M >= 64:
                return dict(BLOCK_M=64, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=2)
            return dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=2)

        if M >= 128 and N >= 128:
            if fast_layout:
                if M >= N:
                    return dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
                return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
            return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)

        if M >= 128 and N >= 64:
            return dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
        if M >= 64 and N >= 128:
            return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
        return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=4, num_warps=4, num_stages=2)

    if M <= 16 and N <= 16:
        return dict(BLOCK_M=16, BLOCK_N=16, BLOCK_K=16, GROUP_M=2, num_warps=1, num_stages=2)

    if K <= 16:
        if M >= 128 and N >= 128 and fast_layout:
            return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=16, GROUP_M=8, num_warps=4, num_stages=2)
        if M >= 64 and N >= 64:
            return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=16, GROUP_M=4, num_warps=4, num_stages=2)
        if M >= 32 and N >= 64:
            return dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=16, GROUP_M=4, num_warps=2, num_stages=2)
        if M >= 64 and N >= 32:
            return dict(BLOCK_M=64, BLOCK_N=32, BLOCK_K=16, GROUP_M=4, num_warps=2, num_stages=2)
        return dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=16, GROUP_M=4, num_warps=2, num_stages=2)

    if M <= 32:
        if N >= 128:
            return dict(BLOCK_M=32, BLOCK_N=128, BLOCK_K=32, GROUP_M=4, num_warps=4, num_stages=3)
        if N >= 64:
            return dict(BLOCK_M=32, BLOCK_N=64, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=3)
        return dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=2)

    if N <= 32:
        if M >= 128:
            return dict(BLOCK_M=128, BLOCK_N=32, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)
        if M >= 64:
            return dict(BLOCK_M=64, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=3)
        return dict(BLOCK_M=32, BLOCK_N=32, BLOCK_K=32, GROUP_M=4, num_warps=2, num_stages=2)

    if fast_layout:
        if M >= 128 and N >= 128:
            if K >= 512:
                if M >= N:
                    return dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)
                return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)
            return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)

        if M >= 128 and N >= 64:
            return dict(
                BLOCK_M=128,
                BLOCK_N=64,
                BLOCK_K=32,
                GROUP_M=8,
                num_warps=4,
                num_stages=3 if K >= 128 else 2,
            )
        if M >= 64 and N >= 128:
            return dict(
                BLOCK_M=64,
                BLOCK_N=128,
                BLOCK_K=32,
                GROUP_M=8,
                num_warps=4,
                num_stages=3 if K >= 128 else 2,
            )

        if K >= 256:
            return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, GROUP_M=4, num_warps=4, num_stages=2)
        return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=4, num_warps=4, num_stages=2)

    if M >= 128 and N >= 128:
        return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
    if M >= 128 and N >= 64:
        return dict(BLOCK_M=128, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
    if M >= 64 and N >= 128:
        return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=2)
    if K >= 256:
        return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=64, GROUP_M=4, num_warps=4, num_stages=2)
    return dict(BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=4, num_warps=4, num_stages=2)


def _torch_mm_bias(a: torch.Tensor, b: torch.Tensor, bias):
    out = torch.mm(a, b)
    if bias is None:
        return out
    if isinstance(bias, torch.Tensor) and bias.device == out.device and bias.dtype == out.dtype:
        out.add_(bias)
        return out
    return out + bias


def _matmul_triton(a: torch.Tensor, b: torch.Tensor, bias_1d: torch.Tensor | None = None) -> torch.Tensor:
    M, K = a.shape
    Kb, N = b.shape
    if K != Kb:
        raise RuntimeError(f"incompatible shapes: {a.shape} and {b.shape}")

    out = torch.empty((M, N), device=a.device, dtype=a.dtype)
    if M == 0 or N == 0:
        return out.zero_()

    fast_layout = _is_fast_layout(a, b)
    cfg = _select_config(M, N, K, a.dtype, fast_layout)
    block_m = cfg["BLOCK_M"]
    block_n = cfg["BLOCK_N"]
    block_k = cfg["BLOCK_K"]
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)

    has_bias = bias_1d is not None
    bias_ptr = bias_1d if has_bias else out

    if fast_layout:
        _matmul_kernel_contig[grid](
            a,
            b,
            out,
            bias_ptr,
            M,
            N,
            K,
            a.stride(0),
            b.stride(0),
            out.stride(0),
            0 if not has_bias else bias_1d.stride(0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=cfg["GROUP_M"],
            EVEN_M=(M % block_m == 0),
            EVEN_N=(N % block_n == 0),
            EVEN_K=(K % block_k == 0),
            HAS_BIAS=has_bias,
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )
    else:
        _matmul_kernel_strided[grid](
            a,
            b,
            out,
            bias_ptr,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            out.stride(0),
            out.stride(1),
            0 if not has_bias else bias_1d.stride(0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=cfg["GROUP_M"],
            EVEN_M=(M % block_m == 0),
            EVEN_N=(N % block_n == 0),
            EVEN_K=(K % block_k == 0),
            HAS_BIAS=has_bias,
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )
    return out


def run(*inputs):
    if len(inputs) == 2:
        a, b = inputs
        bias = None
    elif len(inputs) == 3:
        a, b, bias = inputs
    else:
        raise TypeError(f"run expects 2 or 3 inputs, got {len(inputs)}")

    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("a and b must be tensors")

    if (
        not a.is_cuda
        or not b.is_cuda
        or a.device != b.device
        or a.ndim != 2
        or b.ndim != 2
        or a.dtype != b.dtype
        or not _supported_dtype(a.dtype)
        or _has_negative_stride(a)
        or _has_negative_stride(b)
    ):
        out = torch.matmul(a, b)
        return out + bias if bias is not None else out

    M, K = a.shape
    _, N = b.shape
    fast_layout = _is_fast_layout(a, b)

    bias_1d = None
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.device != a.device or _has_negative_stride(bias):
            return _torch_mm_bias(a, b, bias)
        if bias.dtype != a.dtype:
            return _torch_mm_bias(a, b, bias)
        if bias.ndim == 1 and bias.numel() == N:
            bias_1d = bias

    if _should_use_torch(M, N, K, a.dtype, fast_layout):
        return _torch_mm_bias(a, b, bias)

    out = _matmul_triton(a, b, bias_1d=bias_1d)

    if bias is None or bias_1d is not None:
        return out

    out.add_(bias)
    return out