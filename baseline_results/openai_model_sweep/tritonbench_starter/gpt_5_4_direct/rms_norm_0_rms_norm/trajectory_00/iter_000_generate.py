import math
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


EPS = 1e-6


def _torch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    x_norm = x_fp32 * torch.rsqrt(variance + eps)
    return weight * x_norm.to(input_dtype)


if _HAS_TRITON:

    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_xm,
        stride_xh,
        stride_ym,
        stride_yh,
        stride_w,
        H,
        eps,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_COUNT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)

        x_row_ptr = x_ptr + pid * stride_xm
        y_row_ptr = y_ptr + pid * stride_ym

        sumsq = tl.zeros([1], dtype=tl.float32)

        for b in tl.static_range(0, BLOCK_COUNT):
            offs = b * BLOCK_SIZE + cols
            mask = offs < H
            x = tl.load(x_row_ptr + offs * stride_xh, mask=mask, other=0.0).to(tl.float32)
            sumsq += tl.sum(x * x, axis=0)

        rstd = tl.rsqrt(sumsq / H + eps)

        for b in tl.static_range(0, BLOCK_COUNT):
            offs = b * BLOCK_SIZE + cols
            mask = offs < H
            x = tl.load(x_row_ptr + offs * stride_xh, mask=mask, other=0.0)
            w = tl.load(w_ptr + offs * stride_w, mask=mask, other=0.0)
            y = (x.to(tl.float32) * rstd).to(w.dtype) * w
            tl.store(y_row_ptr + offs * stride_yh, y, mask=mask)


def _next_power_of_2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def _choose_block_size(h: int) -> int:
    if h <= 256:
        return 256
    if h <= 512:
        return 512
    return 1024


def _can_use_triton(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.dtype == x.dtype
        and x.shape[-1] == weight.numel()
    )


def _triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    hidden_size = x.shape[-1]
    x_2d = x.reshape(-1, hidden_size)
    w_1d = weight.reshape(hidden_size)

    y_2d = torch.empty_like(x_2d)

    block_size = _choose_block_size(hidden_size)
    block_count = triton.cdiv(hidden_size, block_size)

    if block_size <= 256:
        num_warps = 4
    elif block_size <= 512:
        num_warps = 4
    else:
        num_warps = 8

    grid = (x_2d.shape[0],)

    _rms_norm_fwd_kernel[grid](
        x_2d,
        w_1d,
        y_2d,
        x_2d.stride(0),
        x_2d.stride(1),
        y_2d.stride(0),
        y_2d.stride(1),
        w_1d.stride(0),
        hidden_size,
        eps,
        BLOCK_SIZE=block_size,
        BLOCK_COUNT=block_count,
        num_warps=num_warps,
        num_stages=2,
    )
    return y_2d.reshape_as(x)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    if not _can_use_triton(x, weight):
        return _torch_rms_norm(x, weight, eps)
    try:
        return _triton_rms_norm(x, weight, eps)
    except Exception:
        return _torch_rms_norm(x, weight, eps)


def run(*inputs: Any) -> torch.Tensor:
    if len(inputs) == 3:
        _, x, weight = inputs
    elif len(inputs) == 2:
        x, weight = inputs
    else:
        raise TypeError(f"run expected 2 or 3 inputs, got {len(inputs)}")
    return rms_norm(x, weight, EPS)