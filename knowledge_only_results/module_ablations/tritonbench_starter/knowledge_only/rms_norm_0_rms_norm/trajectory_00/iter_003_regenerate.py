import math
from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _reference_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    input_dtype = x.dtype
    hidden_states = x.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return weight * hidden_states.to(input_dtype)


if _HAS_TRITON:

    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_xm,
        stride_xn,
        stride_w,
        stride_ym,
        stride_yn,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)

        x_row_ptr = x_ptr + pid * stride_xm
        y_row_ptr = y_ptr + pid * stride_ym

        acc = tl.zeros([1], dtype=tl.float32)

        for start in tl.range(0, n_cols, BLOCK_SIZE):
            offs = start + cols
            mask = offs < n_cols
            x = tl.load(x_row_ptr + offs * stride_xn, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sum(x * x, axis=0)

        mean = acc * (1.0 / n_cols)
        inv_rms = tl.rsqrt(mean + eps)

        for start in tl.range(0, n_cols, BLOCK_SIZE):
            offs = start + cols
            mask = offs < n_cols
            x = tl.load(x_row_ptr + offs * stride_xn, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs * stride_w, mask=mask, other=0.0)
            y = tl.cast(x * inv_rms, w.dtype) * w
            tl.store(y_row_ptr + offs * stride_yn, y, mask=mask)


def _can_use_triton(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not _HAS_TRITON:
        return False
    if not (x.is_cuda and weight.is_cuda):
        return False
    if x.device != weight.device:
        return False
    if x.ndim < 1 or weight.ndim != 1:
        return False
    if x.shape[-1] != weight.numel():
        return False
    if x.numel() == 0:
        return False
    if x.dtype != weight.dtype:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if not x.is_contiguous():
        return False
    if not weight.is_contiguous():
        return False
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return False
    return True


def _select_launch_config(n_cols: int) -> Tuple[int, int, int]:
    if n_cols <= 128:
        block = 128
        num_warps = 4
    elif n_cols <= 256:
        block = 256
        num_warps = 4
    elif n_cols <= 512:
        block = 512
        num_warps = 4
    else:
        block = 1024
        num_warps = 8 if n_cols >= 8192 else 4
    num_stages = 2
    return block, num_warps, num_stages


def _triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    x_2d = x.reshape(-1, n_cols)
    m_rows = x_2d.shape[0]

    y_2d = torch.empty_like(x_2d)

    block, num_warps, num_stages = _select_launch_config(n_cols)
    grid = (m_rows,)

    _rms_norm_fwd_kernel[grid](
        x_2d,
        weight,
        y_2d,
        x_2d.stride(0),
        x_2d.stride(1),
        weight.stride(0),
        y_2d.stride(0),
        y_2d.stride(1),
        n_cols,
        eps,
        BLOCK_SIZE=block,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y_2d.reshape(orig_shape)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if _can_use_triton(x, weight):
        return _triton_rms_norm(x, weight, eps)
    return _reference_rms_norm(x, weight, eps)


def run(*inputs):
    eps = 1e-6

    if len(inputs) == 3:
        _, x, weight = inputs
    elif len(inputs) == 2:
        x, weight = inputs
    else:
        raise TypeError(f"Expected 2 or 3 inputs, got {len(inputs)}")

    return rms_norm(x, weight, eps)