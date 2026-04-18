import torch
import torch.nn.functional as F

import triton
import triton.language as tl


_EPS = 1e-5


@triton.jit
def _layer_norm_fwd_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    b_ptr,
    stride_xm,
    stride_xn,
    stride_ym,
    stride_yn,
    n_cols,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x_row_ptr = x_ptr + row * stride_xm + cols * stride_xn
    x = tl.load(x_row_ptr, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(x, axis=0) / n_cols
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / n_cols
    rstd = tl.rsqrt(var + eps)

    y = x_centered * rstd

    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    if HAS_BIAS:
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y + b

    y_row_ptr = y_ptr + row * stride_ym + cols * stride_yn
    tl.store(y_row_ptr, y, mask=mask)


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _select_num_warps(block_size: int) -> int:
    if block_size <= 256:
        return 4
    if block_size <= 1024:
        return 4
    if block_size <= 2048:
        return 8
    if block_size <= 4096:
        return 8
    return 16


def _can_use_triton(x: torch.Tensor, weight, bias) -> bool:
    if not x.is_cuda:
        return False
    if x.ndim < 1:
        return False
    if x.shape[-1] <= 0:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if weight is not None:
        if (not weight.is_cuda) or weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        if weight.ndim != 1 or weight.numel() != x.shape[-1]:
            return False
    if bias is not None:
        if (not bias.is_cuda) or bias.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        if bias.ndim != 1 or bias.numel() != x.shape[-1]:
            return False
    return True


def _layer_norm_triton(weight, bias, x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    n_cols = orig_shape[-1]
    block_size = _next_power_of_2(n_cols)

    # Keep a conservative bound for this single-row kernel strategy.
    if block_size > 8192:
        return F.layer_norm(x, (n_cols,), weight=weight, bias=bias, eps=_EPS)

    x_2d = x.reshape(-1, n_cols)
    if weight is not None:
        weight = weight.contiguous()
    if bias is not None:
        bias = bias.contiguous()

    y_2d = torch.empty_like(x_2d)

    dummy = x_2d
    w_ptr = weight if weight is not None else dummy
    b_ptr = bias if bias is not None else dummy

    num_warps = _select_num_warps(block_size)
    grid = (x_2d.shape[0],)

    _layer_norm_fwd_kernel[grid](
        x_2d,
        y_2d,
        w_ptr,
        b_ptr,
        x_2d.stride(0),
        x_2d.stride(1),
        y_2d.stride(0),
        y_2d.stride(1),
        n_cols,
        _EPS,
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=bias is not None,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )

    return y_2d.reshape(orig_shape)


def run(*inputs):
    if len(inputs) != 3:
        raise TypeError(f"run expected 3 inputs (weight, bias, input), got {len(inputs)}")

    weight, bias, x = inputs

    if not isinstance(x, torch.Tensor):
        raise TypeError("input tensor must be a torch.Tensor")
    if weight is not None and not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor or None")
    if bias is not None and not isinstance(bias, torch.Tensor):
        raise TypeError("bias must be a torch.Tensor or None")

    if _can_use_triton(x, weight, bias):
        return _layer_norm_triton(weight, bias, x)

    return F.layer_norm(x, (x.shape[-1],), weight=weight, bias=bias, eps=_EPS)