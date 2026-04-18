import numbers
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_DEFAULT_EPS = 1e-5
_SUPPORTED_TRITON_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _is_int_seq(x) -> bool:
    if isinstance(x, torch.Size):
        return True
    if isinstance(x, (tuple, list)):
        return all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in x)
    return False


def _to_norm_tuple(x) -> Tuple[int, ...]:
    if isinstance(x, torch.Size):
        return tuple(int(v) for v in x)
    if isinstance(x, (tuple, list)):
        return tuple(int(v) for v in x)
    if isinstance(x, numbers.Integral) and not isinstance(x, bool):
        return (int(x),)
    raise TypeError(f"invalid normalized_shape: {x!r}")


def _infer_normalized_shape(
    x: torch.Tensor,
    explicit_norm: Optional[Tuple[int, ...]],
    weight,
    bias,
) -> Tuple[int, ...]:
    if explicit_norm is not None:
        return explicit_norm
    if torch.is_tensor(weight):
        return tuple(int(v) for v in weight.shape)
    if torch.is_tensor(bias):
        return tuple(int(v) for v in bias.shape)
    if x.ndim == 0:
        return ()
    return (int(x.shape[-1]),)


def _parse_inputs(inputs):
    if not inputs:
        raise TypeError("expected at least one input")

    x_idx = None
    for i, a in enumerate(inputs):
        if torch.is_tensor(a):
            x_idx = i
            break
    if x_idx is None:
        raise TypeError("expected at least one tensor input")

    x = inputs[x_idx]
    others = [a for i, a in enumerate(inputs) if i != x_idx]

    explicit_norm = None
    eps = None
    params = []

    for a in others:
        if explicit_norm is None and (_is_int_seq(a) or (isinstance(a, numbers.Integral) and not isinstance(a, bool))):
            explicit_norm = _to_norm_tuple(a)
            continue
        if eps is None and isinstance(a, numbers.Real) and not isinstance(a, bool):
            eps = float(a)
            continue
        if torch.is_tensor(a) or a is None:
            params.append(a)

    weight = params[0] if len(params) > 0 else None
    bias = params[1] if len(params) > 1 else None
    normalized_shape = _infer_normalized_shape(x, explicit_norm, weight, bias)
    if eps is None:
        eps = _DEFAULT_EPS
    return x, tuple(normalized_shape), weight, bias, float(eps)


def _can_use_triton(
    x: torch.Tensor,
    normalized_shape: Tuple[int, ...],
    weight,
    bias,
) -> bool:
    if not x.is_cuda:
        return False
    if x.numel() == 0:
        return False
    if x.dtype not in _SUPPORTED_TRITON_DTYPES:
        return False
    if len(normalized_shape) != 1:
        return False
    if x.ndim == 0:
        return False

    n_cols = int(normalized_shape[0])
    if n_cols <= 0:
        return False
    if int(x.shape[-1]) != n_cols:
        return False

    if weight is not None:
        if not torch.is_tensor(weight):
            return False
        if not weight.is_cuda:
            return False
        if weight.dtype != x.dtype:
            return False
        if weight.ndim != 1 or int(weight.numel()) != n_cols:
            return False

    if bias is not None:
        if not torch.is_tensor(bias):
            return False
        if not bias.is_cuda:
            return False
        if bias.dtype != x.dtype:
            return False
        if bias.ndim != 1 or int(bias.numel()) != n_cols:
            return False

    return True


def _select_config(n_cols: int):
    if n_cols <= 64:
        return 64, 2, 2
    if n_cols <= 128:
        return 128, 4, 2
    if n_cols <= 256:
        return 256, 4, 2
    if n_cols <= 4096:
        return 256, 4, 2
    return 512, 8, 1


@triton.jit
def _layer_norm_welford_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    stride_x_row,
    stride_y_row,
    n_cols,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)

    x_row_ptr = x_ptr + row * stride_x_row
    y_row_ptr = y_ptr + row * stride_y_row

    mean = tl.zeros((), dtype=tl.float32)
    m2 = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)

    start = 0
    while start < n_cols:
        offs = start + cols
        mask = offs < n_cols
        x = tl.load(x_row_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        cnt_b = tl.sum(mask.to(tl.float32), axis=0)
        sum_b = tl.sum(x, axis=0)
        mean_b = sum_b / tl.maximum(cnt_b, 1.0)
        centered = tl.where(mask, x - mean_b, 0.0)
        m2_b = tl.sum(centered * centered, axis=0)

        total = count + cnt_b
        delta = mean_b - mean
        mean = tl.where(total > 0, mean + delta * cnt_b / tl.maximum(total, 1.0), mean)
        m2 = m2 + m2_b + delta * delta * count * cnt_b / tl.maximum(total, 1.0)
        count = total

        start += BLOCK_SIZE

    var = m2 / tl.maximum(count, 1.0)
    rstd = tl.rsqrt(var + eps)

    start = 0
    while start < n_cols:
        offs = start + cols
        mask = offs < n_cols

        x = tl.load(x_row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd

        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y + b

        tl.store(y_row_ptr + offs, y, mask=mask)
        start += BLOCK_SIZE


def _triton_layer_norm_1d(
    x: torch.Tensor,
    weight,
    bias,
    eps: float,
):
    orig_shape = tuple(x.shape)
    n_cols = int(orig_shape[-1])

    x_work = x if x.is_contiguous() else x.contiguous()
    x_2d = x_work.reshape(-1, n_cols)

    if weight is not None and weight.stride(0) != 1:
        weight = weight.contiguous()
    if bias is not None and bias.stride(0) != 1:
        bias = bias.contiguous()

    y_2d = torch.empty_like(x_2d)

    has_weight = weight is not None
    has_bias = bias is not None
    w_ptr = weight if has_weight else x_2d
    b_ptr = bias if has_bias else x_2d

    block_size, num_warps, num_stages = _select_config(n_cols)
    grid = (x_2d.shape[0],)

    _layer_norm_welford_fwd_kernel[grid](
        x_2d,
        w_ptr,
        b_ptr,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        n_cols,
        float(eps),
        HAS_WEIGHT=has_weight,
        HAS_BIAS=has_bias,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return y_2d.reshape(orig_shape)


def run(*inputs):
    x, normalized_shape, weight, bias, eps = _parse_inputs(inputs)

    if _can_use_triton(x, normalized_shape, weight, bias):
        return _triton_layer_norm_1d(x, weight, bias, eps)

    return F.layer_norm(
        x,
        normalized_shape=normalized_shape,
        weight=weight,
        bias=bias,
        eps=float(eps),
    )