import numbers
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_DEFAULT_EPS = 1e-5
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _layer_norm_small_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    stride_xm,
    stride_ym,
    n_cols,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x_row_ptr = x_ptr + row * stride_xm
    y_row_ptr = y_ptr + row * stride_ym

    x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    sum_acc = tl.sum(x, axis=0)
    sq_acc = tl.sum(x * x, axis=0)

    mean = sum_acc / n_cols
    var = sq_acc / n_cols - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + eps)

    y = (x - mean) * rstd
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    if HAS_BIAS:
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y + b

    tl.store(y_row_ptr + cols, y, mask=mask)


@triton.jit
def _layer_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    stride_xm,
    stride_ym,
    n_cols,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    cols_base = tl.arange(0, BLOCK_SIZE)

    x_row_ptr = x_ptr + row * stride_xm
    y_row_ptr = y_ptr + row * stride_ym

    sum_acc = tl.zeros((), dtype=tl.float32)
    sq_acc = tl.zeros((), dtype=tl.float32)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + cols_base
        mask = cols < n_cols
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sum_acc += tl.sum(x, axis=0)
        sq_acc += tl.sum(x * x, axis=0)

    mean = sum_acc / n_cols
    var = sq_acc / n_cols - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + eps)

    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + cols_base
        mask = cols < n_cols
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + b
        tl.store(y_row_ptr + cols, y, mask=mask)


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


def _extract_explicit_norm_eps(inputs):
    explicit_norm = None
    eps = None
    for a in inputs:
        if explicit_norm is None:
            if _is_int_seq(a):
                explicit_norm = _to_norm_tuple(a)
                continue
            if isinstance(a, numbers.Integral) and not isinstance(a, bool):
                explicit_norm = (int(a),)
                continue
        if eps is None and isinstance(a, numbers.Real) and not isinstance(a, numbers.Integral):
            eps = float(a)
    return explicit_norm, (_DEFAULT_EPS if eps is None else eps)


def _infer_normalized_shape(
    x: torch.Tensor,
    explicit_norm: Optional[Tuple[int, ...]],
    weight,
    bias,
) -> Tuple[int, ...]:
    if explicit_norm is not None:
        return explicit_norm
    if torch.is_tensor(weight):
        return tuple(weight.shape)
    if torch.is_tensor(bias):
        return tuple(bias.shape)
    if x.ndim == 0:
        return ()
    return (int(x.shape[-1]),)


def _candidate_from_x_index(inputs, x_idx: int):
    explicit_norm, eps = _extract_explicit_norm_eps(inputs)
    x = inputs[x_idx]
    param_slots = []
    for i, a in enumerate(inputs):
        if i == x_idx:
            continue
        if torch.is_tensor(a) or a is None:
            param_slots.append(a)
    weight = param_slots[0] if len(param_slots) > 0 else None
    bias = param_slots[1] if len(param_slots) > 1 else None
    normalized_shape = _infer_normalized_shape(x, explicit_norm, weight, bias)
    return x, normalized_shape, weight, bias, eps


def _candidate_score(x, normalized_shape, weight, bias, x_idx: int):
    if not torch.is_tensor(x):
        return None
    ns = tuple(normalized_shape)
    if len(ns) > x.ndim:
        return None
    if len(ns) > 0 and tuple(x.shape[-len(ns):]) != ns:
        return None
    if weight is not None:
        if not torch.is_tensor(weight) or tuple(weight.shape) != ns:
            return None
        if weight.device != x.device:
            return None
    if bias is not None:
        if not torch.is_tensor(bias) or tuple(bias.shape) != ns:
            return None
        if bias.device != x.device:
            return None
    score = (
        1 if x.ndim > len(ns) else 0,
        1 if x.ndim >= 2 else 0,
        1 if weight is not None else 0,
        1 if bias is not None else 0,
        int(x.ndim),
        int(x.numel()),
        -int(x_idx),
    )
    return score


def _parse_inputs(inputs):
    tensor_indices = [i for i, a in enumerate(inputs) if torch.is_tensor(a)]
    if not tensor_indices:
        raise TypeError("expected at least one tensor input")

    best = None
    best_score = None
    for x_idx in tensor_indices:
        cand = _candidate_from_x_index(inputs, x_idx)
        score = _candidate_score(*cand[:4], x_idx)
        if score is None:
            continue
        if best is None or score > best_score:
            best = cand
            best_score = score

    if best is not None:
        return best

    x_idx = max(
        tensor_indices,
        key=lambda i: (
            1 if inputs[i].ndim > 1 else 0,
            inputs[i].ndim,
            inputs[i].numel(),
            -i,
        ),
    )
    return _candidate_from_x_index(inputs, x_idx)


def _next_power_of_2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (int(x - 1).bit_length())


def _select_small_config(n_cols: int):
    block_size = min(1024, _next_power_of_2(n_cols))
    if block_size <= 64:
        return block_size, 1, 2
    if block_size <= 128:
        return block_size, 2, 2
    if block_size <= 256:
        return block_size, 4, 2
    return block_size, 8, 1


def _select_generic_config(n_cols: int):
    if n_cols <= 4096:
        return 256, 4, 2
    return 512, 8, 1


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
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    if len(normalized_shape) != 1:
        return False
    if x.ndim == 0:
        return False

    n_cols = int(normalized_shape[0])
    if x.shape[-1] != n_cols:
        return False

    if weight is not None:
        if (not torch.is_tensor(weight)) or (not weight.is_cuda):
            return False
        if weight.dtype != x.dtype or weight.ndim != 1 or weight.numel() != n_cols:
            return False

    if bias is not None:
        if (not torch.is_tensor(bias)) or (not bias.is_cuda):
            return False
        if bias.dtype != x.dtype or bias.ndim != 1 or bias.numel() != n_cols:
            return False

    return True


def _triton_layer_norm_1d(
    x: torch.Tensor,
    weight,
    bias,
    eps: float,
):
    orig_shape = x.shape
    n_cols = int(orig_shape[-1])

    x_work = x if x.stride(-1) == 1 else x.contiguous()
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

    grid = (x_2d.shape[0],)

    if n_cols <= 1024:
        block_size, num_warps, num_stages = _select_small_config(n_cols)
        _layer_norm_small_fwd_kernel[grid](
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
    else:
        block_size, num_warps, num_stages = _select_generic_config(n_cols)
        _layer_norm_fwd_kernel[grid](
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
    normalized_shape = tuple(normalized_shape)

    if _can_use_triton(x, normalized_shape, weight, bias):
        return _triton_layer_norm_1d(x, weight, bias, eps)

    return F.layer_norm(
        x,
        normalized_shape=normalized_shape,
        weight=weight,
        bias=bias,
        eps=float(eps),
    )