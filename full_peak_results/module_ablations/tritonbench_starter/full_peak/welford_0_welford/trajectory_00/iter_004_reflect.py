import math
import numbers
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_DEFAULT_EPS = 1e-5
_SUPPORTED_TRITON_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_UNSET = object()


def _is_int_seq(x) -> bool:
    if isinstance(x, torch.Size):
        return True
    if isinstance(x, (tuple, list)):
        return all(isinstance(v, numbers.Integral) and not isinstance(v, bool) for v in x)
    return False


def _is_norm_obj(x) -> bool:
    return (isinstance(x, numbers.Integral) and not isinstance(x, bool)) or _is_int_seq(x)


def _to_norm_tuple(x) -> Tuple[int, ...]:
    if isinstance(x, torch.Size):
        return tuple(int(v) for v in x)
    if isinstance(x, (tuple, list)):
        return tuple(int(v) for v in x)
    if isinstance(x, numbers.Integral) and not isinstance(x, bool):
        return (int(x),)
    raise TypeError(f"invalid normalized_shape: {x!r}")


def _shape_tuple(t: torch.Tensor) -> Tuple[int, ...]:
    return tuple(int(v) for v in t.shape)


def _tail_matches(x: torch.Tensor, norm: Tuple[int, ...]) -> bool:
    if len(norm) == 0:
        return x.ndim == 0
    if x.ndim < len(norm):
        return False
    return tuple(int(v) for v in x.shape[-len(norm):]) == norm


def _extract_eps(inputs) -> float:
    for a in inputs:
        if isinstance(a, numbers.Real) and not isinstance(a, bool) and not isinstance(a, numbers.Integral):
            return float(a)
    return float(_DEFAULT_EPS)


def _find_layout(inputs):
    tensors: List[Tuple[int, torch.Tensor]] = [(i, a) for i, a in enumerate(inputs) if torch.is_tensor(a)]
    if not tensors:
        raise TypeError("expected at least one tensor input")

    explicit_norms: List[Tuple[int, Tuple[int, ...]]] = []
    for i, a in enumerate(inputs):
        if _is_norm_obj(a):
            explicit_norms.append((i, _to_norm_tuple(a)))

    candidates = []
    for x_idx, x in tensors:
        if x.ndim == 0:
            continue

        norm_candidates: List[Tuple[Tuple[int, ...], Tuple[str, Optional[int]]]] = []

        for src_idx, norm in explicit_norms:
            if _tail_matches(x, norm):
                norm_candidates.append((norm, ("explicit", src_idx)))

        for t_idx, t in tensors:
            if t_idx == x_idx:
                continue
            tshape = _shape_tuple(t)
            if len(tshape) > 0 and _tail_matches(x, tshape):
                norm_candidates.append((tshape, ("tensor", t_idx)))

        norm_candidates.append(((int(x.shape[-1]),), ("default", None)))

        seen = set()
        deduped = []
        for norm, src in norm_candidates:
            if norm not in seen:
                seen.add(norm)
                deduped.append((norm, src))

        x_numel_score = int(math.log2(max(int(x.numel()), 1)))
        for norm, src in deduped:
            param_count = 0
            for t_idx, t in tensors:
                if t_idx != x_idx and _shape_tuple(t) == norm:
                    param_count += 1
            score = (
                1 if src[0] == "explicit" else 0,
                1 if param_count > 0 else 0,
                1 if x.ndim > len(norm) else 0,
                len(norm),
                x_numel_score,
                x.ndim,
                param_count,
                -x_idx,
            )
            candidates.append((score, x_idx, norm, src))

    if candidates:
        _, x_idx, normalized_shape, norm_src = max(candidates, key=lambda z: z[0])
        x = inputs[x_idx]
    else:
        x_idx, x = max(
            tensors,
            key=lambda kv: (
                int(kv[1].ndim),
                int(math.log2(max(int(kv[1].numel()), 1))),
                -kv[0],
            ),
        )
        if explicit_norms:
            normalized_shape = explicit_norms[0][1]
            norm_src = ("explicit", explicit_norms[0][0])
        else:
            normalized_shape = (int(x.shape[-1]),) if x.ndim > 0 else ()
            norm_src = ("default", None)

    weight = _UNSET
    bias = _UNSET
    skip_idxs = {x_idx}
    if norm_src[0] == "explicit" and norm_src[1] is not None:
        skip_idxs.add(int(norm_src[1]))

    for i, a in enumerate(inputs):
        if i in skip_idxs:
            continue
        if _is_norm_obj(a):
            continue
        if isinstance(a, numbers.Real) and not isinstance(a, bool) and not isinstance(a, numbers.Integral):
            continue

        if a is None:
            if weight is _UNSET:
                weight = None
            elif bias is _UNSET:
                bias = None
            continue

        if torch.is_tensor(a) and _shape_tuple(a) == normalized_shape:
            if weight is _UNSET:
                weight = a
            elif bias is _UNSET:
                bias = a

    if weight is _UNSET:
        weight = None
    if bias is _UNSET:
        bias = None

    eps = _extract_eps(inputs)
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
    if x.ndim == 0:
        return False
    if len(normalized_shape) != 1:
        return False

    n_cols = int(normalized_shape[0])
    if n_cols <= 0:
        return False
    if int(x.shape[-1]) != n_cols:
        return False

    if weight is not None:
        if not torch.is_tensor(weight):
            return False
        if not weight.is_cuda or weight.device != x.device:
            return False
        if weight.dtype != x.dtype:
            return False
        if _shape_tuple(weight) != normalized_shape:
            return False

    if bias is not None:
        if not torch.is_tensor(bias):
            return False
        if not bias.is_cuda or bias.device != x.device:
            return False
        if bias.dtype != x.dtype:
            return False
        if _shape_tuple(bias) != normalized_shape:
            return False

    return True


def _select_config(n_cols: int):
    if n_cols <= 64:
        return 64, 2, 4
    if n_cols <= 128:
        return 128, 4, 4
    if n_cols <= 256:
        return 256, 4, 4
    if n_cols <= 1024:
        return 256, 4, 2
    if n_cols <= 2048:
        return 256, 8, 2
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
    y_2d = torch.empty_like(x_2d)

    if weight is not None and not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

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
    x, normalized_shape, weight, bias, eps = _find_layout(inputs)

    if _can_use_triton(x, normalized_shape, weight, bias):
        return _triton_layer_norm_1d(x, weight, bias, eps)

    return F.layer_norm(
        x,
        normalized_shape=normalized_shape,
        weight=weight,
        bias=bias,
        eps=float(eps),
    )