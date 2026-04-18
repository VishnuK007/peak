import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None


_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


if triton is not None and tl is not None:
    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        y_ptr,
        w_ptr,
        stride_x_row,
        stride_y_row,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_x = x_ptr + pid * stride_x_row
        row_y = y_ptr + pid * stride_y_row
        offs = tl.arange(0, BLOCK_SIZE)

        acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

        col = 0
        while col < n_cols:
            idx = col + offs
            mask = idx < n_cols
            x = tl.load(row_x + idx, mask=mask, other=0.0).to(tl.float32)
            acc += tl.where(mask, x * x, 0.0)
            col += BLOCK_SIZE

        mean_sq = tl.sum(acc, axis=0) / n_cols
        inv_rms = tl.rsqrt(mean_sq + eps)

        col = 0
        while col < n_cols:
            idx = col + offs
            mask = idx < n_cols
            y = tl.load(row_x + idx, mask=mask, other=0.0).to(tl.float32) * inv_rms
            if HAS_WEIGHT:
                w = tl.load(w_ptr + idx, mask=mask, other=1.0).to(tl.float32)
                y = y * w
            tl.store(row_y + idx, y, mask=mask)
            col += BLOCK_SIZE
else:
    _rms_norm_fwd_kernel = None


def _canonical_shape(v):
    if v is None:
        return None
    if isinstance(v, int) and not isinstance(v, bool):
        return (int(v),)
    if isinstance(v, torch.Size):
        return tuple(int(x) for x in v)
    if isinstance(v, (tuple, list)) and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        return tuple(int(x) for x in v)
    return None


def _default_eps(x, eps):
    if eps is not None:
        return float(eps)
    return float(torch.finfo(x.dtype).eps)


def _manual_rms_norm(x, normalized_shape, weight=None, eps=None):
    normalized_shape = _canonical_shape(normalized_shape)
    if normalized_shape is None:
        normalized_shape = (x.shape[-1],)
    eps = _default_eps(x, eps)
    dims = tuple(range(x.ndim - len(normalized_shape), x.ndim))
    x_fp32 = x.to(torch.float32)
    y = x_fp32 * torch.rsqrt(torch.mean(x_fp32 * x_fp32, dim=dims, keepdim=True) + eps)
    if weight is not None:
        view_shape = (1,) * (x.ndim - len(normalized_shape)) + tuple(normalized_shape)
        y = y * weight.reshape(view_shape).to(torch.float32)
    return y.to(x.dtype)


def _functional_rms_norm(x, normalized_shape, weight=None, eps=None):
    normalized_shape = _canonical_shape(normalized_shape)
    if normalized_shape is None:
        normalized_shape = (x.shape[-1],)
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, normalized_shape, weight, eps)
    return _manual_rms_norm(x, normalized_shape, weight, eps)


def _select_config(n_cols):
    if n_cols <= 64:
        return 64, 2, 2
    if n_cols <= 128:
        return 128, 4, 2
    return 256, 4, 2


def _can_use_triton(x, weight, normalized_shape, eps):
    if _rms_norm_fwd_kernel is None:
        return False
    if not torch.is_tensor(x):
        return False
    if x.device.type != "cuda":
        return False
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    if x.ndim < 1 or x.numel() == 0:
        return False
    if not x.is_contiguous():
        return False
    if x.stride(-1) != 1:
        return False

    if torch.is_grad_enabled():
        if x.requires_grad:
            return False
        if weight is not None and getattr(weight, "requires_grad", False):
            return False

    normalized_shape = _canonical_shape(normalized_shape)
    if normalized_shape is None or len(normalized_shape) != 1:
        return False
    if normalized_shape[0] != x.shape[-1]:
        return False

    if weight is not None:
        if not torch.is_tensor(weight):
            return False
        if weight.device != x.device:
            return False
        if weight.dtype != x.dtype:
            return False
        if not weight.is_contiguous():
            return False
        if weight.ndim != 1:
            return False
        if weight.numel() != x.shape[-1]:
            return False

    _ = _default_eps(x, eps)
    return True


def _triton_rms_norm(x, weight=None, eps=None):
    n_cols = x.shape[-1]
    x2 = x.view(-1, n_cols)
    y = torch.empty_like(x)
    y2 = y.view(-1, n_cols)

    block_size, num_warps, num_stages = _select_config(n_cols)
    rows = x2.shape[0]
    eps = _default_eps(x, eps)

    w_ptr = weight if weight is not None else x2

    _rms_norm_fwd_kernel[(rows,)](
        x2,
        y2,
        w_ptr,
        x2.stride(0),
        y2.stride(0),
        n_cols,
        eps,
        HAS_WEIGHT=weight is not None,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y


def _run_rms_norm_impl(x, weight=None, normalized_shape=None, eps=None):
    normalized_shape = _canonical_shape(normalized_shape)
    if normalized_shape is None:
        if weight is not None and torch.is_tensor(weight):
            normalized_shape = tuple(weight.shape)
        else:
            normalized_shape = (x.shape[-1],)

    if _can_use_triton(x, weight, normalized_shape, eps):
        return _triton_rms_norm(x, weight, eps)
    return _functional_rms_norm(x, normalized_shape, weight, eps)


def _score_tensor_for_x(t):
    return (int(t.ndim), int(t.numel()))


def _choose_x_tensor(tensors, explicit_shape=None):
    if explicit_shape is not None:
        matches = [t for t in tensors if t.ndim >= len(explicit_shape) and tuple(t.shape[-len(explicit_shape):]) == tuple(explicit_shape)]
        if matches:
            return max(matches, key=_score_tensor_for_x)
    return max(tensors, key=_score_tensor_for_x)


def _choose_weight_tensor(tensors, x, normalized_shape=None):
    for t in tensors:
        if t is x:
            continue
        if normalized_shape is not None and tuple(t.shape) == tuple(normalized_shape):
            return t
    for t in tensors:
        if t is x:
            continue
        if t.ndim == 1 and t.numel() == x.shape[-1]:
            return t
    for t in tensors:
        if t is x:
            continue
        if t.ndim <= x.ndim and tuple(x.shape[-t.ndim:]) == tuple(t.shape):
            return t
    return None


def _parse_non_tensor_metadata(args):
    explicit_shape = None
    eps = None
    for a in args:
        if torch.is_tensor(a):
            continue
        s = _canonical_shape(a)
        if explicit_shape is None and s is not None:
            explicit_shape = s
            continue
        if eps is None and isinstance(a, (float, int)) and not isinstance(a, bool):
            eps = float(a)
    return explicit_shape, eps


def _parse_functional_rms_norm_inputs(args):
    tensors = [a for a in args if torch.is_tensor(a)]
    if not tensors:
        raise TypeError("run(*inputs) expected RMSNorm-compatible inputs")

    explicit_shape, eps = _parse_non_tensor_metadata(args)
    x = _choose_x_tensor(tensors, explicit_shape)
    weight = _choose_weight_tensor(tensors, x, explicit_shape)

    normalized_shape = explicit_shape
    if normalized_shape is None:
        if weight is not None:
            normalized_shape = tuple(weight.shape)
        else:
            normalized_shape = (x.shape[-1],)

    return x, weight, normalized_shape, eps


def _looks_like_rmsnorm_module(mod):
    name = mod.__class__.__name__.lower()
    if "rms" in name and "norm" in name:
        return True
    if hasattr(mod, "normalized_shape") and hasattr(mod, "eps") and hasattr(mod, "weight"):
        return True
    return False


def _run_from_rmsnorm_module(mod, others):
    tensors = [a for a in others if torch.is_tensor(a)]
    if not tensors:
        return mod(*others)

    x = _choose_x_tensor(tensors)
    weight = getattr(mod, "weight", None)
    normalized_shape = _canonical_shape(getattr(mod, "normalized_shape", None))
    if normalized_shape is None:
        if weight is not None and torch.is_tensor(weight):
            normalized_shape = tuple(weight.shape)
        else:
            normalized_shape = (x.shape[-1],)
    eps = getattr(mod, "eps", None)
    return _run_rms_norm_impl(x, weight, normalized_shape, eps)


def _looks_like_rmsnorm_function(fn):
    parts = []
    for attr in ("__name__", "__qualname__", "__module__"):
        v = getattr(fn, attr, None)
        if isinstance(v, str):
            parts.append(v.lower())
    try:
        parts.append(str(fn).lower())
    except Exception:
        pass
    text = " ".join(parts)
    return ("rms_norm" in text) or ("rmsnorm" in text) or ("rms" in text and "norm" in text)


def run(*inputs):
    if not inputs:
        raise TypeError("run(*inputs) expected at least one input")

    first = inputs[0]

    if isinstance(first, nn.Module):
        if _looks_like_rmsnorm_module(first):
            try:
                return _run_from_rmsnorm_module(first, inputs[1:])
            except Exception:
                return first(*inputs[1:])
        return first(*inputs[1:])

    if callable(first) and not torch.is_tensor(first) and not isinstance(first, type):
        bound_self = getattr(first, "__self__", None)
        if isinstance(bound_self, nn.Module) and _looks_like_rmsnorm_module(bound_self):
            try:
                return _run_from_rmsnorm_module(bound_self, inputs[1:])
            except Exception:
                return first(*inputs[1:])

        if _looks_like_rmsnorm_function(first):
            try:
                x, weight, normalized_shape, eps = _parse_functional_rms_norm_inputs(inputs[1:])
                return _run_rms_norm_impl(x, weight, normalized_shape, eps)
            except Exception:
                return first(*inputs[1:])

        return first(*inputs[1:])

    x, weight, normalized_shape, eps = _parse_functional_rms_norm_inputs(inputs)
    return _run_rms_norm_impl(x, weight, normalized_shape, eps)


__all__ = ["run"]