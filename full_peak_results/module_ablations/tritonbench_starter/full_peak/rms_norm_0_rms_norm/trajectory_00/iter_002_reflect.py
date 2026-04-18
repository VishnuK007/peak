import numbers
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None

__all__ = ["run"]


def _is_tensor(x: Any) -> bool:
    return torch.is_tensor(x)


def _is_module(x: Any) -> bool:
    return isinstance(x, nn.Module)


def _is_number(x: Any) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _is_shape_arg(x: Any) -> bool:
    if isinstance(x, torch.Size):
        return True
    if isinstance(x, int) and not isinstance(x, bool):
        return True
    if isinstance(x, (tuple, list)) and all(isinstance(v, int) and not isinstance(v, bool) for v in x):
        return True
    return False


def _shape_tuple(x: Any) -> Optional[Tuple[int, ...]]:
    if x is None:
        return None
    if isinstance(x, torch.Size):
        return tuple(int(v) for v in x)
    if isinstance(x, int) and not isinstance(x, bool):
        return (int(x),)
    if isinstance(x, (tuple, list)) and all(isinstance(v, int) and not isinstance(v, bool) for v in x):
        return tuple(int(v) for v in x)
    return None


def _prod(xs: Sequence[int]) -> int:
    p = 1
    for v in xs:
        p *= int(v)
    return p


def _default_eps(x: torch.Tensor) -> float:
    if x.dtype.is_floating_point:
        return float(torch.finfo(x.dtype).eps)
    return float(torch.finfo(torch.float32).eps)


def _module_weight(module: nn.Module) -> Optional[torch.Tensor]:
    w = getattr(module, "weight", None)
    return w if torch.is_tensor(w) else None


def _module_eps(module: nn.Module, x: torch.Tensor) -> float:
    for name in ("eps", "variance_epsilon", "variance_eps"):
        if hasattr(module, name):
            v = getattr(module, name)
            if v is None:
                return _default_eps(x)
            return float(v)
    return _default_eps(x)


def _module_normalized_shape(module: nn.Module, weight: Optional[torch.Tensor]) -> Optional[Tuple[int, ...]]:
    if hasattr(module, "normalized_shape"):
        s = _shape_tuple(getattr(module, "normalized_shape"))
        if s is not None:
            return s
    if weight is not None:
        return tuple(int(v) for v in weight.shape)
    return None


_RMSNORM_CLS = getattr(nn, "RMSNorm", None)


def _is_standard_rmsnorm_module(module: nn.Module) -> bool:
    return _RMSNORM_CLS is not None and isinstance(module, _RMSNORM_CLS)


class _Spec:
    __slots__ = ("x", "weight", "normalized_shape", "eps", "module", "exact_module_call")

    def __init__(
        self,
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        normalized_shape: Optional[Tuple[int, ...]],
        eps: Optional[float],
        module: Optional[nn.Module],
        exact_module_call: bool,
    ):
        self.x = x
        self.weight = weight
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.module = module
        self.exact_module_call = exact_module_call


def _extract_scalar_eps(inputs: Sequence[Any]) -> Optional[float]:
    eps = None
    for v in inputs:
        if _is_number(v):
            eps = float(v)
    return eps


def _extract_explicit_shape(inputs: Sequence[Any]) -> Optional[Tuple[int, ...]]:
    shape = None
    for v in inputs:
        if _is_shape_arg(v):
            shape = _shape_tuple(v)
    return shape


def _tensor_sort_key(t: torch.Tensor) -> Tuple[int, int]:
    return (int(t.numel()), int(t.ndim))


def _parse_with_module(inputs: Sequence[Any]) -> Optional[_Spec]:
    modules = [v for v in inputs if _is_module(v)]
    if not modules:
        return None

    module = modules[0]
    tensors = [v for v in inputs if _is_tensor(v)]
    if not tensors:
        raise TypeError("rms_norm: expected at least one tensor input")

    explicit_eps = _extract_scalar_eps(inputs)
    explicit_shape = _extract_explicit_shape(inputs)

    mod_weight = _module_weight(module)
    mod_shape = _module_normalized_shape(module, mod_weight)

    if len(tensors) == 1:
        x = tensors[0]
        weight = mod_weight
        exact_module_call = explicit_shape is None and explicit_eps is None
    else:
        x = None
        for t in tensors:
            if mod_weight is not None and t.data_ptr() == mod_weight.data_ptr():
                continue
            if mod_shape is None or tuple(t.shape) != tuple(mod_shape):
                if x is None or _tensor_sort_key(t) > _tensor_sort_key(x):
                    x = t
        if x is None:
            for t in tensors:
                if mod_weight is not None and t.data_ptr() == mod_weight.data_ptr():
                    continue
                x = t
                break
        if x is None:
            x = max(tensors, key=_tensor_sort_key)

        weight = None
        if mod_shape is not None:
            for t in tensors:
                if t is x:
                    continue
                if tuple(t.shape) == tuple(mod_shape):
                    weight = t
                    break
        if weight is None:
            weight = mod_weight

        exact_module_call = (
            explicit_shape is None
            and explicit_eps is None
            and len([t for t in tensors if t is not x]) == 0
        )

    shape = explicit_shape if explicit_shape is not None else mod_shape
    if shape is None and weight is not None:
        shape = tuple(int(v) for v in weight.shape)

    eps = explicit_eps if explicit_eps is not None else _module_eps(module, x)

    return _Spec(
        x=x,
        weight=weight,
        normalized_shape=shape,
        eps=eps,
        module=module,
        exact_module_call=exact_module_call,
    )


def _parse_tensor_only(inputs: Sequence[Any]) -> Optional[_Spec]:
    items = list(inputs)

    if len(items) == 1 and _is_tensor(items[0]):
        return _Spec(
            x=items[0],
            weight=None,
            normalized_shape=None,
            eps=None,
            module=None,
            exact_module_call=False,
        )

    if len(items) == 2:
        a, b = items
        if _is_tensor(a) and _is_tensor(b):
            return _Spec(
                x=a,
                weight=b,
                normalized_shape=tuple(int(v) for v in b.shape),
                eps=None,
                module=None,
                exact_module_call=False,
            )
        if _is_tensor(a) and _is_shape_arg(b):
            return _Spec(
                x=a,
                weight=None,
                normalized_shape=_shape_tuple(b),
                eps=None,
                module=None,
                exact_module_call=False,
            )
        if _is_shape_arg(a) and _is_tensor(b):
            return _Spec(
                x=b,
                weight=None,
                normalized_shape=_shape_tuple(a),
                eps=None,
                module=None,
                exact_module_call=False,
            )

    if len(items) == 3:
        a, b, c = items
        if _is_tensor(a) and _is_shape_arg(b) and _is_tensor(c):
            return _Spec(
                x=a,
                weight=c,
                normalized_shape=_shape_tuple(b),
                eps=None,
                module=None,
                exact_module_call=False,
            )
        if _is_shape_arg(a) and _is_tensor(b) and _is_tensor(c):
            return _Spec(
                x=b,
                weight=c,
                normalized_shape=_shape_tuple(a),
                eps=None,
                module=None,
                exact_module_call=False,
            )
        if _is_tensor(a) and _is_tensor(b) and _is_number(c):
            return _Spec(
                x=a,
                weight=b,
                normalized_shape=tuple(int(v) for v in b.shape),
                eps=float(c),
                module=None,
                exact_module_call=False,
            )
        if _is_tensor(a) and _is_shape_arg(b) and _is_number(c):
            return _Spec(
                x=a,
                weight=None,
                normalized_shape=_shape_tuple(b),
                eps=float(c),
                module=None,
                exact_module_call=False,
            )
        if _is_shape_arg(a) and _is_tensor(b) and _is_number(c):
            return _Spec(
                x=b,
                weight=None,
                normalized_shape=_shape_tuple(a),
                eps=float(c),
                module=None,
                exact_module_call=False,
            )

    if len(items) == 4:
        a, b, c, d = items
        if _is_tensor(a) and _is_shape_arg(b) and _is_tensor(c) and _is_number(d):
            return _Spec(
                x=a,
                weight=c,
                normalized_shape=_shape_tuple(b),
                eps=float(d),
                module=None,
                exact_module_call=False,
            )
        if _is_shape_arg(a) and _is_tensor(b) and _is_tensor(c) and _is_number(d):
            return _Spec(
                x=b,
                weight=c,
                normalized_shape=_shape_tuple(a),
                eps=float(d),
                module=None,
                exact_module_call=False,
            )
        if _is_tensor(a) and _is_tensor(b) and _is_shape_arg(c) and _is_number(d):
            return _Spec(
                x=a,
                weight=b,
                normalized_shape=_shape_tuple(c),
                eps=float(d),
                module=None,
                exact_module_call=False,
            )

    tensors = [v for v in items if _is_tensor(v)]
    if not tensors:
        return None

    explicit_eps = _extract_scalar_eps(items)
    explicit_shape = _extract_explicit_shape(items)

    x = None
    if explicit_shape is not None:
        for t in tensors:
            if tuple(int(v) for v in t.shape) != tuple(explicit_shape):
                if x is None or _tensor_sort_key(t) > _tensor_sort_key(x):
                    x = t
    if x is None:
        x = max(tensors, key=_tensor_sort_key)

    weight = None
    for t in tensors:
        if t is x:
            continue
        if explicit_shape is not None and tuple(int(v) for v in t.shape) == tuple(explicit_shape):
            weight = t
            break
    if weight is None:
        others = [t for t in tensors if t is not x]
        if others:
            weight = min(others, key=_tensor_sort_key)

    shape = explicit_shape
    if shape is None and weight is not None:
        shape = tuple(int(v) for v in weight.shape)

    return _Spec(
        x=x,
        weight=weight,
        normalized_shape=shape,
        eps=explicit_eps,
        module=None,
        exact_module_call=False,
    )


def _parse_inputs(inputs: Sequence[Any]) -> _Spec:
    spec = _parse_with_module(inputs)
    if spec is not None:
        return spec
    spec = _parse_tensor_only(inputs)
    if spec is not None:
        return spec
    raise TypeError(f"unsupported rms_norm input signature: {[type(v) for v in inputs]}")


def _reference_rms_norm(
    x: torch.Tensor,
    normalized_shape: Optional[Tuple[int, ...]],
    weight: Optional[torch.Tensor],
    eps: Optional[float],
) -> torch.Tensor:
    if normalized_shape is None:
        if weight is not None:
            normalized_shape = tuple(int(v) for v in weight.shape)
        else:
            normalized_shape = (int(x.shape[-1]),)

    if hasattr(F, "rms_norm"):
        try:
            return F.rms_norm(x, normalized_shape, weight, eps)
        except TypeError:
            if eps is None:
                return F.rms_norm(x, normalized_shape, weight)
            return F.rms_norm(x, normalized_shape, weight, float(eps))
        except Exception:
            pass

    if eps is None:
        eps = _default_eps(x)

    nd = len(normalized_shape)
    dims = tuple(range(x.ndim - nd, x.ndim))
    acc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else x.dtype
    xf = x.to(acc_dtype)
    var = (xf * xf).mean(dim=dims, keepdim=True)
    y = xf * torch.rsqrt(var + float(eps))
    if weight is not None:
        y = y * weight.to(y.dtype)
        out_dtype = torch.promote_types(x.dtype, weight.dtype)
    else:
        out_dtype = x.dtype
    return y.to(out_dtype)


def _can_use_triton(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    normalized_shape: Optional[Tuple[int, ...]],
    eps: Optional[float],
) -> bool:
    if triton is None or tl is None:
        return False
    if weight is None:
        return False
    if not x.is_cuda or not weight.is_cuda:
        return False
    if x.device != weight.device:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if weight.dtype != x.dtype:
        return False
    if normalized_shape is None:
        normalized_shape = tuple(int(v) for v in weight.shape)
    if len(normalized_shape) < 1:
        return False
    if tuple(int(v) for v in weight.shape) != tuple(normalized_shape):
        return False
    if x.ndim < len(normalized_shape):
        return False
    if tuple(int(v) for v in x.shape[-len(normalized_shape):]) != tuple(normalized_shape):
        return False
    h = _prod(normalized_shape)
    if h <= 0 or weight.numel() != h:
        return False
    if x.numel() == 0 or x.numel() % h != 0:
        return False
    if not x.is_contiguous():
        return False
    if eps is not None:
        try:
            float(eps)
        except Exception:
            return False
    return True


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 128}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
        ],
        key=["H"],
    )
    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        H,
        stride_xm,
        stride_xh,
        stride_ym,
        stride_yh,
        stride_wh,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)

        x_row_ptr = x_ptr + row * stride_xm
        y_row_ptr = y_ptr + row * stride_ym

        sumsq = tl.zeros((), dtype=tl.float32)

        for start in range(0, H, BLOCK_SIZE):
            offs = start + cols
            mask = offs < H
            x = tl.load(x_row_ptr + offs * stride_xh, mask=mask, other=0.0).to(tl.float32)
            sumsq += tl.sum(x * x, axis=0)

        inv_rms = tl.rsqrt(sumsq / H + eps)

        for start in range(0, H, BLOCK_SIZE):
            offs = start + cols
            mask = offs < H
            x = tl.load(x_row_ptr + offs * stride_xh, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs * stride_wh, mask=mask, other=0.0).to(tl.float32)
            y = x * inv_rms * w
            tl.store(y_row_ptr + offs * stride_yh, y, mask=mask)


def _rms_norm_triton(
    x: torch.Tensor,
    weight: torch.Tensor,
    normalized_shape: Tuple[int, ...],
    eps: Optional[float],
) -> torch.Tensor:
    h = _prod(normalized_shape)
    x2 = x.view(-1, h)
    w = weight.contiguous().view(h)
    y = torch.empty_like(x)
    y2 = y.view(-1, h)

    _rms_norm_fwd_kernel[(x2.shape[0],)](
        x2,
        w,
        y2,
        h,
        x2.stride(0),
        x2.stride(1),
        y2.stride(0),
        y2.stride(1),
        w.stride(0),
        _default_eps(x) if eps is None else float(eps),
    )
    return y


def run(*inputs):
    spec = _parse_inputs(inputs)

    x = spec.x
    weight = spec.weight
    normalized_shape = spec.normalized_shape

    if normalized_shape is None and weight is not None:
        normalized_shape = tuple(int(v) for v in weight.shape)
    if normalized_shape is None:
        normalized_shape = (int(x.shape[-1]),)

    if spec.module is not None and spec.exact_module_call and not _is_standard_rmsnorm_module(spec.module):
        return spec.module(x)

    eps = spec.eps
    if spec.module is not None and eps is None:
        eps = _module_eps(spec.module, x)

    if _can_use_triton(x, weight, normalized_shape, eps):
        return _rms_norm_triton(x, weight, normalized_shape, eps)

    if spec.module is not None and spec.exact_module_call:
        try:
            return spec.module(x)
        except Exception:
            pass

    return _reference_rms_norm(x, normalized_shape, weight, eps)