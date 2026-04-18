import math
from typing import Any, Optional, Tuple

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


def _is_int_like(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_float_like(x: Any) -> bool:
    return isinstance(x, float)


def _is_shape_arg(x: Any) -> bool:
    if isinstance(x, torch.Size):
        return True
    if _is_int_like(x):
        return True
    if isinstance(x, (tuple, list)):
        return all(_is_int_like(v) for v in x)
    return False


def _shape_tuple(x: Any) -> Optional[Tuple[int, ...]]:
    if x is None:
        return None
    if isinstance(x, torch.Size):
        return tuple(int(v) for v in x)
    if _is_int_like(x):
        return (int(x),)
    if isinstance(x, (tuple, list)) and all(_is_int_like(v) for v in x):
        return tuple(int(v) for v in x)
    return None


def _default_eps(x: torch.Tensor) -> float:
    return float(torch.finfo(x.dtype).eps)


def _module_eps(module: nn.Module, x: torch.Tensor) -> float:
    for name in ("eps", "variance_epsilon", "variance_eps"):
        if hasattr(module, name):
            v = getattr(module, name)
            if v is None:
                return _default_eps(x)
            return float(v)
    return _default_eps(x)


def _module_weight(module: nn.Module) -> Optional[torch.Tensor]:
    w = getattr(module, "weight", None)
    return w if torch.is_tensor(w) else None


def _module_normalized_shape(module: nn.Module, weight: Optional[torch.Tensor]) -> Optional[Tuple[int, ...]]:
    if hasattr(module, "normalized_shape"):
        ns = _shape_tuple(getattr(module, "normalized_shape"))
        if ns is not None:
            return ns
    if weight is not None:
        return tuple(weight.shape)
    return None


def _prod(xs: Tuple[int, ...]) -> int:
    p = 1
    for v in xs:
        p *= int(v)
    return p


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


def _parse_with_module(inputs) -> Optional[_Spec]:
    modules = [v for v in inputs if _is_module(v)]
    if not modules:
        return None

    module = modules[0]
    tensors = [v for v in inputs if _is_tensor(v)]
    if not tensors:
        return None

    mod_weight = _module_weight(module)

    if len(tensors) == 1:
        x = tensors[0]
        weight = mod_weight
        exact_module_call = True
    else:
        x = max(tensors, key=lambda t: (t.numel(), t.ndim))
        others = [t for t in tensors if t is not x]
        weight = None
        if mod_weight is not None:
            for t in others:
                if tuple(t.shape) == tuple(mod_weight.shape):
                    weight = t
                    break
        if weight is None and others:
            weight = min(others, key=lambda t: (t.numel(), t.ndim))
        exact_module_call = (weight is mod_weight) or (
            mod_weight is not None and weight is not None and weight.data_ptr() == mod_weight.data_ptr()
        )

    eps = None
    shape = None
    for v in inputs:
        if _is_float_like(v):
            eps = float(v)
        elif _is_shape_arg(v):
            st = _shape_tuple(v)
            if st is not None:
                shape = st

    if shape is None:
        shape = _module_normalized_shape(module, weight)

    if eps is None:
        eps = _module_eps(module, x)

    return _Spec(x=x, weight=weight, normalized_shape=shape, eps=eps, module=module, exact_module_call=exact_module_call)


def _parse_tensor_only(inputs) -> Optional[_Spec]:
    n = len(inputs)

    if n == 2 and _is_tensor(inputs[0]) and _is_tensor(inputs[1]):
        x, weight = inputs
        return _Spec(x=x, weight=weight, normalized_shape=tuple(weight.shape), eps=None, module=None, exact_module_call=False)

    if n == 3:
        a, b, c = inputs
        if _is_shape_arg(a) and _is_tensor(b) and _is_tensor(c):
            return _Spec(x=b, weight=c, normalized_shape=_shape_tuple(a), eps=None, module=None, exact_module_call=False)
        if _is_tensor(a) and _is_shape_arg(b) and _is_tensor(c):
            return _Spec(x=a, weight=c, normalized_shape=_shape_tuple(b), eps=None, module=None, exact_module_call=False)
        if _is_tensor(a) and _is_tensor(b) and (_is_float_like(c) or _is_int_like(c)):
            return _Spec(
                x=a,
                weight=b,
                normalized_shape=tuple(b.shape),
                eps=float(c),
                module=None,
                exact_module_call=False,
            )

    if n == 4:
        a, b, c, d = inputs
        if _is_tensor(a) and _is_shape_arg(b) and _is_tensor(c) and (_is_float_like(d) or _is_int_like(d)):
            return _Spec(
                x=a,
                weight=c,
                normalized_shape=_shape_tuple(b),
                eps=float(d),
                module=None,
                exact_module_call=False,
            )
        if _is_shape_arg(a) and _is_tensor(b) and _is_tensor(c) and (_is_float_like(d) or _is_int_like(d)):
            return _Spec(
                x=b,
                weight=c,
                normalized_shape=_shape_tuple(a),
                eps=float(d),
                module=None,
                exact_module_call=False,
            )
        if _is_tensor(a) and _is_tensor(b) and _is_shape_arg(c) and (_is_float_like(d) or _is_int_like(d)):
            return _Spec(
                x=a,
                weight=b,
                normalized_shape=_shape_tuple(c),
                eps=float(d),
                module=None,
                exact_module_call=False,
            )

    tensors = [v for v in inputs if _is_tensor(v)]
    if not tensors:
        return None

    x = max(tensors, key=lambda t: (t.numel(), t.ndim))
    others = [t for t in tensors if t is not x]
    weight = min(others, key=lambda t: (t.numel(), t.ndim)) if others else None

    eps = None
    shape = None
    for v in inputs:
        if _is_float_like(v):
            eps = float(v)
        elif _is_shape_arg(v):
            st = _shape_tuple(v)
            if st is not None:
                shape = st

    if shape is None and weight is not None:
        shape = tuple(weight.shape)

    return _Spec(x=x, weight=weight, normalized_shape=shape, eps=eps, module=None, exact_module_call=False)


def _parse_inputs(inputs) -> _Spec:
    spec = _parse_with_module(inputs)
    if spec is not None:
        return spec
    spec = _parse_tensor_only(inputs)
    if spec is not None:
        return spec
    raise TypeError(f"unsupported rms_norm input signature: {[type(v) for v in inputs]}")


def _reference_rms_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    normalized_shape: Optional[Tuple[int, ...]],
    eps: Optional[float],
) -> torch.Tensor:
    if normalized_shape is None:
        if weight is not None:
            normalized_shape = tuple(weight.shape)
        else:
            normalized_shape = (x.shape[-1],)

    if eps is None:
        eps = _default_eps(x)

    if hasattr(F, "rms_norm"):
        try:
            return F.rms_norm(x, normalized_shape, weight, eps)
        except Exception:
            pass

    nd = len(normalized_shape)
    dims = tuple(range(x.ndim - nd, x.ndim))
    xf = x.to(torch.float32)
    variance = xf.pow(2).mean(dim=dims, keepdim=True)
    y = xf * torch.rsqrt(variance + float(eps))
    if weight is not None:
        y = y * weight
    return y.to(x.dtype if weight is None or weight.dtype == x.dtype else torch.promote_types(x.dtype, weight.dtype))


def _standardizable_to_last_dim(
    x: torch.Tensor,
    weight: torch.Tensor,
    normalized_shape: Optional[Tuple[int, ...]],
) -> bool:
    if weight is None:
        return False
    if x.ndim < weight.ndim or weight.ndim < 1:
        return False
    if normalized_shape is None:
        normalized_shape = tuple(weight.shape)
    if tuple(weight.shape) != tuple(normalized_shape):
        return False
    if tuple(x.shape[-weight.ndim:]) != tuple(weight.shape):
        return False
    return True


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
    if not _standardizable_to_last_dim(x, weight, normalized_shape):
        return False
    if x.numel() == 0 or weight.numel() == 0:
        return False
    if eps is None:
        return True
    try:
        float(eps)
    except Exception:
        return False
    return True


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 256}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=2),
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


def _rms_norm_triton(x: torch.Tensor, weight: torch.Tensor, eps: Optional[float]) -> torch.Tensor:
    if eps is None:
        eps = _default_eps(x)

    norm_shape = tuple(weight.shape)
    H = weight.numel()

    if x.is_contiguous():
        x_base = x
    else:
        x_base = x.contiguous()

    x_flat = x_base.view(-1, H)
    w_flat = weight.contiguous().view(H)
    y_base = torch.empty_like(x_base)
    y_flat = y_base.view(-1, H)

    grid = (x_flat.shape[0],)
    _rms_norm_fwd_kernel[grid](
        x_flat,
        w_flat,
        y_flat,
        H,
        x_flat.stride(0),
        x_flat.stride(1),
        y_flat.stride(0),
        y_flat.stride(1),
        w_flat.stride(0),
        float(eps),
    )
    return y_base.view_as(x_base).reshape(x.shape)


def run(*inputs):
    spec = _parse_inputs(inputs)

    x = spec.x
    weight = spec.weight
    normalized_shape = spec.normalized_shape
    eps = spec.eps

    if normalized_shape is None and weight is not None:
        normalized_shape = tuple(weight.shape)
    if eps is None:
        eps = _module_eps(spec.module, x) if spec.module is not None else _default_eps(x)

    if _can_use_triton(x, weight, normalized_shape, eps):
        return _rms_norm_triton(x, weight, eps)

    if spec.module is not None and spec.exact_module_call:
        return spec.module(x)

    return _reference_rms_norm(x, weight, normalized_shape, eps)