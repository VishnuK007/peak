import torch
import torch.nn.functional as F

DEFAULT_EPS = 1e-5


def _is_shape_suffix(full_shape, suffix_shape):
    if suffix_shape is None:
        return False
    suffix_shape = tuple(suffix_shape)
    if len(suffix_shape) > len(full_shape):
        return False
    return tuple(full_shape[-len(suffix_shape):]) == suffix_shape


def _extract_args(inputs):
    tensors = []
    eps = DEFAULT_EPS
    normalized_shape = None

    for obj in inputs:
        if isinstance(obj, torch.Tensor):
            tensors.append(obj)
        elif isinstance(obj, torch.Size):
            normalized_shape = tuple(int(v) for v in obj)
        elif isinstance(obj, (tuple, list)):
            try:
                normalized_shape = tuple(int(v) for v in obj)
            except Exception:
                pass
        elif isinstance(obj, (float, int)):
            eps = float(obj)

    if not tensors:
        raise TypeError("run(*inputs) expected at least one tensor input")

    x = None
    weight = None
    bias = None

    if len(tensors) == 1:
        x = tensors[0]

    elif len(tensors) == 2:
        a, b = tensors
        if a.dim() >= b.dim() and _is_shape_suffix(a.shape, b.shape):
            x, weight = a, b
        elif b.dim() >= a.dim() and _is_shape_suffix(b.shape, a.shape):
            x, weight = b, a
        else:
            x, weight = tensors[0], tensors[1]

    else:
        # Prefer common ordering: (weight, bias, x)
        a, b, c = tensors[:3]

        if a.shape == b.shape and _is_shape_suffix(c.shape, a.shape):
            weight, bias, x = a, b, c
        elif b.shape == c.shape and _is_shape_suffix(a.shape, b.shape):
            x, weight, bias = a, b, c
        elif a.shape == c.shape and _is_shape_suffix(b.shape, a.shape):
            weight, x, bias = a, b, c
        else:
            # Fallback: choose the highest-rank tensor as x.
            x_idx = max(range(len(tensors)), key=lambda i: (tensors[i].dim(), tensors[i].numel()))
            x = tensors[x_idx]
            others = [tensors[i] for i in range(len(tensors)) if i != x_idx]
            if len(others) >= 1:
                weight = others[0]
            if len(others) >= 2:
                bias = others[1]

    if x is None:
        raise RuntimeError("Failed to infer input tensor ordering")

    if normalized_shape is None:
        if weight is not None:
            normalized_shape = tuple(weight.shape)
        elif bias is not None:
            normalized_shape = tuple(bias.shape)
        else:
            normalized_shape = (x.shape[-1],)

    return x, weight, bias, normalized_shape, eps


def run(*inputs):
    x, weight, bias, normalized_shape, eps = _extract_args(inputs)
    return F.layer_norm(x, normalized_shape, weight, bias, eps)