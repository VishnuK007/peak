import math
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _as_tuple(normalized_shape) -> Tuple[int, ...]:
    if isinstance(normalized_shape, int):
        return (normalized_shape,)
    if isinstance(normalized_shape, torch.Size):
        return tuple(normalized_shape)
    if isinstance(normalized_shape, Sequence):
        return tuple(normalized_shape)
    raise TypeError(f"invalid normalized_shape type: {type(normalized_shape)!r}")


def _max_fused_cols(x: torch.Tensor) -> int:
    return 65536 // x.element_size()


def _pick_num_warps(block_size: int) -> int:
    if block_size <= 256:
        return 4
    return 8


def _pick_num_stages(block_size: int) -> int:
    if block_size <= 1024:
        return 4
    if block_size <= 4096:
        return 2
    return 1


def _can_use_triton_layer_norm(
    x: torch.Tensor,
    normalized_shape: Tuple[int, ...],
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> bool:
    if not _HAS_TRITON:
        return False
    if not x.is_cuda:
        return False
    if x.numel() == 0:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if len(normalized_shape) != 1:
        return False
    if normalized_shape[0] != x.shape[-1]:
        return False
    if x.shape[-1] <= 0:
        return False
    if x.shape[-1] > _max_fused_cols(x):
        return False
    if not x.is_contiguous():
        return False
    if weight is not None:
        if weight.device != x.device or weight.dtype != x.dtype:
            return False
        if tuple(weight.shape) != normalized_shape:
            return False
        if not weight.is_contiguous():
            return False
    if bias is not None:
        if bias.device != x.device or bias.dtype != x.dtype:
            return False
        if tuple(bias.shape) != normalized_shape:
            return False
        if not bias.is_contiguous():
            return False
    return True


if _HAS_TRITON:

    @triton.jit
    def _layer_norm_fwd_kernel(
        x_ptr,
        y_ptr,
        w_ptr,
        b_ptr,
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
        mask = cols < n_cols

        x_row_ptr = x_ptr + row * stride_x_row
        y_row_ptr = y_ptr + row * stride_y_row

        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / n_cols
        x_centered = tl.where(mask, x - mean, 0.0)
        var = tl.sum(x_centered * x_centered, axis=0) / n_cols
        rstd = tl.rsqrt(var + eps)

        y = x_centered * rstd

        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + b

        tl.store(y_row_ptr + cols, y, mask=mask)


class _TritonLayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float):
        n_cols = x.shape[-1]
        x_2d = x.reshape(-1, n_cols)
        y_2d = torch.empty_like(x_2d)

        ctx.normalized_shape = (n_cols,)
        ctx.eps = float(eps)
        ctx.has_weight = weight is not None
        ctx.has_bias = bias is not None
        if weight is None:
            weight_to_save = x.new_empty((0,))
        else:
            weight_to_save = weight
        if bias is None:
            bias_to_save = x.new_empty((0,))
        else:
            bias_to_save = bias
        ctx.save_for_backward(x, weight_to_save, bias_to_save)

        try:
            block_size = triton.next_power_of_2(n_cols)
            num_warps = _pick_num_warps(block_size)
            num_stages = _pick_num_stages(block_size)
            grid = (x_2d.shape[0],)
            w_ptr = weight if weight is not None else x_2d
            b_ptr = bias if bias is not None else x_2d
            _layer_norm_fwd_kernel[grid](
                x_2d,
                y_2d,
                w_ptr,
                b_ptr,
                x_2d.stride(0),
                y_2d.stride(0),
                n_cols,
                float(eps),
                HAS_WEIGHT=weight is not None,
                HAS_BIAS=bias is not None,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return y_2d.reshape_as(x)
        except Exception:
            return F.layer_norm(x, (n_cols,), weight, bias, eps)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight_saved, bias_saved = ctx.saved_tensors
        weight = weight_saved if ctx.has_weight else None
        bias = bias_saved if ctx.has_bias else None

        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1] and weight is not None
        need_b = ctx.needs_input_grad[2] and bias is not None

        dx = dw = db = None

        with torch.enable_grad():
            x_req = x.detach().requires_grad_(need_x)
            w_req = weight.detach().requires_grad_(need_w) if weight is not None else None
            b_req = bias.detach().requires_grad_(need_b) if bias is not None else None
            y = F.layer_norm(x_req, ctx.normalized_shape, w_req, b_req, ctx.eps)

        grad_inputs = []
        grad_targets = []
        if need_x:
            grad_targets.append(x_req)
            grad_inputs.append("x")
        if need_w:
            grad_targets.append(w_req)
            grad_inputs.append("w")
        if need_b:
            grad_targets.append(b_req)
            grad_inputs.append("b")

        if grad_targets:
            grads = torch.autograd.grad(
                y,
                grad_targets,
                grad_out,
                retain_graph=False,
                create_graph=torch.is_grad_enabled(),
                allow_unused=True,
            )
            idx = 0
            for name in grad_inputs:
                if name == "x":
                    dx = grads[idx]
                elif name == "w":
                    dw = grads[idx]
                else:
                    db = grads[idx]
                idx += 1

        return dx, dw, db, None


def layer_norm(
    x: torch.Tensor,
    normalized_shape,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
):
    normalized_shape = _as_tuple(normalized_shape)
    if _can_use_triton_layer_norm(x, normalized_shape, weight, bias):
        return _TritonLayerNormFn.apply(x, weight, bias, float(eps))
    return F.layer_norm(x, normalized_shape, weight, bias, eps)


def run(*inputs):
    x, normalized_shape, weight, bias, eps = inputs
    return layer_norm(x, normalized_shape, weight, bias, eps)


__all__ = ["run"]