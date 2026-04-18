import torch
import torch.nn.functional as F
import triton
import triton.language as tl


_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


@triton.jit
def _layer_norm_fwd_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    b_ptr,
    M,
    N,
    stride_xm,
    stride_ym,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return

    x_row = x_ptr + row * stride_xm
    y_row = y_ptr + row * stride_ym
    offs = tl.arange(0, BLOCK_N)

    sum_val = tl.zeros((), dtype=tl.float32)
    sq_sum_val = tl.zeros((), dtype=tl.float32)

    for start in tl.range(0, N, BLOCK_N):
        cols = start + offs
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        sum_val += tl.sum(x, axis=0)
        sq_sum_val += tl.sum(x * x, axis=0)

    n_f = tl.cast(N, tl.float32)
    mean = sum_val / n_f
    var = sq_sum_val / n_f - mean * mean
    rstd = tl.rsqrt(var + eps)

    for start in tl.range(0, N, BLOCK_N):
        cols = start + offs
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd

        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + b

        tl.store(y_row + cols, y, mask=mask)


def _normalize_shape_ok(x, normalized_shape):
    if isinstance(normalized_shape, int):
        return normalized_shape == x.shape[-1]
    if isinstance(normalized_shape, torch.Size):
        normalized_shape = tuple(normalized_shape)
    if isinstance(normalized_shape, (tuple, list)):
        return len(normalized_shape) == 1 and normalized_shape[0] == x.shape[-1]
    return False


def _can_use_triton(x, normalized_shape, weight, bias):
    if not isinstance(x, torch.Tensor):
        return False
    if not x.is_cuda:
        return False
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    if x.numel() == 0 or x.shape[-1] == 0:
        return False
    if not _normalize_shape_ok(x, normalized_shape):
        return False
    if x.stride(-1) != 1:
        return False
    if weight is not None:
        if not isinstance(weight, torch.Tensor):
            return False
        if weight.device != x.device or weight.dtype != x.dtype:
            return False
        if weight.ndim != 1 or weight.numel() != x.shape[-1]:
            return False
        if not weight.is_contiguous():
            return False
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            return False
        if bias.device != x.device or bias.dtype != x.dtype:
            return False
        if bias.ndim != 1 or bias.numel() != x.shape[-1]:
            return False
        if not bias.is_contiguous():
            return False
    return True


def _choose_config(N, dtype):
    if N <= 128:
        return 128, 2, 2
    if N <= 256:
        return 256, 4, 2
    if N <= 1024:
        return (512 if dtype != torch.float32 else 256), 4, 2
    if N <= 4096:
        return 512, 8, 2
    return 512, 8, 1


def _layer_norm_forward_triton(x, weight, bias, eps):
    orig_shape = x.shape
    N = orig_shape[-1]
    M = x.numel() // N

    x2d = x.reshape(M, N)
    y2d = torch.empty_like(x2d)

    if weight is None:
        weight = torch.empty(1, device=x.device, dtype=x.dtype)
    if bias is None:
        bias = torch.empty(1, device=x.device, dtype=x.dtype)

    block_n, num_warps, num_stages = _choose_config(N, x.dtype)
    grid = (M,)

    _layer_norm_fwd_kernel[grid](
        x2d,
        y2d,
        weight,
        bias,
        M,
        N,
        x2d.stride(0),
        y2d.stride(0),
        float(eps),
        HAS_WEIGHT=weight.numel() == N,
        HAS_BIAS=bias.numel() == N,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y2d.reshape(orig_shape)


class _LayerNormAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = float(eps)
        ctx.has_weight = weight is not None
        ctx.has_bias = bias is not None

        save_w = weight if weight is not None else x.new_empty(0)
        save_b = bias if bias is not None else x.new_empty(0)
        ctx.save_for_backward(x, save_w, save_b)

        return _layer_norm_forward_triton(x, weight, bias, ctx.eps)

    @staticmethod
    def backward(ctx, grad_out):
        x, save_w, save_b = ctx.saved_tensors
        weight = save_w if ctx.has_weight else None
        bias = save_b if ctx.has_bias else None

        with torch.enable_grad():
            x_ = x.detach().requires_grad_(ctx.needs_input_grad[0])

            inputs = [x_]
            grad_targets = [x_]

            w_ = None
            b_ = None

            if ctx.has_weight:
                w_ = weight.detach().requires_grad_(ctx.needs_input_grad[1])
                inputs.append(w_)
                grad_targets.append(w_)
            if ctx.has_bias:
                b_ = bias.detach().requires_grad_(ctx.needs_input_grad[2])
                inputs.append(b_)
                grad_targets.append(b_)

            y = F.layer_norm(x_, (x.shape[-1],), w_, b_, ctx.eps)
            grads = torch.autograd.grad(
                y,
                grad_targets,
                grad_out,
                allow_unused=True,
                retain_graph=False,
            )

        gx = grads[0]
        idx = 1
        gw = None
        gb = None
        if ctx.has_weight:
            gw = grads[idx]
            idx += 1
        if ctx.has_bias:
            gb = grads[idx]

        return gx, gw, gb, None


def run(*inputs):
    if len(inputs) != 5:
        return F.layer_norm(*inputs)

    x, normalized_shape, weight, bias, eps = inputs

    if not _can_use_triton(x, normalized_shape, weight, bias):
        return F.layer_norm(x, normalized_shape, weight, bias, eps)

    return _LayerNormAutograd.apply(x, weight, bias, eps)