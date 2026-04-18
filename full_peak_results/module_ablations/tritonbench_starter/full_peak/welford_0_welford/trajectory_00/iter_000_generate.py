import torch
import triton
import triton.language as tl

EPS = 1e-5


@triton.jit
def _layer_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    stride_xm,
    stride_ym,
    N,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    x_row_ptr = x_ptr + row * stride_xm
    y_row_ptr = y_ptr + row * stride_ym

    sum_acc = tl.zeros((), dtype=tl.float32)
    sq_acc = tl.zeros((), dtype=tl.float32)

    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        sum_acc += tl.sum(x, axis=0)
        sq_acc += tl.sum(x * x, axis=0)

    mean = sum_acc / N
    var = sq_acc / N - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + eps)

    for start in range(0, N, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + b
        tl.store(y_row_ptr + cols, y, mask=mask)


def _fallback_layer_norm(weight, bias, x):
    return torch.nn.functional.layer_norm(
        x,
        normalized_shape=(x.shape[-1],),
        weight=weight,
        bias=bias,
        eps=EPS,
    )


def _select_config(n_cols: int):
    if n_cols <= 1024:
        return 128, 4, 2
    if n_cols <= 4096:
        return 256, 4, 2
    return 512, 8, 2


def run(*inputs):
    weight, bias, x = inputs

    if not isinstance(x, torch.Tensor):
        raise TypeError("expected tensor inputs")
    if x.numel() == 0 or x.shape[-1] == 0:
        return _fallback_layer_norm(weight, bias, x)
    if not x.is_cuda:
        return _fallback_layer_norm(weight, bias, x)

    if weight is not None and (not weight.is_cuda or weight.shape[-1] != x.shape[-1]):
        return _fallback_layer_norm(weight, bias, x)
    if bias is not None and (not bias.is_cuda or bias.shape[-1] != x.shape[-1]):
        return _fallback_layer_norm(weight, bias, x)

    orig_shape = x.shape
    n_cols = orig_shape[-1]

    if x.stride(-1) != 1:
        x = x.contiguous()
    x_2d = x.reshape(-1, n_cols)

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

    _layer_norm_fwd_kernel[grid](
        x_2d,
        w_ptr,
        b_ptr,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        n_cols,
        EPS,
        HAS_WEIGHT=has_weight,
        HAS_BIAS=has_bias,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return y_2d.reshape(orig_shape)