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
    stride_x_row,
    stride_y_row,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)

    x_row_ptr = x_ptr + row * stride_x_row
    y_row_ptr = y_ptr + row * stride_y_row

    cols = tl.arange(0, BLOCK_SIZE)

    sum_acc = 0.0
    for off in tl.range(0, n_cols, BLOCK_SIZE):
        idx = off + cols
        mask = idx < n_cols
        x = tl.load(x_row_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        sum_acc += tl.sum(x, axis=0)

    mean = sum_acc / n_cols

    var_acc = 0.0
    for off in tl.range(0, n_cols, BLOCK_SIZE):
        idx = off + cols
        mask = idx < n_cols
        x = tl.load(x_row_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        diff = x - mean
        var_acc += tl.sum(diff * diff, axis=0)

    rstd = tl.rsqrt(var_acc / n_cols + eps)

    for off in tl.range(0, n_cols, BLOCK_SIZE):
        idx = off + cols
        mask = idx < n_cols
        x = tl.load(x_row_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + idx, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(b_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        y = y * w + b
        tl.store(y_row_ptr + idx, y, mask=mask)


def _pick_config(n_cols: int):
    if n_cols <= 256:
        return 256, 4, 2
    if n_cols <= 2048:
        return 256, 4, 2
    if n_cols <= 4096:
        return 256, 8, 2
    return 512, 8, 2


def fused_native_layer_norm(weight: torch.Tensor, bias: torch.Tensor, x: torch.Tensor, eps: float = EPS):
    if not x.is_cuda:
        return torch.nn.functional.layer_norm(
            x,
            normalized_shape=(x.shape[-1],),
            weight=weight,
            bias=bias,
            eps=eps,
        )

    if weight is None or bias is None:
        return torch.nn.functional.layer_norm(
            x,
            normalized_shape=(x.shape[-1],),
            weight=weight,
            bias=bias,
            eps=eps,
        )

    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return torch.nn.functional.layer_norm(
            x,
            normalized_shape=(x.shape[-1],),
            weight=weight,
            bias=bias,
            eps=eps,
        )

    if x.shape[-1] != weight.numel() or weight.shape != bias.shape:
        return torch.nn.functional.layer_norm(
            x,
            normalized_shape=(x.shape[-1],),
            weight=weight,
            bias=bias,
            eps=eps,
        )

    if x.stride(-1) != 1 or weight.stride(0) != 1 or bias.stride(0) != 1:
        return torch.nn.functional.layer_norm(
            x,
            normalized_shape=(x.shape[-1],),
            weight=weight,
            bias=bias,
            eps=eps,
        )

    n_cols = x.shape[-1]
    if n_cols == 0:
        return x.clone()

    x_2d = x.reshape(-1, n_cols)
    y_2d = torch.empty_like(x_2d)

    m_rows = x_2d.shape[0]
    block_size, num_warps, num_stages = _pick_config(n_cols)

    _layer_norm_fwd_kernel[(m_rows,)](
        x_2d,
        weight,
        bias,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y_2d.reshape_as(x)


def run(*inputs):
    weight, bias, x = inputs
    return fused_native_layer_norm(weight, bias, x, eps=EPS)