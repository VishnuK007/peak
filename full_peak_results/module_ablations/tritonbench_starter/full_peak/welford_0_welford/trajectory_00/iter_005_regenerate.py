import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _layer_norm_welford_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    stride_x_row,
    stride_out_row,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)

    x_row_ptr = x_ptr + row * stride_x_row
    out_row_ptr = out_ptr + row * stride_out_row

    mean = 0.0
    m2 = 0.0
    count = 0.0

    for start in tl.range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        n = tl.sum(tl.where(mask, 1.0, 0.0), axis=0)
        block_mean = tl.sum(x, axis=0) / n
        diff = tl.where(mask, x - block_mean, 0.0)
        block_m2 = tl.sum(diff * diff, axis=0)

        delta = block_mean - mean
        total = count + n
        mean = mean + delta * n / total
        m2 = m2 + block_m2 + delta * delta * count * n / total
        count = total

    var = m2 / count
    rstd = tl.rsqrt(var + eps)

    for start in tl.range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        y = (x - mean) * rstd
        y = y * w + b

        tl.store(out_row_ptr + cols, y, mask=mask)


def _select_config(n_cols: int):
    if n_cols <= 1536:
        return 256, 4, 2
    if n_cols <= 4096:
        return 512, 4, 2
    return 512, 8, 2


def _can_use_triton(weight: torch.Tensor, bias: torch.Tensor, x: torch.Tensor) -> bool:
    if weight is None or bias is None:
        return False
    if not (x.is_cuda and weight.is_cuda and bias.is_cuda):
        return False
    if x.device != weight.device or x.device != bias.device:
        return False
    if x.numel() == 0:
        return False
    if x.shape[-1] != weight.numel() or x.shape[-1] != bias.numel():
        return False
    if x.stride(-1) != 1 or weight.stride(-1) != 1 or bias.stride(-1) != 1:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if bias.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    return True


def run(weight: torch.Tensor, bias: torch.Tensor, x: torch.Tensor):
    eps = 1e-5

    if not _can_use_triton(weight, bias, x):
        return F.layer_norm(x, normalized_shape=(x.shape[-1],), weight=weight, bias=bias, eps=eps)

    n_cols = x.shape[-1]
    x_2d = x.reshape(-1, n_cols)
    rows = x_2d.shape[0]

    out = torch.empty_like(x)
    out_2d = out.reshape(rows, n_cols)

    block_size, num_warps, num_stages = _select_config(n_cols)

    _layer_norm_welford_kernel[(rows,)](
        x_2d,
        weight,
        bias,
        out_2d,
        x_2d.stride(0),
        out_2d.stride(0),
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out