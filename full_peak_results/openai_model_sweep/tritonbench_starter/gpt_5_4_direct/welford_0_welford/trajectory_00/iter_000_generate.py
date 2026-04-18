import torch
import triton
import triton.language as tl


EPS = 1e-5


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8),
    ],
    key=["N"],
)
@triton.jit
def _layer_norm_welford_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_ym,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return

    x_row_ptr = x_ptr + row * stride_xm
    y_row_ptr = y_ptr + row * stride_ym

    mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    m2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    count = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    x = tl.load(x_row_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    one = tl.where(mask, 1.0, 0.0)
    delta = x - mean
    count = count + one
    mean = tl.where(mask, mean + delta / count, mean)
    delta2 = x - mean
    m2 = tl.where(mask, m2 + delta * delta2, m2)

    mean_scalar = tl.sum(mean, axis=0)
    m2_scalar = tl.sum(m2, axis=0)
    var = m2_scalar / N
    rstd = tl.rsqrt(var + eps)

    y = (x - mean_scalar) * rstd

    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    if HAS_BIAS:
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = y + b

    tl.store(y_row_ptr + offs, y, mask=mask)


def _flatten_input(x: torch.Tensor):
    n = x.shape[-1]
    m = x.numel() // n
    return x.reshape(m, n), m, n


def run(*inputs):
    if len(inputs) != 3:
        raise ValueError(f"Expected 3 inputs (weight, bias, input), got {len(inputs)}")

    weight, bias, x = inputs

    if not x.is_cuda:
        return torch.nn.functional.layer_norm(
            x, normalized_shape=(x.shape[-1],), weight=weight, bias=bias, eps=EPS
        )

    x2d, m, n = _flatten_input(x)
    y2d = torch.empty_like(x2d)

    has_weight = weight is not None
    has_bias = bias is not None

    if has_weight:
        if weight.device != x.device:
            weight = weight.to(device=x.device)
        if weight.dtype != x.dtype:
            weight = weight.to(dtype=x.dtype)
    if has_bias:
        if bias.device != x.device:
            bias = bias.to(device=x.device)
        if bias.dtype != x.dtype:
            bias = bias.to(dtype=x.dtype)

    grid = (m,)
    _layer_norm_welford_kernel[grid](
        x2d,
        weight if has_weight else x2d,
        bias if has_bias else x2d,
        y2d,
        m,
        n,
        x2d.stride(0),
        y2d.stride(0),
        EPS,
        HAS_WEIGHT=has_weight,
        HAS_BIAS=has_bias,
    )

    return y2d.reshape_as(x)