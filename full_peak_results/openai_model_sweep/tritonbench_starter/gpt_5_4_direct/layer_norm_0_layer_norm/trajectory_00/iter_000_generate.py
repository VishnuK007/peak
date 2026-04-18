import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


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
def _layer_norm_fwd_kernel(
    X,
    Y,
    W,
    B,
    Mean,
    Rstd,
    stride_xm,
    stride_ym,
    N,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    x_ptr = X + row * stride_xm
    y_ptr = Y + row * stride_ym

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / N
    rstd = tl.rsqrt(var + eps)

    if HAS_WEIGHT:
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
    else:
        w = 1.0
    if HAS_BIAS:
        b = tl.load(B + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        b = 0.0

    y = (x - mean) * rstd
    y = y * w + b
    tl.store(y_ptr + cols, y, mask=mask)

    if Mean is not None:
        tl.store(Mean + row, mean)
    if Rstd is not None:
        tl.store(Rstd + row, rstd)


def _next_power_of_2(x: int) -> int:
    return 1 if x <= 1 else 1 << (x - 1).bit_length()


def _can_use_triton(x: torch.Tensor) -> bool:
    if not x.is_cuda:
        return False
    if x.ndim < 1:
        return False
    if x.stride(-1) != 1:
        return False
    n = x.shape[-1]
    max_fused = 65536 // x.element_size()
    return n <= max_fused


def _triton_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    if isinstance(normalized_shape, torch.Size):
        normalized_shape = tuple(normalized_shape)
    elif isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
    else:
        normalized_shape = tuple(normalized_shape)

    if len(normalized_shape) != 1:
        return F.layer_norm(x, normalized_shape, weight, bias, eps)

    if normalized_shape[0] != x.shape[-1]:
        return F.layer_norm(x, normalized_shape, weight, bias, eps)

    if not _can_use_triton(x):
        return F.layer_norm(x, normalized_shape, weight, bias, eps)

    x_2d = x.reshape(-1, x.shape[-1])
    M, N = x_2d.shape
    y = torch.empty_like(x_2d)

    mean = None
    rstd = None

    block_size = min(_next_power_of_2(N), 8192)
    has_weight = weight is not None
    has_bias = bias is not None

    _layer_norm_fwd_kernel[(M,)](
        x_2d,
        y,
        weight,
        bias,
        mean,
        rstd,
        x_2d.stride(0),
        y.stride(0),
        N,
        eps,
        HAS_WEIGHT=has_weight,
        HAS_BIAS=has_bias,
        BLOCK_SIZE=block_size,
    )
    return y.reshape_as(x)


def run(*inputs):
    return _triton_layer_norm(*inputs)