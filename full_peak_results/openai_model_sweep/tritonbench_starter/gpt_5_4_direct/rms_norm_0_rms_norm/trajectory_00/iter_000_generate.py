import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_xm,
    stride_xh,
    stride_ym,
    stride_yh,
    H,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H

    x_row_ptr = x_ptr + pid * stride_xm + offs * stride_xh
    y_row_ptr = y_ptr + pid * stride_ym + offs * stride_yh

    x = tl.load(x_row_ptr, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    var = tl.sum(x * x, axis=0) / H
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w

    tl.store(y_row_ptr, y, mask=mask)


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def run(*inputs):
    if len(inputs) != 3:
        raise ValueError(f"Expected 3 inputs (H, input, weight), got {len(inputs)}")

    H, x, weight = inputs
    eps = 1e-6

    if not isinstance(H, int):
        H = int(H)

    if x.ndim != 2:
        raise ValueError(f"Expected input to be 2D, got shape {tuple(x.shape)}")
    if weight.ndim != 1:
        raise ValueError(f"Expected weight to be 1D, got shape {tuple(weight.shape)}")
    if x.shape[1] != H or weight.shape[0] != H:
        raise ValueError(
            f"Shape mismatch: input shape={tuple(x.shape)}, weight shape={tuple(weight.shape)}, H={H}"
        )

    if not x.is_cuda or not weight.is_cuda:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        y = x_fp32 * torch.rsqrt(var + eps)
        return weight * y.to(input_dtype)

    M = x.shape[0]
    y = torch.empty_like(x)

    block_size = min(max(128, _next_power_of_2(H)), 65536)

    _rms_norm_kernel[(M,)](
        x,
        weight,
        y,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        H,
        eps,
        BLOCK_SIZE=block_size,
    )
    return y