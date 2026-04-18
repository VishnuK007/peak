import torch
import triton
import triton.language as tl

_EPS = 1e-6
_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


def _torch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    x_norm = x_fp32 * torch.rsqrt(variance + eps)
    return weight * x_norm.to(x.dtype)


def _can_use_triton(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and weight.is_cuda
        and x.dtype == weight.dtype
        and x.dtype in _SUPPORTED_DTYPES
        and x.numel() > 0
        and weight.ndim == 1
        and x.shape[-1] == weight.numel()
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.reshape(-1, x.shape[-1]).stride(-1) == 1
        and x.shape[-1] <= 65536
    )


def _select_config(n_cols: int, dtype: torch.dtype):
    if dtype == torch.float32:
        if n_cols <= 1024:
            return 256, 4, 3
        if n_cols <= 4096:
            return 512, 4, 3
        if n_cols <= 8192:
            return 512, 8, 2
        return 1024, 8, 2
    else:
        if n_cols <= 1024:
            return 256, 4, 4
        if n_cols <= 4096:
            return 512, 4, 4
        if n_cols <= 8192:
            return 512, 8, 3
        return 1024, 8, 3


@triton.jit
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_cols,
    stride_x_row,
    stride_y_row,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    x_row_ptr = x_ptr + row * stride_x_row
    y_row_ptr = y_ptr + row * stride_y_row

    cols = tl.arange(0, BLOCK_SIZE)
    sumsq = tl.zeros((), dtype=tl.float32)

    off = 0
    while off < n_cols:
        idx = off + cols
        mask = idx < n_cols
        x = tl.load(x_row_ptr + idx, mask=mask, other=0).to(tl.float32)
        sumsq += tl.sum(x * x, axis=0)
        off += BLOCK_SIZE

    rstd = tl.math.rsqrt(sumsq / n_cols + eps)
    tl.store(rstd_ptr + row, rstd)

    off = 0
    while off < n_cols:
        idx = off + cols
        mask = idx < n_cols
        x = tl.load(x_row_ptr + idx, mask=mask, other=0).to(tl.float32)
        w = tl.load(w_ptr + idx, mask=mask, other=0)
        xhat = (x * rstd).to(w.dtype)
        y = xhat * w
        tl.store(y_row_ptr + idx, y, mask=mask)
        off += BLOCK_SIZE


@triton.jit
def _rms_norm_bwd_dx_kernel(
    x_ptr,
    dy_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    n_cols,
    stride_x_row,
    stride_dy_row,
    stride_dx_row,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0)
    x_row_ptr = x_ptr + row * stride_x_row
    dy_row_ptr = dy_ptr + row * stride_dy_row
    dx_row_ptr = dx_ptr + row * stride_dx_row

    cols = tl.arange(0, BLOCK_SIZE)
    rstd = tl.load(rstd_ptr + row)
    proj = tl.zeros((), dtype=tl.float32)

    off = 0
    while off < n_cols:
        idx = off + cols
        mask = idx < n_cols
        x = tl.load(x_row_ptr + idx, mask=mask, other=0).to(tl.float32)
        dy = tl.load(dy_row_ptr + idx, mask=mask, other=0)
        w = tl.load(w_ptr + idx, mask=mask, other=0)
        g = (dy * w).to(tl.float32)
        xhat = x * rstd
        proj += tl.sum(g * xhat, axis=0)
        off += BLOCK_SIZE

    proj = proj / n_cols

    off = 0
    while off < n_cols:
        idx = off + cols
        mask = idx < n_cols
        x = tl.load(x_row_ptr + idx, mask=mask, other=0).to(tl.float32)
        dy = tl.load(dy_row_ptr + idx, mask=mask, other=0)
        w = tl.load(w_ptr + idx, mask=mask, other=0)
        g = (dy * w).to(tl.float32)
        xhat = x * rstd
        dx = (rstd * (g - xhat * proj)).to(dy.dtype)
        tl.store(dx_row_ptr + idx, dx, mask=mask)
        off += BLOCK_SIZE


def _triton_rms_norm_forward(x: torch.Tensor, weight: torch.Tensor, eps: float):
    x2d = x.reshape(-1, x.shape[-1])
    y2d = torch.empty_like(x2d)
    rstd = torch.empty((x2d.shape[0],), device=x.device, dtype=torch.float32)

    block_size, num_warps, num_stages = _select_config(x2d.shape[1], x.dtype)
    _rms_norm_fwd_kernel[(x2d.shape[0],)](
        x2d,
        weight,
        y2d,
        rstd,
        x2d.shape[1],
        x2d.stride(0),
        y2d.stride(0),
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y2d.view_as(x), rstd


def _triton_rms_norm_backward_dx(
    x: torch.Tensor, grad_out: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor
) -> torch.Tensor:
    x2d = x.reshape(-1, x.shape[-1])
    dy2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
    dx2d = torch.empty_like(x2d)

    block_size, num_warps, num_stages = _select_config(x2d.shape[1], x.dtype)
    _rms_norm_bwd_dx_kernel[(x2d.shape[0],)](
        x2d,
        dy2d,
        weight,
        rstd,
        dx2d,
        x2d.shape[1],
        x2d.stride(0),
        dy2d.stride(0),
        dx2d.stride(0),
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return dx2d.view_as(x)


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        y, rstd = _triton_rms_norm_forward(x, weight, eps)
        ctx.eps = eps
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        dx = None
        dw = None

        if ctx.needs_input_grad[0]:
            if _can_use_triton(x, weight) and grad_out.is_cuda and grad_out.dtype == x.dtype:
                dx = _triton_rms_norm_backward_dx(x, grad_out, weight, rstd)
            else:
                x2d = x.reshape(-1, x.shape[-1])
                go2d = grad_out.reshape(-1, grad_out.shape[-1])
                rstd_2d = rstd[:, None]
                x_fp32 = x2d.to(torch.float32)
                xhat_fp32 = x_fp32 * rstd_2d
                g = (go2d * weight).to(torch.float32)
                proj = (g * xhat_fp32).mean(dim=1, keepdim=True)
                dx = (rstd_2d * (g - xhat_fp32 * proj)).to(x.dtype).view_as(x)

        if ctx.needs_input_grad[1]:
            x2d = x.reshape(-1, x.shape[-1])
            go2d = grad_out.reshape(-1, grad_out.shape[-1])
            xhat_cast = (x2d.to(torch.float32) * rstd[:, None]).to(x.dtype)
            dw = (go2d * xhat_cast).sum(dim=0)

        return dx, dw, None


def run(*inputs):
    if len(inputs) != 3:
        raise TypeError(f"expected 3 inputs (H, input, weight), got {len(inputs)}")
    _, x, weight = inputs

    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("run expects inputs of the form (H, input_tensor, weight_tensor)")

    if not _can_use_triton(x, weight):
        return _torch_rms_norm(x, weight, _EPS)

    return _RMSNormFn.apply(x, weight, _EPS)