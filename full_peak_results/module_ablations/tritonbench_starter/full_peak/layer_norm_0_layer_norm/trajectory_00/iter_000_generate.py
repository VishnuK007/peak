import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def _choose_num_warps(block_size: int) -> int:
    if block_size >= 8192:
        return 8
    if block_size >= 2048:
        return 8
    if block_size >= 512:
        return 4
    return 2


def _choose_num_stages(block_size: int) -> int:
    if block_size >= 8192:
        return 1
    if block_size >= 2048:
        return 2
    return 3


def _normalize_shape_tuple(normalized_shape):
    if isinstance(normalized_shape, int):
        return (normalized_shape,)
    if isinstance(normalized_shape, torch.Size):
        return tuple(normalized_shape)
    if isinstance(normalized_shape, (tuple, list)):
        return tuple(normalized_shape)
    return None


def _can_use_triton(x, normalized_shape, weight, bias):
    ns = _normalize_shape_tuple(normalized_shape)
    if ns is None or len(ns) != 1:
        return False
    if not torch.is_tensor(x) or not x.is_cuda:
        return False
    if x.ndim < 1 or x.shape[-1] != ns[0]:
        return False
    if weight is None or bias is None:
        return False
    if weight.ndim != 1 or bias.ndim != 1:
        return False
    if weight.numel() != ns[0] or bias.numel() != ns[0]:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if weight.dtype != x.dtype or bias.dtype != x.dtype:
        return False
    block_size = triton.next_power_of_2(ns[0])
    max_fused = 65536 // x.element_size()
    return block_size <= max_fused


@triton.jit
def _layer_norm_fwd_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    b_ptr,
    mean_ptr,
    rstd_ptr,
    stride_x_row,
    stride_y_row,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n_cols
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / n_cols
    rstd = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x_centered * rstd * w + b

    tl.store(y_ptr + row * stride_y_row + cols, y, mask=mask)
    tl.store(mean_ptr + row, mean)
    tl.store(rstd_ptr + row, rstd)


@triton.jit
def _layer_norm_bwd_dx_kernel(
    dx_ptr,
    dy_ptr,
    x_ptr,
    w_ptr,
    mean_ptr,
    rstd_ptr,
    stride_dx_row,
    stride_dy_row,
    stride_x_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + row)
    rstd = tl.load(rstd_ptr + row)

    xhat = tl.where(mask, (x - mean) * rstd, 0.0)
    wdy = tl.where(mask, dy * w, 0.0)

    c1 = tl.sum(xhat * wdy, axis=0) / n_cols
    c2 = tl.sum(wdy, axis=0) / n_cols
    dx = rstd * (wdy - (xhat * c1 + c2))

    tl.store(dx_ptr + row * stride_dx_row + cols, dx, mask=mask)


class _TritonLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        orig_shape = x.shape
        n_cols = orig_shape[-1]

        x_work = x.contiguous() if (x.stride(-1) != 1 or not x.is_contiguous()) else x
        w_work = weight.contiguous() if not weight.is_contiguous() else weight
        b_work = bias.contiguous() if not bias.is_contiguous() else bias

        x_2d = x_work.view(-1, n_cols)
        m_rows = x_2d.shape[0]

        y_2d = torch.empty_like(x_2d)
        mean = torch.empty((m_rows,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((m_rows,), device=x.device, dtype=torch.float32)

        block_size = triton.next_power_of_2(n_cols)
        num_warps = _choose_num_warps(block_size)
        num_stages = _choose_num_stages(block_size)

        _layer_norm_fwd_kernel[(m_rows,)](
            x_2d,
            y_2d,
            w_work,
            b_work,
            mean,
            rstd,
            x_2d.stride(0),
            y_2d.stride(0),
            n_cols,
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        ctx.save_for_backward(x_work, w_work, b_work, mean, rstd)
        ctx.orig_shape = orig_shape
        ctx.n_cols = n_cols
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dy):
        x_work, w_work, b_work, mean, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        n_cols = ctx.n_cols

        dy_work = dy.contiguous() if (dy.stride(-1) != 1 or not dy.is_contiguous()) else dy
        x_2d = x_work.view(-1, n_cols)
        dy_2d = dy_work.view(-1, n_cols)
        m_rows = x_2d.shape[0]

        dx = dw = db = None

        need_dx, need_dw, need_db = ctx.needs_input_grad[:3]

        if need_dx:
            dx_2d = torch.empty_like(x_2d)
            block_size = triton.next_power_of_2(n_cols)
            num_warps = _choose_num_warps(block_size)
            num_stages = _choose_num_stages(block_size)

            _layer_norm_bwd_dx_kernel[(m_rows,)](
                dx_2d,
                dy_2d,
                x_2d,
                w_work,
                mean,
                rstd,
                dx_2d.stride(0),
                dy_2d.stride(0),
                x_2d.stride(0),
                n_cols,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            dx = dx_2d.view(orig_shape)

        if need_dw or need_db:
            dy_fp32 = dy_2d.to(torch.float32)
            if need_dw:
                xhat = (x_2d.to(torch.float32) - mean[:, None]) * rstd[:, None]
                dw = (dy_fp32 * xhat).sum(dim=0).to(w_work.dtype)
            if need_db:
                db = dy_2d.sum(dim=0, dtype=torch.float32).to(b_work.dtype)

        return dx, dw, db, None


def run(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    if _can_use_triton(x, normalized_shape, weight, bias):
        return _TritonLayerNorm.apply(x, weight, bias, eps)
    return F.layer_norm(x, normalized_shape, weight, bias, eps)