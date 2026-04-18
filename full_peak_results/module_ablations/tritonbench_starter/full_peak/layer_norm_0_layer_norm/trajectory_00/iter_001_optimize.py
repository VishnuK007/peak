import functools

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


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


def _choose_rows_per_program(block_size: int) -> int:
    if block_size <= 32:
        return 8
    if block_size <= 128:
        return 4
    if block_size <= 256:
        return 2
    return 1


def _choose_num_warps(block_size: int, rows_per_program: int) -> int:
    if block_size >= 4096:
        return 8
    if block_size >= 1024:
        return 4
    if block_size >= 256:
        return 4 if rows_per_program == 1 else 2
    if block_size >= 64:
        return 2
    return 1


def _choose_num_stages(block_size: int, rows_per_program: int) -> int:
    if block_size >= 4096:
        return 1
    if block_size >= 1024:
        return 2
    return 2 if rows_per_program > 1 else 3


@functools.lru_cache(maxsize=None)
def _get_launch_config(n_cols: int):
    block_size = triton.next_power_of_2(n_cols)
    rows_per_program = _choose_rows_per_program(block_size)
    num_warps = _choose_num_warps(block_size, rows_per_program)
    num_stages = _choose_num_stages(block_size, rows_per_program)
    full_block = block_size == n_cols
    return block_size, rows_per_program, num_warps, num_stages, full_block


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
    n_rows,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    FULL_BLOCK: tl.constexpr,
    SAVE_STATS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    cols = tl.arange(0, BLOCK_SIZE)

    row_mask = rows < n_rows
    if FULL_BLOCK:
        mask = row_mask[:, None]
    else:
        col_mask = cols < n_cols
        mask = row_mask[:, None] & col_mask[None, :]

    x_ptrs = x_ptr + rows[:, None] * stride_x_row + cols[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    inv_n = 1.0 / n_cols
    mean = tl.sum(x, axis=1) * inv_n
    x_centered = tl.where(mask, x - mean[:, None], 0.0)
    var = tl.sum(x_centered * x_centered, axis=1) * inv_n
    rstd = tl.rsqrt(var + eps)

    if FULL_BLOCK:
        w = tl.load(w_ptr + cols).to(tl.float32)
        b = tl.load(b_ptr + cols).to(tl.float32)
    else:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

    y = x_centered * rstd[:, None] * w[None, :] + b[None, :]
    y_ptrs = y_ptr + rows[:, None] * stride_y_row + cols[None, :]
    tl.store(y_ptrs, y, mask=mask)

    if SAVE_STATS:
        tl.store(mean_ptr + rows, mean, mask=row_mask)
        tl.store(rstd_ptr + rows, rstd, mask=row_mask)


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
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    FULL_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    cols = tl.arange(0, BLOCK_SIZE)

    row_mask = rows < n_rows
    if FULL_BLOCK:
        mask = row_mask[:, None]
    else:
        col_mask = cols < n_cols
        mask = row_mask[:, None] & col_mask[None, :]

    x_ptrs = x_ptr + rows[:, None] * stride_x_row + cols[None, :]
    dy_ptrs = dy_ptr + rows[:, None] * stride_dy_row + cols[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptrs, mask=mask, other=0.0).to(tl.float32)

    if FULL_BLOCK:
        w = tl.load(w_ptr + cols).to(tl.float32)
    else:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)

    mean = tl.load(mean_ptr + rows, mask=row_mask, other=0.0)
    rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0)

    xhat = tl.where(mask, (x - mean[:, None]) * rstd[:, None], 0.0)
    wdy = tl.where(mask, dy * w[None, :], 0.0)

    inv_n = 1.0 / n_cols
    c1 = tl.sum(xhat * wdy, axis=1) * inv_n
    c2 = tl.sum(wdy, axis=1) * inv_n
    dx = rstd[:, None] * (wdy - (xhat * c1[:, None] + c2[:, None]))

    dx_ptrs = dx_ptr + rows[:, None] * stride_dx_row + cols[None, :]
    tl.store(dx_ptrs, dx, mask=mask)


def _prepare_inputs(x, weight, bias):
    x_work = x if (x.is_contiguous() and x.stride(-1) == 1) else x.contiguous()
    w_work = weight if weight.is_contiguous() else weight.contiguous()
    b_work = bias if bias.is_contiguous() else bias.contiguous()
    return x_work, w_work, b_work


def _layer_norm_forward_impl(x, weight, bias, eps, save_stats: bool):
    orig_shape = x.shape
    n_cols = orig_shape[-1]

    x_work, w_work, b_work = _prepare_inputs(x, weight, bias)
    x_2d = x_work.view(-1, n_cols)
    m_rows = x_2d.shape[0]

    y_2d = torch.empty_like(x_2d)
    mean = None
    rstd = None

    if save_stats:
        mean = torch.empty((m_rows,), device=x.device, dtype=torch.float32)
        rstd = torch.empty((m_rows,), device=x.device, dtype=torch.float32)
        mean_ptr = mean
        rstd_ptr = rstd
    else:
        mean_ptr = y_2d
        rstd_ptr = y_2d

    block_size, rows_per_program, num_warps, num_stages, full_block = _get_launch_config(n_cols)
    grid = (triton.cdiv(m_rows, rows_per_program),)

    _layer_norm_fwd_kernel[grid](
        x_2d,
        y_2d,
        w_work,
        b_work,
        mean_ptr,
        rstd_ptr,
        x_2d.stride(0),
        y_2d.stride(0),
        m_rows,
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        ROWS_PER_PROGRAM=rows_per_program,
        FULL_BLOCK=full_block,
        SAVE_STATS=save_stats,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    return y_2d.view(orig_shape), x_work, w_work, mean, rstd


def _layer_norm_backward_dx_impl(dy, x_work, w_work, mean, rstd, orig_shape, n_cols):
    dy_work = dy if (dy.is_contiguous() and dy.stride(-1) == 1) else dy.contiguous()
    x_2d = x_work.view(-1, n_cols)
    dy_2d = dy_work.view(-1, n_cols)
    m_rows = x_2d.shape[0]

    dx_2d = torch.empty_like(x_2d)

    block_size, rows_per_program, num_warps, num_stages, full_block = _get_launch_config(n_cols)
    grid = (triton.cdiv(m_rows, rows_per_program),)

    _layer_norm_bwd_dx_kernel[grid](
        dx_2d,
        dy_2d,
        x_2d,
        w_work,
        mean,
        rstd,
        dx_2d.stride(0),
        dy_2d.stride(0),
        x_2d.stride(0),
        m_rows,
        n_cols,
        BLOCK_SIZE=block_size,
        ROWS_PER_PROGRAM=rows_per_program,
        FULL_BLOCK=full_block,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return dx_2d.view(orig_shape), dy_2d, x_2d


class _TritonLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        need_dx, need_dw, need_db = ctx.needs_input_grad[:3]
        save_stats = need_dx or need_dw

        y, x_work, w_work, mean, rstd = _layer_norm_forward_impl(
            x, weight, bias, eps, save_stats=save_stats
        )

        ctx.orig_shape = x.shape
        ctx.n_cols = x.shape[-1]
        ctx.need_dx = need_dx
        ctx.need_dw = need_dw
        ctx.need_db = need_db
        ctx.param_dtype = x.dtype

        saved = []
        ctx.has_x = save_stats
        ctx.has_w = need_dx
        ctx.has_stats = save_stats

        if ctx.has_x:
            saved.append(x_work)
        if ctx.has_w:
            saved.append(w_work)
        if ctx.has_stats:
            saved.extend([mean, rstd])

        ctx.save_for_backward(*saved)
        return y

    @staticmethod
    def backward(ctx, dy):
        saved = ctx.saved_tensors
        idx = 0

        x_work = None
        w_work = None
        mean = None
        rstd = None

        if ctx.has_x:
            x_work = saved[idx]
            idx += 1
        if ctx.has_w:
            w_work = saved[idx]
            idx += 1
        if ctx.has_stats:
            mean = saved[idx]
            rstd = saved[idx + 1]

        dx = dw = db = None
        dy_work = dy if (dy.is_contiguous() and dy.stride(-1) == 1) else dy.contiguous()
        dy_2d = dy_work.view(-1, ctx.n_cols)

        if ctx.need_dx:
            dx, dy_2d, x_2d = _layer_norm_backward_dx_impl(
                dy_work, x_work, w_work, mean, rstd, ctx.orig_shape, ctx.n_cols
            )
        else:
            x_2d = x_work.view(-1, ctx.n_cols) if ctx.need_dw else None

        if ctx.need_dw or ctx.need_db:
            dy_fp32 = dy_2d.to(torch.float32)
            if ctx.need_dw:
                xhat = (x_2d.to(torch.float32) - mean[:, None]) * rstd[:, None]
                dw = (dy_fp32 * xhat).sum(dim=0).to(ctx.param_dtype)
            if ctx.need_db:
                db = dy_2d.sum(dim=0, dtype=torch.float32).to(ctx.param_dtype)

        return dx, dw, db, None


def run(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    if not _can_use_triton(x, normalized_shape, weight, bias):
        return F.layer_norm(x, normalized_shape, weight, bias, eps)

    needs_autograd = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, weight, bias)
    )
    if needs_autograd:
        return _TritonLayerNorm.apply(x, weight, bias, eps)

    y, _, _, _, _ = _layer_norm_forward_impl(x, weight, bias, eps, save_stats=False)
    return y