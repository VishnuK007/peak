import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


MAX_FUSED_COLS = 8192
LARGE_TILE = 1024


def _round_down_pow2(x: int) -> int:
    x = max(int(x), 1)
    return 1 << (x.bit_length() - 1)


def _softmax_heuristic(block_size: int, n_cols: int = 0):
    effective = n_cols if n_cols > 0 else block_size
    raw = max(1, min(effective // 256, 8))
    num_warps = _round_down_pow2(raw)
    if block_size >= 4096:
        num_stages = 1
    elif block_size >= 1024:
        num_stages = 2
    else:
        num_stages = 4
    return num_warps, num_stages


if _HAS_TRITON:

    @triton.jit
    def _softmax_fwd_kernel(
        output_ptr,
        input_ptr,
        input_row_stride,
        output_row_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        row_ptr = input_ptr + row_idx * input_row_stride + col_offsets
        row = tl.load(row_ptr, mask=mask, other=-float("inf")).to(tl.float32)

        row_max = tl.max(row, axis=0)
        num = tl.exp(row - row_max)
        den = tl.sum(num, axis=0)
        out = num / den

        out_ptr = output_ptr + row_idx * output_row_stride + col_offsets
        tl.store(out_ptr, out, mask=mask)

    @triton.jit
    def _softmax_fwd_multirow_kernel(
        output_ptr,
        input_ptr,
        input_row_stride,
        output_row_stride,
        n_cols,
        n_rows,
        BLOCK_SIZE: tl.constexpr,
        ROWS_PER_PROGRAM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        row_offsets = pid * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
        col_offsets = tl.arange(0, BLOCK_SIZE)

        idx = row_offsets[:, None] * input_row_stride + col_offsets[None, :]
        mask = (row_offsets[:, None] < n_rows) & (col_offsets[None, :] < n_cols)

        x = tl.load(input_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
        row_max = tl.max(x, axis=1)[:, None]
        num = tl.exp(x - row_max)
        den = tl.sum(num, axis=1)[:, None]
        out = num / den

        out_idx = row_offsets[:, None] * output_row_stride + col_offsets[None, :]
        tl.store(output_ptr + out_idx, out, mask=mask)

    @triton.jit
    def _softmax_online_stats_kernel(
        row_max_ptr,
        row_sum_ptr,
        input_ptr,
        input_row_stride,
        n_cols,
        TILE_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, TILE_SIZE)
        base_ptr = input_ptr + row_idx * input_row_stride

        mask0 = col_offsets < n_cols
        x0 = tl.load(base_ptr + col_offsets, mask=mask0, other=-float("inf")).to(
            tl.float32
        )
        m = tl.max(x0, axis=0)
        l = tl.sum(tl.exp(x0 - m), axis=0)

        for start in tl.range(TILE_SIZE, n_cols, TILE_SIZE):
            idx = start + col_offsets
            mask = idx < n_cols
            x = tl.load(base_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
            tile_m = tl.max(x, axis=0)
            new_m = tl.maximum(m, tile_m)
            l = l * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m), axis=0)
            m = new_m

        tl.store(row_max_ptr + row_idx, m)
        tl.store(row_sum_ptr + row_idx, l)

    @triton.jit
    def _softmax_apply_kernel(
        output_ptr,
        input_ptr,
        row_max_ptr,
        row_sum_ptr,
        input_row_stride,
        output_row_stride,
        n_cols,
        TILE_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        tile_idx = tl.program_id(1)

        col_offsets = tile_idx * TILE_SIZE + tl.arange(0, TILE_SIZE)
        mask = col_offsets < n_cols

        x_ptr = input_ptr + row_idx * input_row_stride + col_offsets
        x = tl.load(x_ptr, mask=mask, other=-float("inf")).to(tl.float32)

        m = tl.load(row_max_ptr + row_idx)
        l = tl.load(row_sum_ptr + row_idx)
        out = tl.exp(x - m) / l

        out_ptr = output_ptr + row_idx * output_row_stride + col_offsets
        tl.store(out_ptr, out, mask=mask)

    @triton.jit
    def _softmax_bwd_kernel(
        grad_input_ptr,
        grad_output_ptr,
        softmax_output_ptr,
        row_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols
        base = row_idx * row_stride

        dy = tl.load(grad_output_ptr + base + col_offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        y = tl.load(softmax_output_ptr + base + col_offsets, mask=mask, other=0.0).to(
            tl.float32
        )

        dot = tl.sum(dy * y, axis=0)
        dx = y * (dy - dot)

        tl.store(grad_input_ptr + base + col_offsets, dx, mask=mask)

    @triton.jit
    def _softmax_bwd_tiled_kernel(
        grad_input_ptr,
        grad_output_ptr,
        softmax_output_ptr,
        row_stride,
        n_cols,
        TILE_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        base = row_idx * row_stride
        col_offsets = tl.arange(0, TILE_SIZE)

        mask0 = col_offsets < n_cols
        dy0 = tl.load(grad_output_ptr + base + col_offsets, mask=mask0, other=0.0).to(
            tl.float32
        )
        y0 = tl.load(softmax_output_ptr + base + col_offsets, mask=mask0, other=0.0).to(
            tl.float32
        )
        dot = tl.sum(dy0 * y0, axis=0)

        for start in tl.range(TILE_SIZE, n_cols, TILE_SIZE):
            idx = start + col_offsets
            mask = idx < n_cols
            dy = tl.load(grad_output_ptr + base + idx, mask=mask, other=0.0).to(
                tl.float32
            )
            y = tl.load(softmax_output_ptr + base + idx, mask=mask, other=0.0).to(
                tl.float32
            )
            dot += tl.sum(dy * y, axis=0)

        dx0 = y0 * (dy0 - dot)
        tl.store(grad_input_ptr + base + col_offsets, dx0, mask=mask0)

        for start in tl.range(TILE_SIZE, n_cols, TILE_SIZE):
            idx = start + col_offsets
            mask = idx < n_cols
            dy = tl.load(grad_output_ptr + base + idx, mask=mask, other=0.0).to(
                tl.float32
            )
            y = tl.load(softmax_output_ptr + base + idx, mask=mask, other=0.0).to(
                tl.float32
            )
            dx = y * (dy - dot)
            tl.store(grad_input_ptr + base + idx, dx, mask=mask)


def _torch_softmax_fallback(x: torch.Tensor) -> torch.Tensor:
    dim = 1 if x.dim() > 1 else 0
    return torch.nn.functional.softmax(x, dim=dim)


def _can_use_triton(x: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.dim() == 2
        and x.numel() > 0
        and x.shape[1] > 0
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def _softmax_forward_triton(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)

    if n_cols <= MAX_FUSED_COLS:
        block_size = triton.next_power_of_2(n_cols)
        num_warps, num_stages = _softmax_heuristic(block_size, n_cols)

        if block_size <= 512 and n_rows >= 8192:
            rows_per_program = min(max(1, 4096 // block_size), 8)
            raw_warps = max(2, min((rows_per_program * block_size) // 256, 8))
            multirow_warps = _round_down_pow2(raw_warps)
            grid = (triton.cdiv(n_rows, rows_per_program),)
            _softmax_fwd_multirow_kernel[grid](
                y,
                x,
                x.stride(0),
                y.stride(0),
                n_cols,
                n_rows,
                BLOCK_SIZE=block_size,
                ROWS_PER_PROGRAM=rows_per_program,
                num_warps=multirow_warps,
                num_stages=num_stages,
            )
        else:
            grid = (n_rows,)
            _softmax_fwd_kernel[grid](
                y,
                x,
                x.stride(0),
                y.stride(0),
                n_cols,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return y

    tile_size = LARGE_TILE
    stats_warps, stats_stages = _softmax_heuristic(tile_size, tile_size)
    row_max = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    row_sum = torch.empty((n_rows,), device=x.device, dtype=torch.float32)

    _softmax_online_stats_kernel[(n_rows,)](
        row_max,
        row_sum,
        x,
        x.stride(0),
        n_cols,
        TILE_SIZE=tile_size,
        num_warps=stats_warps,
        num_stages=max(1, min(stats_stages, 2)),
    )

    grid = (n_rows, triton.cdiv(n_cols, tile_size))
    _softmax_apply_kernel[grid](
        y,
        x,
        row_max,
        row_sum,
        x.stride(0),
        y.stride(0),
        n_cols,
        TILE_SIZE=tile_size,
        num_warps=stats_warps,
        num_stages=1,
    )
    return y


def _softmax_backward_triton(grad_output: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = grad_output.shape
    grad_input = torch.empty_like(grad_output)

    if n <= MAX_FUSED_COLS:
        block_size = triton.next_power_of_2(n)
        num_warps, num_stages = _softmax_heuristic(block_size, n)
        _softmax_bwd_kernel[(m,)](
            grad_input,
            grad_output,
            y,
            grad_output.stride(0),
            n,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return grad_input

    tile_size = LARGE_TILE
    num_warps, num_stages = _softmax_heuristic(tile_size, tile_size)
    _softmax_bwd_tiled_kernel[(m,)](
        grad_input,
        grad_output,
        y,
        grad_output.stride(0),
        n,
        TILE_SIZE=tile_size,
        num_warps=num_warps,
        num_stages=max(1, min(num_stages, 2)),
    )
    return grad_input


class _TritonSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = _softmax_forward_triton(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (y,) = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        return _softmax_backward_triton(grad_output, y)


def _softmax(x: torch.Tensor) -> torch.Tensor:
    if not _can_use_triton(x):
        return _torch_softmax_fallback(x)

    x_in = x.contiguous() if x.stride(1) != 1 else x
    if torch.is_grad_enabled() and x_in.requires_grad:
        return _TritonSoftmax.apply(x_in)
    return _softmax_forward_triton(x_in)


def run(*inputs):
    x = inputs[0]
    return _softmax(x)