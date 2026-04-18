import torch
import triton
import triton.language as tl


def _singlepass_heuristic(block_size: int, n_rows: int):
    if block_size <= 128:
        return 1, 4
    if block_size <= 256:
        return 2, 4
    if block_size <= 512:
        return (2 if n_rows >= 64 else 4), 3
    if block_size <= 1024:
        return 4, 2
    if block_size <= 2048:
        return 4, 1
    return 8, 1


def _rows_per_program(block_size: int, n_rows: int):
    if block_size > 512 or n_rows < 64:
        return 1
    if block_size <= 32:
        rows = 32
    elif block_size <= 64:
        rows = 16
    elif block_size <= 128:
        rows = 8
    elif block_size <= 256:
        rows = 4
    else:
        rows = 2
    while rows > 1 and n_rows < rows * 4:
        rows //= 2
    return rows


def _multirow_launch(block_size: int, rows_per_program: int):
    total = block_size * rows_per_program
    if total <= 512:
        num_warps = 1 if block_size <= 128 else 2
    elif total <= 1024:
        num_warps = 2
    elif total <= 2048:
        num_warps = 4
    else:
        num_warps = 8

    if block_size <= 128:
        num_stages = 3
    elif block_size <= 256:
        num_stages = 2
    else:
        num_stages = 1
    return num_warps, num_stages


def _online_launch(tile_size: int):
    if tile_size <= 256:
        return 2, 2
    if tile_size <= 512:
        return 4, 2
    return 4, 1


@triton.jit
def _softmax_row_kernel_u1(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    row = tl.load(input_ptr + row_idx * input_row_stride + cols, mask=mask, other=-float("inf"))
    row = row.to(tl.float32)
    row = row - tl.max(row, axis=0)
    num = tl.exp(row)
    den = tl.sum(num, axis=0)
    out = num / den

    tl.store(output_ptr + row_idx * output_row_stride + cols, out, mask=mask)


@triton.jit
def _softmax_row_kernel_generic(
    output_ptr,
    input_ptr,
    input_row_stride,
    input_col_stride,
    output_row_stride,
    output_col_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols

    in_ptrs = input_ptr + row_idx * input_row_stride + cols * input_col_stride
    row = tl.load(in_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
    row = row - tl.max(row, axis=0)
    num = tl.exp(row)
    den = tl.sum(num, axis=0)
    out = num / den

    out_ptrs = output_ptr + row_idx * output_row_stride + cols * output_col_stride
    tl.store(out_ptrs, out, mask=mask)


@triton.jit
def _softmax_multirow_kernel_u1(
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
    rows = pid * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    cols = tl.arange(0, BLOCK_SIZE)

    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    in_ptrs = input_ptr + rows[:, None] * input_row_stride + cols[None, :]
    data = tl.load(in_ptrs, mask=mask, other=-float("inf")).to(tl.float32)

    data = data - tl.max(data, axis=1)[:, None]
    num = tl.exp(data)
    den = tl.sum(num, axis=1)[:, None]
    out = num / den

    out_ptrs = output_ptr + rows[:, None] * output_row_stride + cols[None, :]
    tl.store(out_ptrs, out, mask=mask)


@triton.jit
def _softmax_multirow_kernel_generic(
    output_ptr,
    input_ptr,
    input_row_stride,
    input_col_stride,
    output_row_stride,
    output_col_stride,
    n_cols,
    n_rows,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    cols = tl.arange(0, BLOCK_SIZE)

    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    in_ptrs = input_ptr + rows[:, None] * input_row_stride + cols[None, :] * input_col_stride
    data = tl.load(in_ptrs, mask=mask, other=-float("inf")).to(tl.float32)

    data = data - tl.max(data, axis=1)[:, None]
    num = tl.exp(data)
    den = tl.sum(num, axis=1)[:, None]
    out = num / den

    out_ptrs = output_ptr + rows[:, None] * output_row_stride + cols[None, :] * output_col_stride
    tl.store(out_ptrs, out, mask=mask)


@triton.jit
def _softmax_online_tiled_kernel_u1(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    TILE_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    base_in = input_ptr + row_idx * input_row_stride
    base_out = output_ptr + row_idx * output_row_stride
    offs = tl.arange(0, TILE_SIZE)

    m = tl.full([], -float("inf"), tl.float32)
    l = tl.zeros([], dtype=tl.float32)

    for start in tl.range(0, n_cols, TILE_SIZE):
        cols = start + offs
        mask = cols < n_cols
        x = tl.load(
            base_in + cols,
            mask=mask,
            other=-float("inf"),
            cache_modifier=".cg",
            eviction_policy="evict_first",
        ).to(tl.float32)

        tile_max = tl.max(x, axis=0)
        new_m = tl.maximum(m, tile_max)
        alpha = tl.exp(m - new_m)
        l = l * alpha + tl.sum(tl.exp(x - new_m), axis=0)
        m = new_m

    inv_l = 1.0 / l

    for start in tl.range(0, n_cols, TILE_SIZE):
        cols = start + offs
        mask = cols < n_cols
        x = tl.load(
            base_in + cols,
            mask=mask,
            other=-float("inf"),
            cache_modifier=".cg",
            eviction_policy="evict_first",
        ).to(tl.float32)
        y = tl.exp(x - m) * inv_l
        tl.store(base_out + cols, y, mask=mask)


@triton.jit
def _softmax_online_tiled_kernel_generic(
    output_ptr,
    input_ptr,
    input_row_stride,
    input_col_stride,
    output_row_stride,
    output_col_stride,
    n_cols,
    TILE_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    base_in = input_ptr + row_idx * input_row_stride
    base_out = output_ptr + row_idx * output_row_stride
    offs = tl.arange(0, TILE_SIZE)

    m = tl.full([], -float("inf"), tl.float32)
    l = tl.zeros([], dtype=tl.float32)

    for start in tl.range(0, n_cols, TILE_SIZE):
        cols = start + offs
        mask = cols < n_cols
        x = tl.load(
            base_in + cols * input_col_stride,
            mask=mask,
            other=-float("inf"),
            cache_modifier=".cg",
            eviction_policy="evict_first",
        ).to(tl.float32)

        tile_max = tl.max(x, axis=0)
        new_m = tl.maximum(m, tile_max)
        alpha = tl.exp(m - new_m)
        l = l * alpha + tl.sum(tl.exp(x - new_m), axis=0)
        m = new_m

    inv_l = 1.0 / l

    for start in tl.range(0, n_cols, TILE_SIZE):
        cols = start + offs
        mask = cols < n_cols
        x = tl.load(
            base_in + cols * input_col_stride,
            mask=mask,
            other=-float("inf"),
            cache_modifier=".cg",
            eviction_policy="evict_first",
        ).to(tl.float32)
        y = tl.exp(x - m) * inv_l
        tl.store(base_out + cols * output_col_stride, y, mask=mask)


def _run_triton_softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    if n_rows == 0:
        return torch.empty_like(x)
    if n_cols == 0:
        return torch.nn.functional.softmax(x, dim=1)

    out = torch.empty_like(x)

    in_row_stride = x.stride(0)
    in_col_stride = x.stride(1)
    out_row_stride = out.stride(0)
    out_col_stride = out.stride(1)

    unit_stride_cols = in_col_stride == 1 and out_col_stride == 1

    if unit_stride_cols:
        if x.dtype == torch.float32:
            single_pass_max_cols = 4096 if n_rows <= 128 else 2048
        else:
            single_pass_max_cols = 4096
    else:
        single_pass_max_cols = 2048

    if n_cols <= single_pass_max_cols:
        block_size = triton.next_power_of_2(n_cols)
        num_warps, num_stages = _singlepass_heuristic(block_size, n_rows)

        rows_per_program = _rows_per_program(block_size, n_rows)
        if rows_per_program > 1:
            grid = (triton.cdiv(n_rows, rows_per_program),)
            multirow_warps, multirow_stages = _multirow_launch(block_size, rows_per_program)

            if unit_stride_cols:
                _softmax_multirow_kernel_u1[grid](
                    out,
                    x,
                    in_row_stride,
                    out_row_stride,
                    n_cols,
                    n_rows,
                    BLOCK_SIZE=block_size,
                    ROWS_PER_PROGRAM=rows_per_program,
                    num_warps=multirow_warps,
                    num_stages=multirow_stages,
                )
            else:
                _softmax_multirow_kernel_generic[grid](
                    out,
                    x,
                    in_row_stride,
                    in_col_stride,
                    out_row_stride,
                    out_col_stride,
                    n_cols,
                    n_rows,
                    BLOCK_SIZE=block_size,
                    ROWS_PER_PROGRAM=rows_per_program,
                    num_warps=multirow_warps,
                    num_stages=multirow_stages,
                )
        else:
            grid = (n_rows,)
            if unit_stride_cols:
                _softmax_row_kernel_u1[grid](
                    out,
                    x,
                    in_row_stride,
                    out_row_stride,
                    n_cols,
                    BLOCK_SIZE=block_size,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            else:
                _softmax_row_kernel_generic[grid](
                    out,
                    x,
                    in_row_stride,
                    in_col_stride,
                    out_row_stride,
                    out_col_stride,
                    n_cols,
                    BLOCK_SIZE=block_size,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
    else:
        if unit_stride_cols:
            if x.dtype == torch.float32:
                tile_size = 256 if n_cols <= 4096 else 512 if n_cols <= 16384 else 1024
            else:
                tile_size = 512 if n_cols <= 8192 else 1024
        else:
            tile_size = 256 if n_cols <= 4096 else 512 if n_cols <= 16384 else 1024

        num_warps, num_stages = _online_launch(tile_size)
        grid = (n_rows,)

        if unit_stride_cols:
            _softmax_online_tiled_kernel_u1[grid](
                out,
                x,
                in_row_stride,
                out_row_stride,
                n_cols,
                TILE_SIZE=tile_size,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            _softmax_online_tiled_kernel_generic[grid](
                out,
                x,
                in_row_stride,
                in_col_stride,
                out_row_stride,
                out_col_stride,
                n_cols,
                TILE_SIZE=tile_size,
                num_warps=num_warps,
                num_stages=num_stages,
            )

    return out


def run(*inputs):
    x = inputs[0]
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 2
        or not x.is_cuda
        or x.device.type != "cuda"
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return torch.nn.functional.softmax(x, dim=1)
    return _run_triton_softmax(x)