import torch
import triton
import triton.language as tl


def _floor_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x.bit_length() - 1)


def _softmax_heuristic(block_size: int, n_cols: int = 0):
    effective = n_cols if n_cols > 0 else block_size
    raw = max(1, min(effective // 256, 8))
    num_warps = _floor_pow2(raw)
    if block_size >= 4096:
        num_stages = 1
    elif block_size >= 1024:
        num_stages = 2
    else:
        num_stages = 4
    return num_warps, num_stages


def _multirow_heuristic(block_size: int, rows_per_program: int):
    raw = max(2, min((rows_per_program * block_size) // 256, 8))
    return _floor_pow2(raw)


@triton.jit
def _softmax_row_kernel(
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
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    input_ptrs = input_ptr + row_idx * input_row_stride + col_offsets * input_col_stride
    row = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)

    row = row - tl.max(row, axis=0)
    numerator = tl.exp(row)
    denominator = tl.sum(numerator, axis=0)
    out = numerator / denominator

    output_ptrs = output_ptr + row_idx * output_row_stride + col_offsets * output_col_stride
    tl.store(output_ptrs, out, mask=mask)


@triton.jit
def _softmax_multirow_kernel(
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
    row_offsets = pid * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    col_offsets = tl.arange(0, BLOCK_SIZE)

    input_ptrs = (
        input_ptr
        + row_offsets[:, None] * input_row_stride
        + col_offsets[None, :] * input_col_stride
    )
    mask = (row_offsets[:, None] < n_rows) & (col_offsets[None, :] < n_cols)

    data = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
    data = data - tl.max(data, axis=1)[:, None]
    numerator = tl.exp(data)
    denominator = tl.sum(numerator, axis=1)[:, None]
    out = numerator / denominator

    output_ptrs = (
        output_ptr
        + row_offsets[:, None] * output_row_stride
        + col_offsets[None, :] * output_col_stride
    )
    tl.store(output_ptrs, out, mask=mask)


@triton.jit
def _softmax_tiled_kernel(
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
    col_offsets = tl.arange(0, TILE_SIZE)

    max_val = tl.full([], -float("inf"), tl.float32)
    for start in tl.range(0, n_cols, TILE_SIZE):
        cols = start + col_offsets
        mask = cols < n_cols
        x = tl.load(base_in + cols * input_col_stride, mask=mask, other=-float("inf")).to(
            tl.float32
        )
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    sum_exp = tl.zeros([], dtype=tl.float32)
    for start in tl.range(0, n_cols, TILE_SIZE):
        cols = start + col_offsets
        mask = cols < n_cols
        x = tl.load(base_in + cols * input_col_stride, mask=mask, other=-float("inf")).to(
            tl.float32
        )
        sum_exp += tl.sum(tl.exp(x - max_val), axis=0)

    inv_sum = 1.0 / sum_exp
    for start in tl.range(0, n_cols, TILE_SIZE):
        cols = start + col_offsets
        mask = cols < n_cols
        x = tl.load(base_in + cols * input_col_stride, mask=mask, other=-float("inf")).to(
            tl.float32
        )
        out = tl.exp(x - max_val) * inv_sum
        tl.store(base_out + cols * output_col_stride, out, mask=mask)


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

    single_pass_max_cols = 8192
    if n_cols <= single_pass_max_cols:
        block_size = triton.next_power_of_2(n_cols)
        num_warps, num_stages = _softmax_heuristic(block_size, n_cols)

        if block_size <= 512 and n_rows >= 8192:
            rows_per_program = min(max(1, 4096 // block_size), 8)
            grid = (triton.cdiv(n_rows, rows_per_program),)
            multirow_warps = _multirow_heuristic(block_size, rows_per_program)
            _softmax_multirow_kernel[grid](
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
                num_stages=num_stages,
            )
        else:
            grid = (n_rows,)
            _softmax_row_kernel[grid](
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
        tile_size = 1024 if n_cols <= 16384 else 2048
        num_warps, num_stages = _softmax_heuristic(tile_size, tile_size)
        grid = (n_rows,)
        _softmax_tiled_kernel[grid](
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