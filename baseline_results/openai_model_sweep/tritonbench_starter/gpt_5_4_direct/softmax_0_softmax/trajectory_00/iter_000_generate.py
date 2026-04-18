import torch
import triton
import triton.language as tl


__all__ = ["run"]


_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_SINGLE_PASS_MAX_COLS = 4096
_LARGE_TILE_SIZE = 1024


def _round_down_pow2(x: int) -> int:
    x = max(int(x), 1)
    return 1 << (x.bit_length() - 1)


def _softmax_heuristic(block_size: int, n_cols: int = 0):
    effective = n_cols if n_cols > 0 else block_size
    raw = effective // 256
    num_warps = _round_down_pow2(max(1, min(raw, 8)))
    if block_size >= 4096:
        num_stages = 1
    elif block_size >= 1024:
        num_stages = 2
    else:
        num_stages = 4
    return num_warps, num_stages


def _can_use_triton(x: torch.Tensor) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.dim() == 2
        and x.dtype in _SUPPORTED_DTYPES
        and x.stride(0) >= 0
        and x.stride(1) >= 0
    )


@triton.jit
def _softmax_fwd_kernel(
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

    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    output_ptrs = (
        output_ptr + row_idx * output_row_stride + col_offsets * output_col_stride
    )
    tl.store(output_ptrs, softmax_output, mask=mask)


@triton.jit
def _softmax_fwd_multirow_kernel(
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
    prog_idx = tl.program_id(0)
    row_offsets = prog_idx * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    col_offsets = tl.arange(0, BLOCK_SIZE)

    idx = (
        row_offsets[:, None] * input_row_stride
        + col_offsets[None, :] * input_col_stride
    )
    mask = (row_offsets[:, None] < n_rows) & (col_offsets[None, :] < n_cols)

    data = tl.load(input_ptr + idx, mask=mask, other=-float("inf")).to(tl.float32)
    row_max = tl.max(data, axis=1)[:, None]
    numerator = tl.exp(data - row_max)
    denominator = tl.sum(numerator, axis=1)[:, None]
    softmax_output = numerator / denominator

    out_idx = (
        row_offsets[:, None] * output_row_stride
        + col_offsets[None, :] * output_col_stride
    )
    tl.store(output_ptr + out_idx, softmax_output, mask=mask)


@triton.jit
def _softmax_fwd_rowmax_kernel(
    rowmax_ptr,
    input_ptr,
    input_row_stride,
    input_col_stride,
    n_cols,
    TILE_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, TILE_SIZE)
    row_base = input_ptr + row_idx * input_row_stride

    max_val = tl.zeros([], dtype=tl.float32) - float("inf")
    for col_start in tl.range(0, n_cols, TILE_SIZE):
        cols = col_start + col_offsets
        mask = cols < n_cols
        vals = tl.load(
            row_base + cols * input_col_stride, mask=mask, other=-float("inf")
        ).to(tl.float32)
        max_val = tl.maximum(max_val, tl.max(vals, axis=0))
    tl.store(rowmax_ptr + row_idx, max_val)


@triton.jit
def _softmax_fwd_rowsum_kernel(
    rowsum_ptr,
    rowmax_ptr,
    input_ptr,
    input_row_stride,
    input_col_stride,
    n_cols,
    TILE_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, TILE_SIZE)
    row_base = input_ptr + row_idx * input_row_stride
    row_max = tl.load(rowmax_ptr + row_idx)

    sum_val = tl.zeros([], dtype=tl.float32)
    for col_start in tl.range(0, n_cols, TILE_SIZE):
        cols = col_start + col_offsets
        mask = cols < n_cols
        vals = tl.load(
            row_base + cols * input_col_stride, mask=mask, other=-float("inf")
        ).to(tl.float32)
        sum_val += tl.sum(tl.exp(vals - row_max), axis=0)
    tl.store(rowsum_ptr + row_idx, sum_val)


@triton.jit
def _softmax_fwd_normalize_kernel(
    output_ptr,
    input_ptr,
    rowmax_ptr,
    rowsum_ptr,
    input_row_stride,
    input_col_stride,
    output_row_stride,
    output_col_stride,
    n_cols,
    TILE_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    tile_idx = tl.program_id(1)

    col_offsets = tile_idx * TILE_SIZE + tl.arange(0, TILE_SIZE)
    mask = col_offsets < n_cols

    row_max = tl.load(rowmax_ptr + row_idx)
    row_sum = tl.load(rowsum_ptr + row_idx)

    input_ptrs = (
        input_ptr + row_idx * input_row_stride + col_offsets * input_col_stride
    )
    vals = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
    out = tl.exp(vals - row_max) / row_sum

    output_ptrs = (
        output_ptr + row_idx * output_row_stride + col_offsets * output_col_stride
    )
    tl.store(output_ptrs, out, mask=mask)


@triton.jit
def _softmax_bwd_kernel(
    grad_input_ptr,
    grad_output_ptr,
    softmax_output_ptr,
    grad_input_row_stride,
    grad_input_col_stride,
    grad_output_row_stride,
    grad_output_col_stride,
    softmax_row_stride,
    softmax_col_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    grad_out_ptrs = (
        grad_output_ptr
        + row_idx * grad_output_row_stride
        + col_offsets * grad_output_col_stride
    )
    softmax_ptrs = (
        softmax_output_ptr + row_idx * softmax_row_stride + col_offsets * softmax_col_stride
    )

    grad_out = tl.load(grad_out_ptrs, mask=mask, other=0.0).to(tl.float32)
    soft_out = tl.load(softmax_ptrs, mask=mask, other=0.0).to(tl.float32)

    dot = tl.sum(soft_out * grad_out, axis=0)
    grad_in = soft_out * (grad_out - dot)

    grad_in_ptrs = (
        grad_input_ptr + row_idx * grad_input_row_stride + col_offsets * grad_input_col_stride
    )
    tl.store(grad_in_ptrs, grad_in, mask=mask)


@triton.jit
def _softmax_bwd_tiled_kernel(
    grad_input_ptr,
    grad_output_ptr,
    softmax_output_ptr,
    grad_input_row_stride,
    grad_input_col_stride,
    grad_output_row_stride,
    grad_output_col_stride,
    softmax_row_stride,
    softmax_col_stride,
    n_cols,
    TILE_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, TILE_SIZE)

    grad_out_row = grad_output_ptr + row_idx * grad_output_row_stride
    softmax_row = softmax_output_ptr + row_idx * softmax_row_stride
    grad_in_row = grad_input_ptr + row_idx * grad_input_row_stride

    dot = tl.zeros([], dtype=tl.float32)
    for col_start in tl.range(0, n_cols, TILE_SIZE):
        cols = col_start + col_offsets
        mask = cols < n_cols
        grad_out = tl.load(
            grad_out_row + cols * grad_output_col_stride, mask=mask, other=0.0
        ).to(tl.float32)
        soft_out = tl.load(
            softmax_row + cols * softmax_col_stride, mask=mask, other=0.0
        ).to(tl.float32)
        dot += tl.sum(soft_out * grad_out, axis=0)

    for col_start in tl.range(0, n_cols, TILE_SIZE):
        cols = col_start + col_offsets
        mask = cols < n_cols
        grad_out = tl.load(
            grad_out_row + cols * grad_output_col_stride, mask=mask, other=0.0
        ).to(tl.float32)
        soft_out = tl.load(
            softmax_row + cols * softmax_col_stride, mask=mask, other=0.0
        ).to(tl.float32)
        grad_in = soft_out * (grad_out - dot)
        tl.store(
            grad_in_row + cols * grad_input_col_stride,
            grad_in,
            mask=mask,
        )


def _softmax_forward_triton(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    if n_rows == 0 or n_cols == 0:
        return torch.nn.functional.softmax(x, dim=1)

    y = torch.empty_like(x)

    if n_cols <= _SINGLE_PASS_MAX_COLS:
        block_size = triton.next_power_of_2(n_cols)
        num_warps, num_stages = _softmax_heuristic(block_size, n_cols)

        if block_size <= 512 and n_rows >= 8192:
            rows_per_program = min(max(1, 4096 // block_size), 8)
            grid = (triton.cdiv(n_rows, rows_per_program),)
            multirow_warps = _round_down_pow2(
                max(2, min((rows_per_program * block_size) // 256, 8))
            )
            _softmax_fwd_multirow_kernel[grid](
                y,
                x,
                x.stride(0),
                x.stride(1),
                y.stride(0),
                y.stride(1),
                n_cols,
                n_rows,
                BLOCK_SIZE=block_size,
                ROWS_PER_PROGRAM=rows_per_program,
                num_warps=multirow_warps,
                num_stages=num_stages,
            )
        else:
            _softmax_fwd_kernel[(n_rows,)](
                y,
                x,
                x.stride(0),
                x.stride(1),
                y.stride(0),
                y.stride(1),
                n_cols,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return y

    tile_size = _LARGE_TILE_SIZE
    num_warps, num_stages = _softmax_heuristic(tile_size, tile_size)
    rowmax = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    rowsum = torch.empty((n_rows,), device=x.device, dtype=torch.float32)

    _softmax_fwd_rowmax_kernel[(n_rows,)](
        rowmax,
        x,
        x.stride(0),
        x.stride(1),
        n_cols,
        TILE_SIZE=tile_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _softmax_fwd_rowsum_kernel[(n_rows,)](
        rowsum,
        rowmax,
        x,
        x.stride(0),
        x.stride(1),
        n_cols,
        TILE_SIZE=tile_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _softmax_fwd_normalize_kernel[(n_rows, triton.cdiv(n_cols, tile_size))](
        y,
        x,
        rowmax,
        rowsum,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        n_cols,
        TILE_SIZE=tile_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y


def _softmax_backward_triton(
    grad_output: torch.Tensor, softmax_output: torch.Tensor
) -> torch.Tensor:
    m, n = grad_output.shape
    grad_input = torch.empty_like(grad_output)
    if m == 0 or n == 0:
        return grad_input

    if n <= _SINGLE_PASS_MAX_COLS:
        block_size = triton.next_power_of_2(n)
        num_warps, num_stages = _softmax_heuristic(block_size, n)
        _softmax_bwd_kernel[(m,)](
            grad_input,
            grad_output,
            softmax_output,
            grad_input.stride(0),
            grad_input.stride(1),
            grad_output.stride(0),
            grad_output.stride(1),
            softmax_output.stride(0),
            softmax_output.stride(1),
            n,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return grad_input

    tile_size = _LARGE_TILE_SIZE
    num_warps, num_stages = _softmax_heuristic(tile_size, tile_size)
    _softmax_bwd_tiled_kernel[(m,)](
        grad_input,
        grad_output,
        softmax_output,
        grad_input.stride(0),
        grad_input.stride(1),
        grad_output.stride(0),
        grad_output.stride(1),
        softmax_output.stride(0),
        softmax_output.stride(1),
        n,
        TILE_SIZE=tile_size,
        num_warps=num_warps,
        num_stages=num_stages,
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
        if _can_use_triton(grad_output) and _can_use_triton(y):
            return _softmax_backward_triton(grad_output, y)
        dot = (grad_output * y).sum(dim=1, keepdim=True)
        return y * (grad_output - dot)


def _softmax(x: torch.Tensor) -> torch.Tensor:
    if not _can_use_triton(x):
        return torch.nn.functional.softmax(x, dim=1)
    if x.shape[0] == 0 or x.shape[1] == 0:
        return torch.nn.functional.softmax(x, dim=1)
    return _TritonSoftmax.apply(x)


def run(*inputs):
    x = inputs[0]
    return _softmax(x)