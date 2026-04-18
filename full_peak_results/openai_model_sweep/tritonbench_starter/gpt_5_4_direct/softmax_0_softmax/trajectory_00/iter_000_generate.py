import torch
import triton
import triton.language as tl


def _softmax_heuristic(BLOCK_SIZE: int, n_cols: int = 0):
    effective_size = n_cols if n_cols > 0 else BLOCK_SIZE

    def _round_down_pow2(x: int) -> int:
        x = max(x, 1)
        while x & (x - 1):
            x &= x - 1
        return x

    if torch.version.hip is not None:
        raw = effective_size // 512
        if BLOCK_SIZE >= 4096:
            num_warps = _round_down_pow2(max(4, min(raw, 16)))
        else:
            num_warps = _round_down_pow2(max(1, min(raw, 4)))
        num_stages = 1
    else:
        raw = effective_size // 256
        num_warps = _round_down_pow2(max(1, min(raw, 16)))
        if BLOCK_SIZE >= 4096:
            num_stages = 1
        elif BLOCK_SIZE >= 1024:
            num_stages = 2
        else:
            num_stages = 4
    return num_warps, num_stages


@triton.jit
def _softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    row = tl.load(input_ptrs, mask=col_offsets < n_cols, other=-float("inf"))
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=col_offsets < n_cols)


@triton.jit
def _softmax_kernel_multirow(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    n_rows,
    BLOCK_SIZE: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    prog_idx = tl.program_id(0)
    row_offsets = prog_idx * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    col_offsets = tl.arange(0, BLOCK_SIZE)

    indices = row_offsets[:, None] * input_row_stride + col_offsets[None, :]
    mask = (row_offsets[:, None] < n_rows) & (col_offsets[None, :] < n_cols)

    data = tl.load(input_ptr + indices, mask=mask, other=-float("inf"))
    row_max = tl.max(data, axis=1)[:, None]
    numerator = tl.exp(data - row_max)
    denominator = tl.sum(numerator, axis=1)[:, None]
    softmax_output = numerator / denominator

    out_indices = row_offsets[:, None] * output_row_stride + col_offsets[None, :]
    tl.store(output_ptr + out_indices, softmax_output, mask=mask)


class _TritonSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if x.ndim != 2:
            return torch.nn.functional.softmax(x, dim=-1)

        n_rows, n_cols = x.shape
        if n_cols <= 0:
            return torch.nn.functional.softmax(x, dim=1)

        if n_cols > 65536:
            return torch.nn.functional.softmax(x, dim=1)

        y = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        num_warps, num_stages = _softmax_heuristic(BLOCK_SIZE, n_cols)

        if BLOCK_SIZE <= 512 and n_rows >= 8192:
            ROWS_PER_PROGRAM = min(4096 // BLOCK_SIZE, 8)
            grid = ((n_rows + ROWS_PER_PROGRAM - 1) // ROWS_PER_PROGRAM,)
            multirow_warps = max(2, min(ROWS_PER_PROGRAM * BLOCK_SIZE // 256, 8))
            _softmax_kernel_multirow[grid](
                y,
                x,
                x.stride(0),
                y.stride(0),
                n_cols,
                n_rows,
                num_warps=multirow_warps,
                num_stages=num_stages,
                BLOCK_SIZE=BLOCK_SIZE,
                ROWS_PER_PROGRAM=ROWS_PER_PROGRAM,
            )
        else:
            _softmax_kernel[(n_rows,)](
                y,
                x,
                x.stride(0),
                y.stride(0),
                n_cols,
                num_warps=num_warps,
                num_stages=num_stages,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return y

    @staticmethod
    def backward(ctx, grad_output):
        raise RuntimeError("Backward is not implemented for this benchmark module.")


def run(*inputs):
    x = inputs[0]
    return _TritonSoftmax.apply(x)