import torch
import triton
import triton.language as tl


_SUPPORTED_DTYPES = {
    torch.float16,
    torch.float32,
    torch.float64,
    torch.bfloat16,
    torch.int32,
    torch.int64,
}


@triton.heuristics(
    {
        "EVEN_N": lambda args: (args["n_elements"] % args["BLOCK_SIZE"]) == 0,
    }
)
@triton.jit
def _vector_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    if EVEN_N:
        x = tl.load(x_ptr + offsets)
        y = tl.load(y_ptr + offsets)
        tl.store(out_ptr + offsets, x + y)
    else:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0)
        y = tl.load(y_ptr + offsets, mask=mask, other=0)
        tl.store(out_ptr + offsets, x + y, mask=mask)


def _can_use_triton(x: torch.Tensor, y: torch.Tensor) -> bool:
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        return False
    if not x.is_cuda or not y.is_cuda:
        return False
    if x.device != y.device:
        return False
    if x.layout != torch.strided or y.layout != torch.strided:
        return False
    if x.dtype != y.dtype:
        return False
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    if x.shape != y.shape:
        return False
    if not x.is_contiguous() or not y.is_contiguous():
        return False
    return True


def _pick_config(n_elements: int):
    if n_elements >= 1 << 20:
        return 1024, 8, 2
    if n_elements >= 1 << 15:
        return 512, 4, 2
    return 256, 4, 2


def run(*inputs):
    if len(inputs) != 2:
        raise TypeError(f"run expected 2 inputs, got {len(inputs)}")

    x, y = inputs

    if not _can_use_triton(x, y):
        return x + y

    n_elements = x.numel()
    if n_elements == 0:
        return torch.empty_like(x)

    # For very small vectors, dispatcher + launch overhead dominates.
    if n_elements < 2048:
        return x + y

    out = torch.empty_like(x)
    block_size, num_warps, num_stages = _pick_config(n_elements)
    grid = (triton.cdiv(n_elements, block_size),)

    _vector_add_kernel[grid](
        x,
        y,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out