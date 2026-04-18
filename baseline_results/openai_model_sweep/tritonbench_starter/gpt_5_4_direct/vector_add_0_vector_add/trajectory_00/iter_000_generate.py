import torch
import triton
import triton.language as tl

__all__ = ["run"]


@triton.jit
def _vector_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


_TRITON_SUPPORTED_DTYPES = {
    torch.float16,
    torch.float32,
    torch.bfloat16,
    torch.int32,
    torch.int64,
}


def _can_use_triton(x: torch.Tensor, y: torch.Tensor) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and isinstance(y, torch.Tensor)
        and x.is_cuda
        and y.is_cuda
        and x.device == y.device
        and x.dtype == y.dtype
        and x.dtype in _TRITON_SUPPORTED_DTYPES
        and x.shape == y.shape
        and x.is_contiguous()
        and y.is_contiguous()
        and not x.requires_grad
        and not y.requires_grad
    )


def _triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)
    n_elements = output.numel()
    if n_elements == 0:
        return output
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _vector_add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output


def run(*inputs):
    if len(inputs) == 1 and isinstance(inputs[0], (tuple, list)):
        x, y = inputs[0]
    else:
        x, y = inputs

    if _can_use_triton(x, y):
        return _triton_add(x, y)
    return torch.add(x, y)