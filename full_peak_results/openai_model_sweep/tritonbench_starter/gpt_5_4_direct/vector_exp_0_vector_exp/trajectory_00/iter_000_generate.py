import torch
import triton
import triton.language as tl


@triton.jit
def _vector_exp_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.exp(x)
    tl.store(y_ptr + offsets, y, mask=mask)


def _triton_exp(x: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    if x.numel() == 0:
        return torch.empty_like(x)
    y = torch.empty_like(x)
    n_elements = x.numel()
    grid = (triton.cdiv(n_elements, block_size),)
    _vector_exp_kernel[grid](x, y, n_elements, BLOCK_SIZE=block_size)
    return y


def run(*inputs):
    x = inputs[0]
    return {"output": _triton_exp(x)}