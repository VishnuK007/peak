import torch
import triton
import triton.language as tl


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
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def _can_use_triton(x: torch.Tensor, y: torch.Tensor) -> bool:
    if not torch.cuda.is_available():
        return False
    if x.device.type != "cuda" or y.device.type != "cuda":
        return False
    if x.device != y.device:
        return False
    if x.shape != y.shape:
        return False
    if x.dtype != y.dtype:
        return False
    if x.layout != torch.strided or y.layout != torch.strided:
        return False
    if x.requires_grad or y.requires_grad:
        return False
    if not x.is_contiguous() or not y.is_contiguous():
        return False
    return True


def run(*inputs):
    if len(inputs) != 2:
        raise ValueError(f"vector_add expects 2 inputs, got {len(inputs)}")

    x, y = inputs

    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        return x + y

    if not _can_use_triton(x, y):
        return x + y

    out = torch.empty_like(x)
    n_elements = out.numel()
    if n_elements == 0:
        return out

    if n_elements < 4096:
        block_size = 256
        num_warps = 4
    elif n_elements < 1 << 20:
        block_size = 1024
        num_warps = 4
    else:
        block_size = 2048
        num_warps = 8

    grid = (triton.cdiv(n_elements, block_size),)
    _vector_add_kernel[grid](
        x,
        y,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=2,
    )
    return out