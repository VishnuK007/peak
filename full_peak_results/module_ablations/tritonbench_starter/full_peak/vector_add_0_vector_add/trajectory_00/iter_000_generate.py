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
    if x.shape != y.shape:
        return False
    if not x.is_contiguous() or not y.is_contiguous():
        return False
    return True


def _launch_config(n_elements: int):
    if n_elements >= 1 << 20:
        return 4096, 8, 2
    if n_elements >= 1 << 16:
        return 2048, 8, 2
    if n_elements >= 1 << 14:
        return 2048, 4, 2
    return 1024, 4, 2


def run(*inputs):
    if len(inputs) != 2:
        raise TypeError(f"run expected 2 inputs, got {len(inputs)}")

    x, y = inputs

    if not _can_use_triton(x, y):
        return x + y

    out = torch.empty_like(x)
    n_elements = out.numel()
    if n_elements == 0:
        return out

    x_flat = x.reshape(-1)
    y_flat = y.reshape(-1)
    out_flat = out.reshape(-1)

    block_size, num_warps, num_stages = _launch_config(n_elements)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    _vector_add_kernel[grid](
        x_flat,
        y_flat,
        out_flat,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out