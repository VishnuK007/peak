import torch
import triton
import triton.language as tl


_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


@triton.jit
def _exp_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
    y = tl.exp(x)
    tl.store(out_ptr + offsets, y, mask=mask)


def _can_use_triton(x: torch.Tensor) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.dtype in _SUPPORTED_DTYPES
        and x.is_contiguous()
        and x.numel() > 0
    )


def _select_launch_config(n_elements: int):
    if n_elements < 4096:
        return 256, 4, 2
    if n_elements < 65536:
        return 512, 4, 3
    return 1024, 8, 4


def _triton_exp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elements = out.numel()
    block_size, num_warps, num_stages = _select_launch_config(n_elements)
    grid = (triton.cdiv(n_elements, block_size),)
    _exp_kernel[grid](
        x,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


class _TritonExpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        y = _triton_exp(x)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (y,) = ctx.saved_tensors
        return grad_output * y


def run(*inputs):
    if len(inputs) != 1:
        raise TypeError(f"run expected 1 input, got {len(inputs)}")
    x = inputs[0]
    if _can_use_triton(x):
        return _TritonExpFunction.apply(x)
    return torch.exp(x)