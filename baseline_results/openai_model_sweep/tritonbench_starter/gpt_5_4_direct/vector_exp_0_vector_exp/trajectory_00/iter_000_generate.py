import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


_SUPPORTED_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
}


if _HAS_TRITON:
    @triton.jit
    def _exp_fwd_kernel(
        x_ptr,
        y_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
        y = tl.exp(x)
        tl.store(y_ptr + offsets, y, mask=mask)

    @triton.jit
    def _exp_bwd_kernel(
        dy_ptr,
        y_ptr,
        dx_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        dy = tl.load(dy_ptr + offsets, mask=mask, other=0).to(tl.float32)
        y = tl.load(y_ptr + offsets, mask=mask, other=0).to(tl.float32)
        dx = dy * y
        tl.store(dx_ptr + offsets, dx, mask=mask)


def _can_use_triton(x: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and x.is_cuda
        and x.dtype in _SUPPORTED_DTYPES
    )


def _launch_exp_forward(x: torch.Tensor) -> torch.Tensor:
    n_elements = x.numel()
    if n_elements == 0:
        return torch.empty_like(x)

    x_flat = x.reshape(-1)
    y_flat = torch.empty_like(x_flat)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _exp_fwd_kernel[grid](
        x_flat,
        y_flat,
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=8,
    )
    return y_flat.view(x.shape)


def _launch_exp_backward(grad_output: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    n_elements = grad_output.numel()
    if n_elements == 0:
        return torch.empty_like(grad_output)

    dy_flat = grad_output.reshape(-1)
    y_flat = output.reshape(-1)
    dx_flat = torch.empty_like(dy_flat)

    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _exp_bwd_kernel[grid](
        dy_flat,
        y_flat,
        dx_flat,
        n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=8,
    )
    return dx_flat.view(grad_output.shape)


class _VectorExpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        if _can_use_triton(x):
            y = _launch_exp_forward(x)
            ctx._use_triton = True
            ctx.save_for_backward(y)
            return y

        y = torch.exp(x)
        ctx._use_triton = False
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (y,) = ctx.saved_tensors

        if ctx._use_triton and _can_use_triton(grad_output) and _can_use_triton(y):
            grad_input = _launch_exp_backward(grad_output, y)
            return grad_input

        return grad_output * y


def run(*inputs):
    if len(inputs) < 1:
        raise TypeError("run expected at least 1 input tensor")

    x = inputs[0]
    output = _VectorExpFunction.apply(x)
    return {"output": output}