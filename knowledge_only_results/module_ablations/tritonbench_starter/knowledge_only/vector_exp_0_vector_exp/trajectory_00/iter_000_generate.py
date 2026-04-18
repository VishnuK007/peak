import torch
import triton
import triton.language as tl


_FWD_CONFIGS = [
    triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
]

_BWD_CONFIGS = [
    triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
]


@triton.autotune(configs=_FWD_CONFIGS, key=["n_elements"])
@triton.jit
def _exp_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    y = tl.exp(x)
    tl.store(y_ptr + offsets, y, mask=mask)


@triton.autotune(configs=_BWD_CONFIGS, key=["n_elements"])
@triton.jit
def _exp_backward_kernel(
    grad_ptr,
    y_ptr,
    dx_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    dx = grad * y
    tl.store(dx_ptr + offsets, dx, mask=mask)


def _is_supported_triton_tensor(x: torch.Tensor) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.device.type == "cuda"
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.is_contiguous()
    )


def _launch_exp(x: torch.Tensor) -> torch.Tensor:
    y = torch.empty_like(x)
    n_elements = x.numel()
    if n_elements == 0:
        return y
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _exp_kernel[grid](x, y, n_elements)
    return y


def _launch_exp_backward(grad_output: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    dx = torch.empty_like(grad_output)
    n_elements = grad_output.numel()
    if n_elements == 0:
        return dx
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    _exp_backward_kernel[grid](grad_output, y, dx, n_elements)
    return dx


class _TritonExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if not _is_supported_triton_tensor(x):
            y = torch.exp(x)
            ctx._triton_used = False
            if ctx.needs_input_grad[0]:
                ctx.save_for_backward(y)
            return y

        y = _launch_exp(x)
        ctx._triton_used = True
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None

        (y,) = ctx.saved_tensors

        if (
            getattr(ctx, "_triton_used", False)
            and _is_supported_triton_tensor(grad_output)
            and _is_supported_triton_tensor(y)
            and grad_output.shape == y.shape
        ):
            return _launch_exp_backward(grad_output, y)

        return grad_output * y


def run(*inputs):
    if len(inputs) != 1:
        raise ValueError(f"vector_exp expects 1 input, got {len(inputs)}")
    x = inputs[0]
    return _TritonExp.apply(x)