import torch
import triton
import triton.language as tl


_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_SM_COUNT_CACHE = {}


@triton.jit
def _exp_kernel_persistent(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid = tl.num_programs(axis=0)
    block_start = pid * BLOCK_SIZE
    stride = num_pid * BLOCK_SIZE

    for start in tl.range(block_start, n_elements, stride):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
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


def _get_sm_count(device: torch.device) -> int:
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device()
    sm_count = _SM_COUNT_CACHE.get(idx)
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        _SM_COUNT_CACHE[idx] = sm_count
    return sm_count


def _select_launch_config(n_elements: int, dtype: torch.dtype, sm_count: int):
    if n_elements < 4096:
        block_size, num_warps, num_stages = 256, 4, 2
    elif n_elements < 262144:
        block_size, num_warps, num_stages = 512, 4, 2
    else:
        if dtype == torch.float32:
            block_size, num_warps, num_stages = 512, 8, 2
        else:
            block_size, num_warps, num_stages = 1024, 8, 2

    num_blocks = triton.cdiv(n_elements, block_size)
    max_programs = sm_count * (2 if block_size >= 1024 else 4)
    grid = min(num_blocks, max_programs)
    return block_size, num_warps, num_stages, grid


def _triton_exp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elements = out.numel()
    sm_count = _get_sm_count(x.device)
    block_size, num_warps, num_stages, grid = _select_launch_config(
        n_elements, x.dtype, sm_count
    )
    _exp_kernel_persistent[(grid,)](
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
        if torch.is_grad_enabled() and x.requires_grad:
            return _TritonExpFunction.apply(x)
        return _triton_exp(x)
    return torch.exp(x)