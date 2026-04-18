import torch
import triton
import triton.language as tl


_SUPPORTED_DTYPES = {
    torch.float16,
    torch.float32,
    torch.float64,
    torch.bfloat16,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
}

_SM_COUNT_CACHE = {}


@triton.heuristics(
    {
        "EVEN_N": lambda args: (args["n_elements"] % args["BLOCK_SIZE"]) == 0,
    }
)
@triton.jit
def _vector_add_persistent_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    n_programs = tl.num_programs(axis=0)
    n_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    lane_offsets = tl.arange(0, BLOCK_SIZE)

    block = pid
    while block < n_blocks:
        block_start = tl.multiple_of(block * BLOCK_SIZE, BLOCK_SIZE)
        offsets = tl.max_contiguous(block_start + lane_offsets, 128)

        if EVEN_N:
            x = tl.load(
                x_ptr + offsets,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )
            y = tl.load(
                y_ptr + offsets,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )
            tl.store(out_ptr + offsets, x + y)
        else:
            mask = offsets < n_elements
            x = tl.load(
                x_ptr + offsets,
                mask=mask,
                other=0,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )
            y = tl.load(
                y_ptr + offsets,
                mask=mask,
                other=0,
                cache_modifier=".cg",
                eviction_policy="evict_first",
            )
            tl.store(out_ptr + offsets, x + y, mask=mask)

        block += n_programs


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


def _get_sm_count(device: torch.device) -> int:
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    sm_count = _SM_COUNT_CACHE.get(index)
    if sm_count is None:
        sm_count = torch.cuda.get_device_properties(index).multi_processor_count
        _SM_COUNT_CACHE[index] = sm_count
    return sm_count


def _launch_config(n_elements: int):
    if n_elements >= 1 << 21:
        return 2048, 8, 2, 4
    if n_elements >= 1 << 17:
        return 1024, 4, 2, 4
    if n_elements >= 1 << 14:
        return 512, 4, 2, 3
    return 256, 4, 2, 2


def run(*inputs):
    if len(inputs) != 2:
        raise TypeError(f"run expected 2 inputs, got {len(inputs)}")

    x, y = inputs

    if not _can_use_triton(x, y):
        return x + y

    n_elements = x.numel()
    if n_elements == 0:
        return torch.empty_like(x)

    if n_elements < 8192:
        return x + y

    out = torch.empty_like(x)

    block_size, num_warps, num_stages, waves_per_sm = _launch_config(n_elements)
    sm_count = _get_sm_count(x.device)
    n_blocks = triton.cdiv(n_elements, block_size)
    grid = (max(1, min(n_blocks, sm_count * waves_per_sm)),)

    _vector_add_persistent_kernel[grid](
        x,
        y,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out