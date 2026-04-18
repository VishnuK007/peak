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
        "EVEN_N": lambda args: (args["n_elements"] % (args["BLOCK_SIZE"] * args["UNROLL"])) == 0,
    }
)
@triton.jit
def _vector_add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    UNROLL: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    lane = tl.arange(0, BLOCK_SIZE)
    block_start = pid * BLOCK_SIZE * UNROLL

    if EVEN_N:
        for i in tl.static_range(0, UNROLL):
            offsets = block_start + i * BLOCK_SIZE + lane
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
        for i in tl.static_range(0, UNROLL):
            offsets = block_start + i * BLOCK_SIZE + lane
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


def _pick_config(n_elements: int, element_size: int):
    if element_size >= 8:
        if n_elements >= 1 << 20:
            return 256, 2, 8, 2
        if n_elements >= 1 << 15:
            return 256, 2, 4, 2
        return 128, 2, 4, 2

    if n_elements >= 1 << 20:
        return 256, 4, 8, 2
    if n_elements >= 1 << 15:
        return 256, 4, 4, 2
    if n_elements >= 1 << 12:
        return 256, 2, 4, 2
    return 128, 2, 4, 2


def run(*inputs):
    if len(inputs) != 2:
        raise TypeError(f"run expected 2 inputs, got {len(inputs)}")

    x, y = inputs

    if not _can_use_triton(x, y):
        return torch.add(x, y)

    n_elements = x.numel()
    if n_elements == 0:
        return torch.empty_like(x)

    # Triton launch overhead can dominate very small pointwise ops.
    if n_elements * x.element_size() <= 16384:
        return torch.add(x, y)

    out = torch.empty_like(x)
    block_size, unroll, num_warps, num_stages = _pick_config(n_elements, x.element_size())
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"] * meta["UNROLL"]),)

    _vector_add_kernel[grid](
        x,
        y,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
        UNROLL=unroll,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out