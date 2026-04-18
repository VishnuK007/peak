import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


_EPS = 1e-6


def _torch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    input_dtype = x.dtype
    hidden_states = x.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return weight * hidden_states.to(input_dtype)


if _HAS_TRITON:
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": 128}, num_warps=2, num_stages=2),
            triton.Config({"BLOCK_N": 256}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_N": 512}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_N": 1024}, num_warps=8, num_stages=1),
        ],
        key=["N"],
    )
    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        N,
        eps,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_start = row * N
        offs = tl.arange(0, BLOCK_N)

        sumsq = tl.zeros((1,), dtype=tl.float32)
        for start in tl.range(0, N, BLOCK_N):
            idx = start + offs
            mask = idx < N
            x = tl.load(x_ptr + row_start + idx, mask=mask, other=0).to(tl.float32)
            sumsq += tl.sum(x * x, axis=0)

        mean = sumsq[0] / N
        rstd = tl.rsqrt(mean + eps)
        out_dtype = y_ptr.type.element_ty

        for start in tl.range(0, N, BLOCK_N):
            idx = start + offs
            mask = idx < N
            x = tl.load(x_ptr + row_start + idx, mask=mask, other=0).to(tl.float32)
            w = tl.load(w_ptr + idx, mask=mask, other=0).to(out_dtype)
            y = (x * rstd).to(out_dtype) * w
            tl.store(y_ptr + row_start + idx, y, mask=mask)


def run(*inputs):
    if len(inputs) >= 3 and not torch.is_tensor(inputs[0]):
        _, x, weight = inputs[:3]
    elif len(inputs) >= 2:
        x, weight = inputs[:2]
    else:
        raise TypeError("run expects either (H, x, weight) or (x, weight)")

    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("x and weight must be torch.Tensor")

    if (
        not _HAS_TRITON
        or x.device.type != "cuda"
        or weight.device.type != "cuda"
        or x.dtype != weight.dtype
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or x.numel() == 0
        or x.shape[-1] == 0
        or weight.dim() != 1
        or weight.numel() != x.shape[-1]
        or not x.is_contiguous()
        or not weight.is_contiguous()
    ):
        return _torch_rms_norm(x, weight, _EPS)

    hidden_size = x.shape[-1]
    x_2d = x.reshape(-1, hidden_size)
    out_2d = torch.empty_like(x_2d)

    grid = (x_2d.shape[0],)
    _rms_norm_kernel[grid](
        x_2d,
        weight,
        out_2d,
        hidden_size,
        _EPS,
    )
    return out_2d.view_as(x)