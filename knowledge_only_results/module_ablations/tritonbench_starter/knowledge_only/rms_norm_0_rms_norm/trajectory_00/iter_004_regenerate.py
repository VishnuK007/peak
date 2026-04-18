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


def _reference_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    input_dtype = x.dtype
    hidden_states = x.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return weight * hidden_states.to(input_dtype)


if _HAS_TRITON:
    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        H,
        stride_x0,
        stride_x1,
        stride_y0,
        stride_y1,
        stride_w0,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)

        x_row_ptr = x_ptr + row * stride_x0
        y_row_ptr = y_ptr + row * stride_y0

        sum_sq = 0.0
        for off in tl.range(0, H, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < H
            x = tl.load(x_row_ptr + cols * stride_x1, mask=mask, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)

        inv_rms = tl.rsqrt(sum_sq / H + eps)

        for off in tl.range(0, H, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < H

            x = tl.load(x_row_ptr + cols * stride_x1, mask=mask, other=0.0)
            w = tl.load(w_ptr + cols * stride_w0, mask=mask, other=0.0)

            y = (x.to(tl.float32) * inv_rms).to(x.dtype)
            out = y * w

            tl.store(y_row_ptr + cols * stride_y1, out, mask=mask)


def _select_config(H: int):
    if H <= 512:
        return 256, 4, 2
    if H <= 4096:
        return 512, 4, 2
    return 1024, 8, 2


def _can_use_triton(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not _HAS_TRITON:
        return False
    if not x.is_cuda or not weight.is_cuda:
        return False
    if x.device != weight.device:
        return False
    if x.dtype != weight.dtype:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if x.numel() == 0:
        return False
    if x.shape[-1] != weight.numel():
        return False
    return True


def _rms_norm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    H = x.shape[-1]

    x_work = x
    if x_work.dim() == 1:
        x_work = x_work.unsqueeze(0)

    if not x_work.is_contiguous():
        x_work = x_work.contiguous()

    x_2d = x_work.reshape(-1, H)

    w = weight
    if not w.is_contiguous():
        w = w.contiguous()

    y_2d = torch.empty_like(x_2d)

    BLOCK_SIZE, num_warps, num_stages = _select_config(H)

    grid = (x_2d.shape[0],)
    _rms_norm_fwd_kernel[grid](
        x_2d,
        w,
        y_2d,
        H,
        x_2d.stride(0),
        x_2d.stride(1),
        y_2d.stride(0),
        y_2d.stride(1),
        w.stride(0),
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    if x.dim() == 1:
        return y_2d[0]
    return y_2d.reshape(x_work.shape).reshape(x.shape)


def run(*inputs):
    if len(inputs) == 3:
        _, x, weight = inputs
    elif len(inputs) == 2:
        x, weight = inputs
    else:
        raise TypeError(f"Expected 2 or 3 inputs, got {len(inputs)}")

    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("run expects tensor inputs for x and weight")

    if _can_use_triton(x, weight):
        return _rms_norm_triton(x, weight, _EPS)

    return _reference_rms_norm(x, weight, _EPS)