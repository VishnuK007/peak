import torch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None

EPS = 1e-6

__all__ = ["run"]


def _rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    input_dtype = x.dtype
    hidden_states = x.to(torch.float32)
    variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return weight * hidden_states.to(input_dtype)


def _can_use_triton(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if triton is None or tl is None:
        return False
    if not x.is_cuda or not weight.is_cuda:
        return False
    if x.device != weight.device:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if weight.dtype != x.dtype:
        return False
    if weight.ndim != 1:
        return False
    if x.ndim < 1:
        return False
    if x.shape[-1] != weight.numel():
        return False
    return True


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 256}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
        ],
        key=["H"],
    )
    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        H,
        stride_xm,
        stride_xh,
        stride_ym,
        stride_yh,
        stride_w,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(axis=0)
        row_x_ptr = x_ptr + row * stride_xm
        row_y_ptr = y_ptr + row * stride_ym

        cols = tl.arange(0, BLOCK_SIZE)
        acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

        for start in range(0, H, BLOCK_SIZE):
            offs = start + cols
            mask = offs < H
            x = tl.load(row_x_ptr + offs * stride_xh, mask=mask, other=0.0)
            x_f32 = x.to(tl.float32)
            acc += x_f32 * x_f32

        sumsq = tl.sum(acc, axis=0)
        inv_rms = tl.rsqrt(sumsq / H + eps)

        for start in range(0, H, BLOCK_SIZE):
            offs = start + cols
            mask = offs < H
            x = tl.load(row_x_ptr + offs * stride_xh, mask=mask, other=0.0)
            w = tl.load(w_ptr + offs * stride_w, mask=mask, other=0.0)
            x_norm = tl.cast(x.to(tl.float32) * inv_rms, x.dtype)
            y = x_norm * w
            tl.store(row_y_ptr + offs * stride_yh, y, mask=mask)


def _rms_norm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    h = x.shape[-1]
    x_work = x if (x.is_contiguous() and x.stride(-1) == 1) else x.contiguous()
    x_flat = x_work.reshape(-1, h)
    w = weight.contiguous()
    y_flat = torch.empty_like(x_flat)

    grid = (x_flat.shape[0],)
    with torch.cuda.device(x_flat.device):
        _rms_norm_fwd_kernel[grid](
            x_flat,
            w,
            y_flat,
            h,
            x_flat.stride(0),
            x_flat.stride(1),
            y_flat.stride(0),
            y_flat.stride(1),
            w.stride(0),
            eps,
        )
    return y_flat.reshape(x_work.shape).reshape(x.shape)


def run(*inputs):
    if len(inputs) != 3:
        raise ValueError(f"expected 3 inputs (H, input, weight), got {len(inputs)}")
    _, x, weight = inputs
    if _can_use_triton(x, weight):
        return _rms_norm_triton(x, weight, EPS)
    return _rms_norm_ref(x, weight, EPS)