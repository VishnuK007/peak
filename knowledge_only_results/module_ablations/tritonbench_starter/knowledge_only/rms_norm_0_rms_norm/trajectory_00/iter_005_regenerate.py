import torch
import triton
import triton.language as tl


def _reference_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    x_norm = x_fp32 * torch.rsqrt(variance + eps)
    return weight * x_norm.to(input_dtype)


@triton.jit
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    H,
    stride_xm,
    stride_xh,
    stride_ym,
    stride_yh,
    stride_w,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return

    x_row_ptr = x_ptr + row * stride_xm
    y_row_ptr = y_ptr + row * stride_ym

    sum_sq = tl.zeros((), dtype=tl.float32)

    for off in tl.range(0, H, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < H
        x = tl.load(x_row_ptr + cols * stride_xh, mask=mask, other=0)
        x_f = x.to(tl.float32)
        sum_sq += tl.sum(x_f * x_f, axis=0)

    var = sum_sq / H
    rstd = tl.rsqrt(var + eps)

    for off in tl.range(0, H, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < H

        x = tl.load(x_row_ptr + cols * stride_xh, mask=mask, other=0)
        w = tl.load(w_ptr + cols * stride_w, mask=mask, other=0)

        norm = (x.to(tl.float32) * rstd).to(x.dtype)
        out = norm * w.to(x.dtype)

        tl.store(y_row_ptr + cols * stride_yh, out, mask=mask)


def _select_block_size(h: int) -> int:
    if h <= 128:
        return 128
    if h <= 256:
        return 256
    if h <= 512:
        return 512
    return 1024


def _select_num_warps(block_size: int) -> int:
    if block_size <= 256:
        return 4
    if block_size <= 512:
        return 4
    return 8


class _RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        if (
            not x.is_cuda
            or not weight.is_cuda
            or x.dim() != 2
            or weight.dim() != 1
            or x.shape[-1] != weight.shape[0]
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or weight.dtype != x.dtype
        ):
            ctx.eps = eps
            ctx.save_for_backward(x, weight)
            return _reference_rms_norm(x, weight, eps)

        M, H = x.shape
        y = torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)

        block_size = _select_block_size(H)
        num_warps = _select_num_warps(block_size)

        grid = (M,)
        _rms_norm_fwd_kernel[grid](
            x,
            weight,
            y,
            M,
            H,
            x.stride(0),
            x.stride(1),
            y.stride(0),
            y.stride(1),
            weight.stride(0),
            eps,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            num_stages=2,
        )

        ctx.eps = eps
        ctx.save_for_backward(x, weight)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        eps = ctx.eps

        grad_x = grad_w = None

        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]

        if need_x or need_w:
            with torch.enable_grad():
                x_ref = x.detach().requires_grad_(need_x)
                w_ref = weight.detach().requires_grad_(need_w)
                y_ref = _reference_rms_norm(x_ref, w_ref, eps)
                grads = torch.autograd.grad(
                    y_ref,
                    (x_ref, w_ref),
                    grad_outputs=grad_output,
                    allow_unused=True,
                )
                grad_x, grad_w = grads

        return grad_x, grad_w, None


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _RMSNormFunction.apply(x, weight, eps)


def run(*inputs):
    if len(inputs) != 3:
        raise ValueError(f"expected 3 inputs (H, input, weight), got {len(inputs)}")
    _, x, weight = inputs
    return rms_norm(x, weight, 1e-6)