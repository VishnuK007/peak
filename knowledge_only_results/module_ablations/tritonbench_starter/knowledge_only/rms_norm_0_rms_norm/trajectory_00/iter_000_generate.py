import torch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None


EPS = 1e-6
_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


def _torch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    x_norm = x_fp32 * torch.rsqrt(variance + eps)
    return weight * x_norm.to(input_dtype)


@triton.jit
def _rms_norm_fwd_contig_kernel(
    x_ptr,
    y_ptr,
    w_ptr,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * n_cols

    acc = tl.zeros((1,), dtype=tl.float32)

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0)
        x_fp32 = x.to(tl.float32)
        acc += tl.sum(x_fp32 * x_fp32, axis=0)

    inv_rms = tl.rsqrt(acc / n_cols + eps)

    for off in range(0, n_cols, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(x_ptr + row_start + cols, mask=mask, other=0.0)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0)
        x_norm = (x.to(tl.float32) * inv_rms).to(x.dtype)
        y = (x_norm * w).to(x.dtype)
        tl.store(y_ptr + row_start + cols, y, mask=mask)


def _select_launch_config(n_cols: int):
    if n_cols <= 1024:
        return 256, 4, 2
    if n_cols <= 4096:
        return 512, 4, 2
    return 1024, 8, 2


def _can_use_triton(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if triton is None:
        return False
    if not (torch.is_tensor(x) and torch.is_tensor(weight)):
        return False
    if x.device.type != "cuda" or weight.device.type != "cuda":
        return False
    if x.device != weight.device:
        return False
    if x.dtype != weight.dtype:
        return False
    if x.dtype not in _SUPPORTED_DTYPES:
        return False
    if x.ndim < 1:
        return False
    if x.numel() == 0:
        return False
    if weight.ndim != 1:
        return False
    if x.shape[-1] != weight.numel():
        return False
    if not x.is_contiguous():
        return False
    if not weight.is_contiguous():
        return False
    return True


def _triton_rms_norm_forward(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    x_2d = x.view(-1, x.shape[-1])
    rows, n_cols = x_2d.shape
    y = torch.empty_like(x)
    y_2d = y.view(-1, n_cols)

    block_size, num_warps, num_stages = _select_launch_config(n_cols)

    _rms_norm_fwd_contig_kernel[(rows,)](
        x_2d,
        y_2d,
        weight,
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        ctx.eps = float(eps)
        ctx.save_for_backward(x, weight)
        if _can_use_triton(x, weight):
            return _triton_rms_norm_forward(x, weight, ctx.eps)
        return _torch_rms_norm(x, weight, ctx.eps)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        eps = ctx.eps

        grad_x = None
        grad_weight = None

        x_fp32 = x.to(torch.float32)
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
        x_norm_cast = (x_fp32 * inv_rms).to(x.dtype)

        if ctx.needs_input_grad[0]:
            g = (grad_out * weight).to(torch.float32)
            dot = (g * x_fp32).sum(dim=-1, keepdim=True)
            n = x.shape[-1]
            grad_x_fp32 = g * inv_rms - x_fp32 * (inv_rms * inv_rms * inv_rms) * (dot / n)
            grad_x = grad_x_fp32.to(x.dtype)

        if ctx.needs_input_grad[1]:
            grad_weight = grad_out * x_norm_cast
            if grad_weight.ndim > 1:
                reduce_dims = tuple(range(grad_weight.ndim - 1))
                grad_weight = grad_weight.sum(dim=reduce_dims)
            grad_weight = grad_weight.to(weight.dtype)

        return grad_x, grad_weight, None


def _extract_tensors(inputs):
    tensors = [arg for arg in inputs if torch.is_tensor(arg)]
    if len(tensors) < 2:
        raise TypeError("run(*inputs) expects inputs containing at least input and weight tensors")
    return tensors[0], tensors[1]


def run(*inputs):
    x, weight = _extract_tensors(inputs)
    return _RMSNormFn.apply(x, weight, EPS)


__all__ = ["run"]