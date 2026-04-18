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

    @triton.jit
    def _rms_norm_small_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        n_cols,
        stride_xm,
        stride_xn,
        stride_w,
        stride_ym,
        stride_yn,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        x = tl.load(x_ptr + pid * stride_xm + cols * stride_xn, mask=mask, other=0.0)
        x_fp32 = x.to(tl.float32)
        mean_sq = tl.sum(x_fp32 * x_fp32, axis=0) / n_cols
        inv_rms = tl.rsqrt(mean_sq + eps)

        w = tl.load(w_ptr + cols * stride_w, mask=mask, other=0.0)
        y = (x_fp32 * inv_rms).to(x.dtype) * w
        tl.store(y_ptr + pid * stride_ym + cols * stride_yn, y, mask=mask)

    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        n_cols,
        stride_xm,
        stride_xn,
        stride_w,
        stride_ym,
        stride_yn,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)

        x_row_ptr = x_ptr + pid * stride_xm
        y_row_ptr = y_ptr + pid * stride_ym

        sum_sq = tl.zeros((), dtype=tl.float32)
        for start in tl.range(0, n_cols, BLOCK_SIZE):
            cols = start + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            x = tl.load(x_row_ptr + cols * stride_xn, mask=mask, other=0.0)
            x_fp32 = x.to(tl.float32)
            sum_sq += tl.sum(x_fp32 * x_fp32, axis=0)

        mean_sq = sum_sq / n_cols
        inv_rms = tl.rsqrt(mean_sq + eps)

        for start in tl.range(0, n_cols, BLOCK_SIZE):
            cols = start + tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols
            x = tl.load(x_row_ptr + cols * stride_xn, mask=mask, other=0.0)
            w = tl.load(w_ptr + cols * stride_w, mask=mask, other=0.0)
            y = (x.to(tl.float32) * inv_rms).to(x.dtype) * w
            tl.store(y_row_ptr + cols * stride_yn, y, mask=mask)


def _choose_launch_config(n_cols: int):
    if n_cols <= 1024:
        block = max(128, int(triton.next_power_of_2(n_cols)))
        num_warps = 4 if block <= 256 else 8
        return True, block, num_warps, 2
    if n_cols <= 4096:
        return False, 256, 4, 2
    if n_cols <= 16384:
        return False, 256, 8, 2
    return False, 512, 8, 2


def _can_use_triton(x: torch.Tensor, weight: torch.Tensor) -> bool:
    if not _HAS_TRITON:
        return False
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        return False
    if not x.is_cuda or not weight.is_cuda:
        return False
    if x.device != weight.device:
        return False
    if x.requires_grad or weight.requires_grad:
        return False
    if x.dim() != 2 or weight.dim() != 1:
        return False
    if x.shape[0] == 0 or x.shape[1] == 0:
        return False
    if x.shape[1] != weight.numel():
        return False
    if x.dtype != weight.dtype:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if x.stride(0) < 0 or x.stride(1) < 0 or weight.stride(0) < 0:
        return False
    return True


def _triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    out = torch.empty_like(x)
    m, n = x.shape
    use_small, block, num_warps, num_stages = _choose_launch_config(n)
    grid = (m,)

    if use_small:
        _rms_norm_small_kernel[grid](
            x,
            weight,
            out,
            n,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            out.stride(0),
            out.stride(1),
            eps,
            BLOCK_SIZE=block,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        _rms_norm_kernel[grid](
            x,
            weight,
            out,
            n,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            out.stride(0),
            out.stride(1),
            eps,
            BLOCK_SIZE=block,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def run(*inputs):
    if len(inputs) == 3:
        _, x, weight = inputs
    elif len(inputs) == 2:
        x, weight = inputs
    else:
        raise TypeError(f"expected 2 or 3 inputs, got {len(inputs)}")

    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("run expects tensor inputs for x and weight")

    if _can_use_triton(x, weight):
        return _triton_rms_norm(x, weight, _EPS)
    return _torch_rms_norm(x, weight, _EPS)


__all__ = ["run"]