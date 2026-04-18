import torch
import torch.nn as nn
import triton
import triton.language as tl


_MATMUL_CONFIGS = [
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=4,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=4,
        num_stages=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=4,
        num_stages=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 16, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
]


@triton.jit
def _matmul_dense_even_blockptr_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)

    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M
    offs_n = pid_n * BLOCK_N

    a_block_ptr = tl.make_block_ptr(
        base=a_ptr,
        shape=(M, K),
        strides=(K, 1),
        offsets=(offs_m, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    b_block_ptr = tl.make_block_ptr(
        base=b_ptr,
        shape=(K, N),
        strides=(N, 1),
        offsets=(0, offs_n),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0),
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_block_ptr)
        b = tl.load(b_block_ptr)
        acc += tl.dot(a, b, input_precision=INPUT_PRECISION)
        a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K))
        b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K, 0))

    c_block_ptr = tl.make_block_ptr(
        base=c_ptr,
        shape=(M, N),
        strides=(N, 1),
        offsets=(offs_m, offs_n),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )
    tl.store(c_block_ptr, acc)


@triton.autotune(configs=_MATMUL_CONFIGS, key=["M", "N", "K"])
@triton.heuristics(
    {
        "EVEN_M": lambda args: args["M"] % args["BLOCK_M"] == 0,
        "EVEN_N": lambda args: args["N"] % args["BLOCK_N"] == 0,
        "EVEN_K": lambda args: args["K"] % args["BLOCK_K"] == 0,
    }
)
@triton.jit
def _matmul_dense_blockptr_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n

    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)

    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BLOCK_M
    offs_n = pid_n * BLOCK_N

    a_block_ptr = tl.make_block_ptr(
        base=a_ptr,
        shape=(M, K),
        strides=(K, 1),
        offsets=(offs_m, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    b_block_ptr = tl.make_block_ptr(
        base=b_ptr,
        shape=(K, N),
        strides=(N, 1),
        offsets=(0, offs_n),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0),
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            if EVEN_M:
                a = tl.load(a_block_ptr)
            else:
                a = tl.load(a_block_ptr, boundary_check=(0,), padding_option="zero")
            if EVEN_N:
                b = tl.load(b_block_ptr)
            else:
                b = tl.load(b_block_ptr, boundary_check=(1,), padding_option="zero")
        else:
            if EVEN_M:
                a = tl.load(a_block_ptr, boundary_check=(1,), padding_option="zero")
            else:
                a = tl.load(a_block_ptr, boundary_check=(0, 1), padding_option="zero")
            if EVEN_N:
                b = tl.load(b_block_ptr, boundary_check=(0,), padding_option="zero")
            else:
                b = tl.load(b_block_ptr, boundary_check=(0, 1), padding_option="zero")

        acc += tl.dot(a, b, input_precision=INPUT_PRECISION)
        a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K))
        b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K, 0))

    c_block_ptr = tl.make_block_ptr(
        base=c_ptr,
        shape=(M, N),
        strides=(N, 1),
        offsets=(offs_m, offs_n),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )

    if EVEN_M and EVEN_N:
        tl.store(c_block_ptr, acc)
    elif EVEN_M:
        tl.store(c_block_ptr, acc, boundary_check=(1,))
    elif EVEN_N:
        tl.store(c_block_ptr, acc, boundary_check=(0,))
    else:
        tl.store(c_block_ptr, acc, boundary_check=(0, 1))


def _supports_triton_matmul(a: torch.Tensor, b: torch.Tensor) -> bool:
    if not (a.is_cuda and b.is_cuda):
        return False
    if a.device != b.device:
        return False
    if a.ndim != 2 or b.ndim != 2:
        return False
    if a.shape[1] != b.shape[0]:
        return False
    if a.dtype != b.dtype:
        return False
    if a.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if a.numel() == 0 or b.numel() == 0:
        return False
    return True


def _is_row_major_dense(x: torch.Tensor) -> bool:
    return x.is_contiguous() and x.stride(1) == 1


def _input_precision(dtype: torch.dtype):
    if dtype == torch.float32:
        return "tf32" if torch.backends.cuda.matmul.allow_tf32 else "ieee"
    return "ieee"


def _fast_launch_config(dtype: torch.dtype, M: int, N: int, K: int):
    if dtype in (torch.float16, torch.bfloat16):
        if M >= 256 and N >= 256 and (M % 128 == 0) and (N % 128 == 0):
            if K % 64 == 0:
                return {
                    "BLOCK_M": 128,
                    "BLOCK_N": 128,
                    "BLOCK_K": 64,
                    "GROUP_M": 8,
                    "num_warps": 8,
                    "num_stages": 3,
                }
            if K % 32 == 0:
                return {
                    "BLOCK_M": 128,
                    "BLOCK_N": 128,
                    "BLOCK_K": 32,
                    "GROUP_M": 8,
                    "num_warps": 8,
                    "num_stages": 3,
                }
        if (M % 64 == 0) and (N % 64 == 0):
            if K % 64 == 0:
                return {
                    "BLOCK_M": 64,
                    "BLOCK_N": 64,
                    "BLOCK_K": 64,
                    "GROUP_M": 8,
                    "num_warps": 4,
                    "num_stages": 4,
                }
            if K % 32 == 0:
                return {
                    "BLOCK_M": 64,
                    "BLOCK_N": 64,
                    "BLOCK_K": 32,
                    "GROUP_M": 8,
                    "num_warps": 4,
                    "num_stages": 3,
                }

    if M >= 256 and N >= 256 and (M % 128 == 0) and (N % 128 == 0) and (K % 32 == 0):
        return {
            "BLOCK_M": 128,
            "BLOCK_N": 128,
            "BLOCK_K": 32,
            "GROUP_M": 8,
            "num_warps": 8,
            "num_stages": 3,
        }

    if (M % 64 == 0) and (N % 64 == 0) and (K % 32 == 0):
        return {
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "BLOCK_K": 32,
            "GROUP_M": 8,
            "num_warps": 4,
            "num_stages": 3,
        }

    return None


def triton_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not _supports_triton_matmul(a, b):
        return torch.mm(a, b)

    if not (_is_row_major_dense(a) and _is_row_major_dense(b)):
        return torch.mm(a, b)

    M, K = a.shape
    _, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    input_precision = _input_precision(a.dtype)

    fast_cfg = _fast_launch_config(a.dtype, M, N, K)
    if fast_cfg is not None:
        grid = (
            triton.cdiv(M, fast_cfg["BLOCK_M"]) * triton.cdiv(N, fast_cfg["BLOCK_N"]),
        )
        _matmul_dense_even_blockptr_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            INPUT_PRECISION=input_precision,
            BLOCK_M=fast_cfg["BLOCK_M"],
            BLOCK_N=fast_cfg["BLOCK_N"],
            BLOCK_K=fast_cfg["BLOCK_K"],
            GROUP_M=fast_cfg["GROUP_M"],
            num_warps=fast_cfg["num_warps"],
            num_stages=fast_cfg["num_stages"],
        )
        return c

    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
    )

    _matmul_dense_blockptr_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        INPUT_PRECISION=input_precision,
    )
    return c


class ModelNew(nn.Module):
    """
    Simple model that performs a single square matrix multiplication (C = A * B)
    """

    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return triton_matmul(A, B)


N = 2048 * 2


def get_inputs():
    A = torch.rand(N, N)
    B = torch.rand(N, N)
    return [A, B]


def get_init_inputs():
    return []