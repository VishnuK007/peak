from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KERNELBENCH_SRC = PROJECT_ROOT / "external" / "KernelBench" / "src"
TRITONBENCH_ROOT = PROJECT_ROOT / "external" / "tritonbench"


def status(message: str) -> None:
    print(f"[verify_triton_stack] {message}", flush=True)


def main() -> None:
    if KERNELBENCH_SRC.exists():
        sys.path.insert(0, str(KERNELBENCH_SRC))
    if TRITONBENCH_ROOT.exists():
        sys.path.insert(0, str(TRITONBENCH_ROOT))

    try:
        import torch
        import triton
        import triton.language as tl
    except Exception as exc:
        raise SystemExit(f"Failed to import torch/triton: {exc}") from exc

    status(f"torch={torch.__version__}")
    status(f"triton={triton.__version__}")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Cannot verify local Triton CUDA execution.")

    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    status(f"device={device_name}")
    status(f"capability=sm_{capability[0]}{capability[1]}")

    try:
        from kernelbench.dataset import construct_kernelbench_dataset
        from kernelbench.eval import eval_kernel_against_ref, get_torch_dtype_from_string
    except Exception as exc:
        raise SystemExit(f"Failed to import KernelBench evaluation modules: {exc}") from exc

    try:
        from tritonbench.operators import load_opbench_by_name
        from tritonbench.utils.parser import get_parser
        from tritonbench.utils.triton_op import BASELINE_BENCHMARKS
    except Exception as exc:
        raise SystemExit(f"Failed to import TritonBench modules: {exc}") from exc

    dataset = construct_kernelbench_dataset(level=1, source="local")
    problem = dataset.get_problem_by_id(1)
    status(f"KernelBench import OK (level={dataset.level}, problem={problem.name})")
    status(f"KernelBench eval helpers OK ({eval_kernel_against_ref.__name__}, {get_torch_dtype_from_string.__name__})")

    starter_operators = ["vector_add", "vector_exp", "softmax", "layer_norm", "rms_norm", "welford", "gemm"]
    for operator in starter_operators:
        op_cls = load_opbench_by_name(operator)
        if operator not in BASELINE_BENCHMARKS:
            raise SystemExit(f"TritonBench operator {operator} has no registered baseline backend.")
        status(f"TritonBench import OK ({operator} -> {op_cls.__name__})")

    parser = get_parser()
    tb_args, extra_args = parser.parse_known_args(
        [
            "--op",
            "vector_add",
            "--device",
            "cuda",
            "--precision",
            "fp32",
            "--input-id",
            "0",
            "--num-inputs",
            "1",
        ]
    )
    vector_add_bench = load_opbench_by_name("vector_add")(tb_args=tb_args, extra_args=extra_args)
    example_inputs = next(vector_add_bench.get_input_iter())
    status(f"TritonBench sample input loaded for vector_add ({len(example_inputs)} tensors)")

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)

    n_elements = 4096
    x = torch.randn(n_elements, device="cuda", dtype=torch.float32)
    y = torch.randn(n_elements, device="cuda", dtype=torch.float32)
    out = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=256)
    torch.cuda.synchronize()

    if not torch.allclose(out, x + y, atol=1e-5, rtol=1e-5):
        raise SystemExit("Triton CUDA smoke test failed: output mismatch.")

    status("Triton CUDA smoke test passed.")


if __name__ == "__main__":
    main()
