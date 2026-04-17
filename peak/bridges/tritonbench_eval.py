from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from typing import Any


def _to_json_line(payload: dict) -> None:
    print(json.dumps(payload, sort_keys=True))


def _clone_value(value: Any) -> Any:
    if hasattr(value, "clone"):
        return value.clone()
    if isinstance(value, (list, tuple)):
        return type(value)(_clone_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _clone_value(item) for key, item in value.items()}
    return copy.deepcopy(value)


def _flatten_tensors(value: Any) -> list[Any]:
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        return [value]
    if isinstance(value, dict):
        result: list[Any] = []
        for item in value.values():
            result.extend(_flatten_tensors(item))
        return result
    if isinstance(value, (list, tuple)):
        result: list[Any] = []
        for item in value:
            result.extend(_flatten_tensors(item))
        return result
    return []


def _allclose(lhs: Any, rhs: Any, *, torch_module, atol: float = 1e-4, rtol: float = 1e-4) -> bool:
    lhs_tensors = _flatten_tensors(lhs)
    rhs_tensors = _flatten_tensors(rhs)
    if len(lhs_tensors) != len(rhs_tensors):
        return False
    if lhs_tensors:
        return all(torch_module.allclose(a, b, atol=atol, rtol=rtol) for a, b in zip(lhs_tensors, rhs_tensors))
    return lhs == rhs


def _load_candidate_module(path: Path):
    spec = importlib.util.spec_from_file_location("peak_candidate_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load candidate module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _measure_latency(fn, *, torch_module, num_trials: int) -> tuple[float, int]:
    latencies: list[float] = []
    torch_module.cuda.reset_peak_memory_stats()
    for _ in range(max(3, min(num_trials, 10))):
        fn()
    torch_module.cuda.synchronize()
    for _ in range(num_trials):
        start = torch_module.cuda.Event(enable_timing=True)
        end = torch_module.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch_module.cuda.synchronize()
        latencies.append(start.elapsed_time(end))
    return statistics.median(latencies), int(torch_module.cuda.max_memory_allocated())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-path", required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--input-id", type=int, default=0)
    parser.add_argument("--candidate-path", required=True)
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--num-correct-trials", type=int, default=3)
    parser.add_argument("--num-perf-trials", type=int, default=50)
    args = parser.parse_args()

    repo_path = Path(args.repo_path).resolve()
    sys.path.insert(0, str(repo_path.resolve()))

    try:
        import torch
        from tritonbench.operators import load_opbench_by_name
        from tritonbench.utils.parser import get_parser
        from tritonbench.utils.triton_op import BASELINE_BENCHMARKS
    except Exception as exc:  # pragma: no cover - runtime environment dependent
        _to_json_line(
            {
                "ok": False,
                "compiled": False,
                "correctness": False,
                "error_type": "environment_error",
                "error_message": str(exc),
            }
        )
        return

    if not torch.cuda.is_available():
        _to_json_line(
            {
                "ok": False,
                "compiled": False,
                "correctness": False,
                "skipped": True,
                "skip_reason": "No CUDA GPU is available in the current environment.",
                "error_type": "skipped_no_gpu",
                "error_message": "No CUDA GPU is available in the current environment.",
            }
        )
        return

    try:
        parser = get_parser()
        tb_args, extra_args = parser.parse_known_args(
            [
                "--op",
                args.operator,
                "--device",
                "cuda",
                "--precision",
                args.precision,
                "--input-id",
                str(args.input_id),
                "--num-inputs",
                "1",
            ]
        )
        op_cls = load_opbench_by_name(args.operator)
        opbench = op_cls(tb_args=tb_args, extra_args=extra_args)
        baseline_name = BASELINE_BENCHMARKS[args.operator][0]
        input_iter = opbench.get_input_iter()
        for _ in range(args.input_id):
            next(input_iter)
        example_inputs = next(input_iter)
        baseline_builder = getattr(opbench, baseline_name)

        module = _load_candidate_module(Path(args.candidate_path).resolve())
        if not hasattr(module, "run"):
            raise RuntimeError("Candidate module must define run(*inputs).")

        correctness = True
        correctness_inputs = [example_inputs]
        try:
            for _ in range(args.num_correct_trials - 1):
                correctness_inputs.append(next(input_iter))
        except StopIteration:
            pass

        for correctness_input in correctness_inputs:
            current_inputs = _clone_value(correctness_input)
            baseline_output = baseline_builder(*_clone_value(correctness_input))()
            candidate_output = module.run(*current_inputs)
            correctness = correctness and _allclose(candidate_output, baseline_output, torch_module=torch)
            if not correctness:
                break

        def baseline_timed():
            return baseline_builder(*_clone_value(example_inputs))()

        def candidate_timed():
            return module.run(*_clone_value(example_inputs))

        runtime_ms = None
        ref_runtime_ms = None
        speedup = None
        peak_memory_bytes = None
        if correctness:
            ref_runtime_ms, _ = _measure_latency(baseline_timed, torch_module=torch, num_trials=args.num_perf_trials)
            runtime_ms, peak_memory_bytes = _measure_latency(
                candidate_timed,
                torch_module=torch,
                num_trials=args.num_perf_trials,
            )
            if runtime_ms and runtime_ms > 0:
                speedup = ref_runtime_ms / runtime_ms

        _to_json_line(
            {
                "ok": True,
                "compiled": True,
                "correctness": bool(correctness),
                "skipped": False,
                "skip_reason": None,
                "runtime_ms": runtime_ms,
                "ref_runtime_ms": ref_runtime_ms,
                "speedup": speedup,
                "peak_memory_bytes": peak_memory_bytes,
                "metadata": {"baseline_backend": baseline_name},
            }
        )
    except Exception as exc:  # pragma: no cover - runtime environment dependent
        _to_json_line(
            {
                "ok": False,
                "compiled": False,
                "correctness": False,
                "skipped": False,
                "skip_reason": None,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        )


if __name__ == "__main__":
    main()
