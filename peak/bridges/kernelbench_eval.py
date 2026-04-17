from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _to_json_line(payload: dict) -> None:
    print(json.dumps(payload, sort_keys=True))


def _safe_string(value) -> str:
    return "" if value is None else str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-path", required=True)
    parser.add_argument("--level", required=True, type=int)
    parser.add_argument("--problem-id", required=True, type=int)
    parser.add_argument("--candidate-path", required=True)
    parser.add_argument("--backend", default="triton")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--num-correct-trials", type=int, default=5)
    parser.add_argument("--num-perf-trials", type=int, default=100)
    args = parser.parse_args()

    repo_path = Path(args.repo_path).resolve()
    sys.path.insert(0, str((repo_path / "src").resolve()))

    try:
        import torch
        from kernelbench.dataset import construct_kernelbench_dataset
        from kernelbench.eval import eval_kernel_against_ref, get_torch_dtype_from_string
    except Exception as exc:  # pragma: no cover - runtime environment dependent
        _to_json_line(
            {
                "ok": False,
                "compiled": False,
                "correctness": False,
                "error_type": "environment_error",
                "error_message": _safe_string(exc),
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
        dataset = construct_kernelbench_dataset(level=args.level, source="local")
        problem = dataset.get_problem_by_id(args.problem_id)
        candidate_source = Path(args.candidate_path).read_text(encoding="utf-8")
        device = torch.device("cuda:0")
        torch.cuda.reset_peak_memory_stats(device=device)
        result = eval_kernel_against_ref(
            original_model_src=problem.code,
            custom_model_src=candidate_source,
            num_correct_trials=args.num_correct_trials,
            num_perf_trials=args.num_perf_trials,
            measure_performance=True,
            device=device,
            backend=args.backend,
            precision=get_torch_dtype_from_string(args.precision),
        )
        runtime_ms = result.runtime / 1000.0 if result.runtime and result.runtime > 0 else None
        ref_runtime_ms = result.ref_runtime / 1000.0 if result.ref_runtime and result.ref_runtime > 0 else None
        speedup = None
        if runtime_ms and ref_runtime_ms and runtime_ms > 0:
            speedup = ref_runtime_ms / runtime_ms
        _to_json_line(
            {
                "ok": True,
                "compiled": bool(result.compiled),
                "correctness": bool(result.correctness),
                "skipped": False,
                "skip_reason": None,
                "runtime_ms": runtime_ms,
                "ref_runtime_ms": ref_runtime_ms,
                "speedup": speedup,
                "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device=device)),
                "metadata": {k: _safe_string(v) for k, v in result.metadata.items()},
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
                "error_message": _safe_string(exc),
            }
        )


if __name__ == "__main__":
    main()
