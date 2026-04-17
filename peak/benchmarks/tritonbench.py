from __future__ import annotations

from pathlib import Path
import sys

from ..paths import PROJECT_ROOT
from ..types import BenchmarkCase, EvaluationResult
from ..utils import local_cuda_available, read_text, run_json_command, sanitize_name


class TritonBenchAdapter:
    def __init__(self, suite_config):
        self.suite = suite_config
        self.operators_root = self.suite.repo_path / "tritonbench" / "operators"

    def discover_cases(self) -> list[BenchmarkCase]:
        cases: list[BenchmarkCase] = []
        for operator in self.suite.operators:
            source_path = self.operators_root / operator / "operator.py"
            if not source_path.exists():
                continue
            source = read_text(source_path)
            case_id = f"{operator}@{self.suite.input_id}"
            cases.append(
                BenchmarkCase(
                    suite_name=self.suite.name,
                    suite_kind=self.suite.kind,
                    case_id=case_id,
                    display_name=operator,
                    source_path=source_path,
                    reference_source=source,
                    prompt_contract=(
                        "Return a Python module that defines `run(*inputs)`.\n"
                        "The benchmark will load one TritonBench input sample and call `run(*inputs)`.\n"
                        "The result must match the TritonBench baseline backend for the same operator.\n"
                        "Target NVIDIA GPUs with Triton."
                    ),
                    metadata={"operator": operator, "input_id": self.suite.input_id},
                )
            )
        return cases

    def evaluate_candidate(self, case: BenchmarkCase, candidate_path: Path) -> EvaluationResult:
        gpu_available, reason = local_cuda_available()
        if not gpu_available:
            return EvaluationResult(
                ok=False,
                compiled=False,
                correctness=False,
                skipped=True,
                skip_reason=reason,
                error_type="skipped_no_gpu",
                error_message=reason,
                raw={"ok": False, "skipped": True, "skip_reason": reason},
            )
        command = [
            sys.executable,
            "-m",
            "peak.bridges.tritonbench_eval",
            "--repo-path",
            str(self.suite.repo_path),
            "--operator",
            case.metadata["operator"],
            "--input-id",
            str(case.metadata["input_id"]),
            "--candidate-path",
            str(candidate_path),
            "--precision",
            self.suite.precision,
            "--num-correct-trials",
            str(self.suite.num_correct_trials),
            "--num-perf-trials",
            str(self.suite.num_perf_trials),
        ]
        payload = run_json_command(command, cwd=PROJECT_ROOT)
        return EvaluationResult(
            ok=bool(payload.get("ok", False)),
            compiled=bool(payload.get("compiled", False)),
            correctness=bool(payload.get("correctness", False)),
            skipped=bool(payload.get("skipped", False)),
            skip_reason=payload.get("skip_reason"),
            runtime_ms=payload.get("runtime_ms"),
            ref_runtime_ms=payload.get("ref_runtime_ms"),
            speedup=payload.get("speedup"),
            peak_memory_bytes=payload.get("peak_memory_bytes"),
            error_type=payload.get("error_type"),
            error_message=payload.get("error_message"),
            raw=payload,
        )

    @staticmethod
    def case_slug(case: BenchmarkCase) -> str:
        return sanitize_name(f"tritonbench_{case.display_name}_{case.metadata['input_id']}")
