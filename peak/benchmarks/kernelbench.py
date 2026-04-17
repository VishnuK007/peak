from __future__ import annotations

from pathlib import Path
import sys

from ..paths import PROJECT_ROOT
from ..types import BenchmarkCase, EvaluationResult
from ..utils import local_cuda_available, read_text, run_json_command, sanitize_name


class KernelBenchAdapter:
    def __init__(self, suite_config):
        self.suite = suite_config
        self.problem_root = self.suite.repo_path / "KernelBench" / f"level{self.suite.level}"

    def discover_cases(self) -> list[BenchmarkCase]:
        cases: list[BenchmarkCase] = []
        allowed = set(self.suite.problem_ids) if self.suite.problem_ids else None
        for path in sorted(self.problem_root.glob("*.py")):
            try:
                problem_id = int(path.name.split("_", 1)[0])
            except ValueError:
                continue
            if allowed and problem_id not in allowed:
                continue
            source = read_text(path)
            cases.append(
                BenchmarkCase(
                    suite_name=self.suite.name,
                    suite_kind=self.suite.kind,
                    case_id=str(problem_id),
                    display_name=path.stem,
                    source_path=path,
                    reference_source=source,
                    prompt_contract=(
                        "Return a Python module that defines class `ModelNew(nn.Module)`.\n"
                        "The benchmark will compare `ModelNew` against the reference `Model` from the source below.\n"
                        "Preserve exact semantics and target NVIDIA GPUs with Triton."
                    ),
                    metadata={"problem_id": problem_id, "level": self.suite.level},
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
            "peak.bridges.kernelbench_eval",
            "--repo-path",
            str(self.suite.repo_path),
            "--level",
            str(self.suite.level),
            "--problem-id",
            case.case_id,
            "--candidate-path",
            str(candidate_path),
            "--backend",
            self.suite.backend,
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
        return sanitize_name(f"kernelbench_{case.case_id}_{case.display_name}")
