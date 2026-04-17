from __future__ import annotations

import unittest
from pathlib import Path

from peak.analysis import summarize_case_runs
from peak.types import BenchmarkCase, CaseRunResult, EvaluationResult, IterationRecord, TrajectoryResult


class AnalysisTests(unittest.TestCase):
    def test_summary(self) -> None:
        case = BenchmarkCase(
            suite_name="demo",
            suite_kind="kernelbench",
            case_id="1",
            display_name="demo_case",
            source_path=Path("demo.py"),
            reference_source="pass",
            prompt_contract="pass",
        )
        evaluation = EvaluationResult(
            ok=True,
            compiled=True,
            correctness=True,
            runtime_ms=1.0,
            ref_runtime_ms=2.0,
            speedup=2.0,
            peak_memory_bytes=1024 * 1024,
        )
        record = IterationRecord(
            iteration=0,
            action="generate",
            prompt_path=Path("prompt.txt"),
            response_path=Path("response.json"),
            candidate_path=Path("candidate.py"),
            evaluation_path=Path("eval.json"),
            evaluation=evaluation,
        )
        case_run = CaseRunResult(
            case=case,
            variant_name="full_peak",
            trajectories=[TrajectoryResult(trajectory_index=0, records=[record], selected_iteration=0)],
            selected_trajectory=0,
            selected_iteration=0,
            output_dir=Path("run"),
        )
        summary = summarize_case_runs([case_run])
        self.assertAlmostEqual(summary.call_accuracy, 1.0)
        self.assertAlmostEqual(summary.execution_accuracy, 1.0)
        self.assertAlmostEqual(summary.average_speedup or 0.0, 2.0)


if __name__ == "__main__":
    unittest.main()

