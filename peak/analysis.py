from __future__ import annotations

from dataclasses import dataclass

from .types import CaseRunResult, EvaluationResult


@dataclass(slots=True)
class VariantSummary:
    total_cases: int
    evaluated_cases: int
    skipped_cases: int
    call_accuracy: float
    execution_accuracy: float
    average_speedup: float | None
    average_runtime_ms: float | None
    average_peak_memory_mib: float | None
    fast_p: dict[str, float]


def _selected_evaluation(case_run: CaseRunResult) -> EvaluationResult | None:
    if case_run.selected_trajectory is None or case_run.selected_iteration is None:
        return None
    trajectory = case_run.trajectories[case_run.selected_trajectory]
    for record in trajectory.records:
        if record.iteration == case_run.selected_iteration:
            return record.evaluation
    return None


def summarize_case_runs(case_runs: list[CaseRunResult]) -> VariantSummary:
    selected = [item for item in (_selected_evaluation(case_run) for case_run in case_runs) if item]
    total_cases = len(case_runs)
    skipped_cases = sum(1 for item in selected if item.skipped)
    evaluated = [item for item in selected if not item.skipped]
    evaluated_cases = len(evaluated)
    compiled = sum(1 for item in evaluated if item.compiled)
    correct = sum(1 for item in evaluated if item.correctness)
    speedups = [item.speedup for item in evaluated if item.correctness and item.speedup is not None]
    runtimes = [item.runtime_ms for item in evaluated if item.correctness and item.runtime_ms is not None]
    peaks = [item.peak_memory_bytes / (1024 * 1024) for item in evaluated if item.peak_memory_bytes]

    def fast_p(threshold: float) -> float:
        if evaluated_cases == 0:
            return 0.0
        success = sum(1 for item in evaluated if item.correctness and (item.speedup or 0.0) > threshold)
        return success / evaluated_cases

    return VariantSummary(
        total_cases=total_cases,
        evaluated_cases=evaluated_cases,
        skipped_cases=skipped_cases,
        call_accuracy=(compiled / evaluated_cases) if evaluated_cases else 0.0,
        execution_accuracy=(correct / evaluated_cases) if evaluated_cases else 0.0,
        average_speedup=(sum(speedups) / len(speedups)) if speedups else None,
        average_runtime_ms=(sum(runtimes) / len(runtimes)) if runtimes else None,
        average_peak_memory_mib=(sum(peaks) / len(peaks)) if peaks else None,
        fast_p={"0": fast_p(0), "1": fast_p(1), "2": fast_p(2)},
    )


def render_summary_table(summary_by_variant: dict[str, VariantSummary]) -> str:
    lines = [
        "| Variant | Evaluated | Skipped | Call Acc. | Exec Acc. | Avg Speedup | Avg Runtime (ms) | Avg Peak Mem (MiB) | fast_1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, summary in summary_by_variant.items():
        lines.append(
            "| {name} | {evaluated}/{total} | {skipped} | {call:.2%} | {exec_acc:.2%} | {speedup} | {runtime} | {peak} | {fast1:.2%} |".format(
                name=name,
                evaluated=summary.evaluated_cases,
                total=summary.total_cases,
                skipped=summary.skipped_cases,
                call=summary.call_accuracy,
                exec_acc=summary.execution_accuracy,
                speedup=f"{summary.average_speedup:.3f}" if summary.average_speedup is not None else "n/a",
                runtime=f"{summary.average_runtime_ms:.3f}" if summary.average_runtime_ms is not None else "n/a",
                peak=f"{summary.average_peak_memory_mib:.1f}" if summary.average_peak_memory_mib is not None else "n/a",
                fast1=summary.fast_p["1"],
            )
        )
    return "\n".join(lines)
