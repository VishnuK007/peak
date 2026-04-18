from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class IterationSummary:
    iteration: int
    evaluated_records: int
    skipped_records: int
    call_accuracy: float
    execution_accuracy: float
    average_speedup: float | None


@dataclass(slots=True)
class FinalSummary:
    total_cases: int
    evaluated_cases: int
    skipped_cases: int
    call_accuracy: float
    execution_accuracy: float
    average_speedup: float | None


def status(message: str) -> None:
    print(f"[summarize_iteration_results] {message}", flush=True)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def format_percent(value: float) -> str:
    return f"{value:.2%}"


def format_speedup(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "n/a"


def _variant_dirs(suite_dir: Path) -> list[Path]:
    result: list[Path] = []
    for child in sorted(suite_dir.iterdir()):
        if not child.is_dir():
            continue
        if any(grandchild.is_dir() and (grandchild / "case_result.json").exists() for grandchild in child.iterdir()):
            result.append(child)
    return result


def _case_result_paths(variant_dir: Path) -> list[Path]:
    return sorted(path for path in variant_dir.glob("*/case_result.json") if path.is_file())


def _selected_trajectory(case_result: dict[str, Any]) -> dict[str, Any] | None:
    trajectories = case_result.get("trajectories", [])
    selected_index = case_result.get("selected_trajectory")
    if isinstance(selected_index, int) and 0 <= selected_index < len(trajectories):
        return trajectories[selected_index]
    if len(trajectories) == 1:
        return trajectories[0]
    return None


def _selected_records(case_result: dict[str, Any]) -> list[dict[str, Any]]:
    trajectory = _selected_trajectory(case_result)
    if trajectory is None:
        return []
    records = trajectory.get("records", [])
    return sorted(records, key=lambda item: int(item.get("iteration", 0)))


def _selected_evaluation(case_result: dict[str, Any]) -> dict[str, Any] | None:
    selected_iteration = case_result.get("selected_iteration")
    for record in _selected_records(case_result):
        if record.get("iteration") == selected_iteration:
            return record.get("evaluation")
    return None


def summarize_iterations(case_results: list[dict[str, Any]]) -> list[IterationSummary]:
    buckets: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "evaluated": 0,
            "skipped": 0,
            "compiled": 0,
            "correct": 0,
            "speedups": [],
        }
    )

    for case_result in case_results:
        for record in _selected_records(case_result):
            iteration = int(record.get("iteration", 0))
            evaluation = record.get("evaluation", {})
            bucket = buckets[iteration]
            if evaluation.get("skipped"):
                bucket["skipped"] += 1
                continue
            bucket["evaluated"] += 1
            bucket["compiled"] += int(bool(evaluation.get("compiled", False)))
            bucket["correct"] += int(bool(evaluation.get("correctness", False)))
            speedup = evaluation.get("speedup")
            if evaluation.get("correctness") and speedup is not None:
                bucket["speedups"].append(float(speedup))

    summaries: list[IterationSummary] = []
    for iteration in sorted(buckets):
        bucket = buckets[iteration]
        evaluated = int(bucket["evaluated"])
        speedups = bucket["speedups"]
        summaries.append(
            IterationSummary(
                iteration=iteration,
                evaluated_records=evaluated,
                skipped_records=int(bucket["skipped"]),
                call_accuracy=(bucket["compiled"] / evaluated) if evaluated else 0.0,
                execution_accuracy=(bucket["correct"] / evaluated) if evaluated else 0.0,
                average_speedup=(sum(speedups) / len(speedups)) if speedups else None,
            )
        )
    return summaries


def summarize_final(case_results: list[dict[str, Any]]) -> FinalSummary:
    selected = [evaluation for evaluation in (_selected_evaluation(case_result) for case_result in case_results) if evaluation]
    total_cases = len(case_results)
    skipped_cases = sum(1 for evaluation in selected if evaluation.get("skipped"))
    evaluated = [evaluation for evaluation in selected if not evaluation.get("skipped")]
    evaluated_cases = len(evaluated)
    compiled = sum(1 for evaluation in evaluated if evaluation.get("compiled"))
    correct = sum(1 for evaluation in evaluated if evaluation.get("correctness"))
    speedups = [
        float(evaluation["speedup"])
        for evaluation in evaluated
        if evaluation.get("correctness") and evaluation.get("speedup") is not None
    ]
    return FinalSummary(
        total_cases=total_cases,
        evaluated_cases=evaluated_cases,
        skipped_cases=skipped_cases,
        call_accuracy=(compiled / evaluated_cases) if evaluated_cases else 0.0,
        execution_accuracy=(correct / evaluated_cases) if evaluated_cases else 0.0,
        average_speedup=(sum(speedups) / len(speedups)) if speedups else None,
    )


def render_final_table(variants: dict[str, FinalSummary]) -> str:
    lines = [
        "| Variant | Evaluated | Skipped | Call Accuracy | Execution Accuracy | Avg Speedup |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant_name, summary in variants.items():
        lines.append(
            "| {variant} | {evaluated}/{total} | {skipped} | {call} | {exec_acc} | {speedup} |".format(
                variant=variant_name,
                evaluated=summary.evaluated_cases,
                total=summary.total_cases,
                skipped=summary.skipped_cases,
                call=format_percent(summary.call_accuracy),
                exec_acc=format_percent(summary.execution_accuracy),
                speedup=format_speedup(summary.average_speedup),
            )
        )
    return "\n".join(lines)


def render_iteration_table(rows: list[IterationSummary]) -> str:
    lines = [
        "| Iteration | Evaluated | Skipped | Call Accuracy | Execution Accuracy | Avg Speedup |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| {iteration} | {evaluated} | {skipped} | {call} | {exec_acc} | {speedup} |".format(
                iteration=row.iteration,
                evaluated=row.evaluated_records,
                skipped=row.skipped_records,
                call=format_percent(row.call_accuracy),
                exec_acc=format_percent(row.execution_accuracy),
                speedup=format_speedup(row.average_speedup),
            )
        )
    return "\n".join(lines)


def build_suite_payload(suite_dir: Path) -> dict[str, Any]:
    variant_payloads: dict[str, Any] = {}
    final_summaries: dict[str, FinalSummary] = {}

    for variant_dir in _variant_dirs(suite_dir):
        case_result_paths = _case_result_paths(variant_dir)
        if not case_result_paths:
            continue
        case_results = [read_json(path) for path in case_result_paths]
        iteration_rows = summarize_iterations(case_results)
        final_summary = summarize_final(case_results)
        final_summaries[variant_dir.name] = final_summary
        variant_payloads[variant_dir.name] = {
            "final_summary": asdict(final_summary),
            "iteration_rows": [asdict(row) for row in iteration_rows],
        }

    return {
        "suite_name": suite_dir.name,
        "variants": variant_payloads,
        "final_summaries": {name: asdict(summary) for name, summary in final_summaries.items()},
    }


def build_combined_payload(case_results_by_variant: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    variant_payloads: dict[str, Any] = {}
    final_summaries: dict[str, FinalSummary] = {}

    for variant_name, case_results in sorted(case_results_by_variant.items()):
        iteration_rows = summarize_iterations(case_results)
        final_summary = summarize_final(case_results)
        final_summaries[variant_name] = final_summary
        variant_payloads[variant_name] = {
            "final_summary": asdict(final_summary),
            "iteration_rows": [asdict(row) for row in iteration_rows],
        }

    return {
        "variants": variant_payloads,
        "final_summaries": {name: asdict(summary) for name, summary in final_summaries.items()},
    }


def render_suite_markdown(payload: dict[str, Any]) -> str:
    lines = [f"# {payload['suite_name']}", ""]
    final_summaries = {
        name: FinalSummary(**summary)
        for name, summary in payload.get("final_summaries", {}).items()
    }
    if final_summaries:
        lines.extend(["## Final Selected Summary", "", render_final_table(final_summaries), ""])

    for variant_name, variant_payload in payload.get("variants", {}).items():
        iteration_rows = [IterationSummary(**row) for row in variant_payload.get("iteration_rows", [])]
        lines.extend([f"## {variant_name}", "", render_iteration_table(iteration_rows), ""])
    return "\n".join(lines).rstrip() + "\n"


def render_combined_markdown_section(payload: dict[str, Any], *, heading_level: str) -> list[str]:
    lines: list[str] = [f"{heading_level} Final Selected Summary", ""]
    final_summaries = {
        name: FinalSummary(**summary)
        for name, summary in payload.get("final_summaries", {}).items()
    }
    if final_summaries:
        lines.extend([render_final_table(final_summaries), ""])
    for variant_name, variant_payload in payload.get("variants", {}).items():
        iteration_rows = [IterationSummary(**row) for row in variant_payload.get("iteration_rows", [])]
        lines.extend([f"{heading_level} {variant_name}", "", render_iteration_table(iteration_rows), ""])
    return lines


def render_study_markdown(
    study_name: str,
    suite_payloads: dict[str, dict[str, Any]],
    combined_payload: dict[str, Any],
) -> str:
    lines = [f"# {study_name}", ""]
    lines.extend(["## Combined Across All Suites", ""])
    lines.extend(render_combined_markdown_section(combined_payload, heading_level="###"))
    for suite_name, payload in suite_payloads.items():
        lines.extend([f"## {suite_name}", ""])
        final_summaries = {
            name: FinalSummary(**summary)
            for name, summary in payload.get("final_summaries", {}).items()
        }
        if final_summaries:
            lines.extend(["### Final Selected Summary", "", render_final_table(final_summaries), ""])
        for variant_name, variant_payload in payload.get("variants", {}).items():
            iteration_rows = [IterationSummary(**row) for row in variant_payload.get("iteration_rows", [])]
            lines.extend([f"### {variant_name}", "", render_iteration_table(iteration_rows), ""])
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize PEAK results by iteration for each suite.")
    parser.add_argument("study_dir", nargs="?", default="full_peak_results/module_ablations")
    parser.add_argument(
        "--output-name",
        default="iteration_summary",
        help="Base filename for generated summary artifacts.",
    )
    args = parser.parse_args()

    study_dir = Path(args.study_dir).resolve()
    if not study_dir.exists():
        raise SystemExit(f"Study directory does not exist: {study_dir}")

    suite_dirs = sorted(path for path in study_dir.iterdir() if path.is_dir() and (path / "summary.json").exists())
    if not suite_dirs:
        raise SystemExit(f"No suite directories with summary.json found under {study_dir}")

    suite_payloads: dict[str, dict[str, Any]] = {}
    combined_case_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for suite_dir in suite_dirs:
        status(f"Summarizing suite {suite_dir.name}")
        payload = build_suite_payload(suite_dir)
        suite_payloads[suite_dir.name] = payload
        for variant_dir in _variant_dirs(suite_dir):
            case_result_paths = _case_result_paths(variant_dir)
            if not case_result_paths:
                continue
            combined_case_results[variant_dir.name].extend(read_json(path) for path in case_result_paths)
        suite_json_path = suite_dir / f"{args.output_name}.json"
        suite_md_path = suite_dir / f"{args.output_name}.md"
        write_json(suite_json_path, payload)
        suite_md_path.write_text(render_suite_markdown(payload), encoding="utf-8")
        status(f"Wrote {suite_json_path}")
        status(f"Wrote {suite_md_path}")

    combined_payload = build_combined_payload(dict(combined_case_results))
    study_payload = {"study_name": study_dir.name, "combined": combined_payload, "suites": suite_payloads}
    study_json_path = study_dir / f"{args.output_name}.json"
    study_md_path = study_dir / f"{args.output_name}.md"
    write_json(study_json_path, study_payload)
    study_md_path.write_text(render_study_markdown(study_dir.name, suite_payloads, combined_payload), encoding="utf-8")
    status(f"Wrote {study_json_path}")
    status(f"Wrote {study_md_path}")


if __name__ == "__main__":
    main()
