from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .analysis import render_summary_table, summarize_case_runs
from .benchmarks import build_adapter
from .config import StudyConfig
from .orchestrator import _is_better, _select_best_records
from .types import CaseRunResult, IterationRecord, TrajectoryResult
from .utils import dump_json, sanitize_name, status


class PeakStudyReevaluator:
    def __init__(self, study: StudyConfig):
        self.study = study

    def run(self, run_root: Path | None = None) -> dict[str, dict[str, list[CaseRunResult]]]:
        run_root = (run_root or self.study.output_dir).resolve()
        status(f"Reevaluating existing study outputs under {run_root}")
        results: dict[str, dict[str, list[CaseRunResult]]] = {}
        for suite in self.study.suites:
            adapter = build_adapter(suite)
            cases = adapter.discover_cases()
            case_map = {self._case_dir_name(case): case for case in cases}
            suite_root = run_root / suite.name
            results[suite.name] = {}
            status(f"Scanning suite '{suite.name}' in {suite_root}")

            for variant in self.study.variants:
                variant_root = suite_root / variant.name
                variant_results: list[CaseRunResult] = []
                status(f"Reevaluating variant '{variant.name}' in {variant_root}")
                for case_dir in sorted(path for path in variant_root.iterdir() if path.is_dir()) if variant_root.exists() else []:
                    case = case_map.get(case_dir.name)
                    if case is None:
                        status(f"Skipping unknown case directory {case_dir}")
                        continue
                    case_result = self._reevaluate_case(adapter, case, variant.name, case_dir)
                    variant_results.append(case_result)
                results[suite.name][variant.name] = variant_results
                self._write_variant_summary(run_root, suite.name, variant.name, variant_results)
        self._write_study_summary(run_root, results)
        return results

    @staticmethod
    def _case_dir_name(case) -> str:
        return sanitize_name(f"{case.case_id}_{case.display_name}")

    def _reevaluate_case(self, adapter, case, variant_name: str, case_root: Path) -> CaseRunResult:
        status(f"Reevaluating case '{case.display_name}' from {case_root}")
        trajectories: list[TrajectoryResult] = []
        for traj_root in sorted(path for path in case_root.iterdir() if path.is_dir() and path.name.startswith("trajectory_")):
            records: list[IterationRecord] = []
            for candidate_path in sorted(traj_root.glob("iter_*.py")):
                if candidate_path.name.endswith("_eval.py"):
                    continue
                stem = candidate_path.stem
                parts = stem.split("_", 2)
                if len(parts) < 3:
                    continue
                iteration = int(parts[1])
                action = parts[2]
                prompt_path = traj_root / f"{stem}_prompt.txt"
                response_path = traj_root / f"{stem}_response.json"
                evaluation_path = traj_root / f"{stem}_eval.json"
                status(f"Running evaluation for {candidate_path}")
                evaluation = adapter.evaluate_candidate(case, candidate_path)
                dump_json(evaluation_path, asdict(evaluation))
                records.append(
                    IterationRecord(
                        iteration=iteration,
                        action=action,
                        prompt_path=prompt_path,
                        response_path=response_path,
                        candidate_path=candidate_path,
                        evaluation_path=evaluation_path,
                        evaluation=evaluation,
                    )
                )
            records.sort(key=lambda item: item.iteration)
            selected_iteration = None
            best_eval = None
            for record in records:
                if _is_better(record.evaluation, best_eval, self.study.pipeline_defaults.selection_metric):
                    best_eval = record.evaluation
                    selected_iteration = record.iteration
            trajectory_index = int(traj_root.name.split("_")[-1])
            trajectories.append(
                TrajectoryResult(
                    trajectory_index=trajectory_index,
                    records=records,
                    selected_iteration=selected_iteration,
                )
            )

        selected_trajectory, selected_iteration = _select_best_records(
            trajectories,
            self.study.pipeline_defaults.selection_metric,
        )
        case_result = CaseRunResult(
            case=case,
            variant_name=variant_name,
            trajectories=trajectories,
            selected_trajectory=selected_trajectory,
            selected_iteration=selected_iteration,
            output_dir=case_root,
        )
        dump_json(case_root / "case_result.json", asdict(case_result))
        return case_result

    def _write_variant_summary(self, run_root: Path, suite_name: str, variant_name: str, case_runs: list[CaseRunResult]) -> None:
        suite_root = run_root / suite_name
        suite_summary_path = suite_root / "summary.json"
        current = {}
        if suite_summary_path.exists():
            current = suite_summary_path.read_text(encoding="utf-8")
            import json
            current = json.loads(current)
        summary = summarize_case_runs(case_runs)
        current[variant_name] = asdict(summary)
        dump_json(suite_summary_path, current)

        markdown_path = suite_root / "summary.md"
        markdown_data = {}
        for name, payload in current.items():
            from .analysis import VariantSummary

            markdown_data[name] = VariantSummary(**payload)
        markdown_path.write_text(
            "\n\n".join([f"## {suite_name}", render_summary_table(markdown_data)]),
            encoding="utf-8",
        )

    def _write_study_summary(self, run_root: Path, results: dict[str, dict[str, list[CaseRunResult]]]) -> None:
        payload: dict[str, dict[str, dict]] = {}
        for suite_name, variant_map in results.items():
            payload[suite_name] = {}
            for variant_name, case_runs in variant_map.items():
                payload[suite_name][variant_name] = asdict(summarize_case_runs(case_runs))
        dump_json(run_root / "summary.json", payload)
        status(f"Updated overall reevaluated summary at {run_root / 'summary.json'}")
