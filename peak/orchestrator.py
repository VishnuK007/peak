from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .benchmarks import build_adapter
from .config import StudyConfig, SuiteConfig, VariantConfig
from .openai_api import OpenAIClientConfig, OpenAIResponsesClient
from .prompts import build_generator_prompt, build_optimizer_prompt, build_reflection_prompt
from .retrieval import select_example
from .types import CaseRunResult, EvaluationResult, IterationRecord, TrajectoryResult
from .utils import (
    dump_json,
    ensure_dir,
    extract_first_code_block,
    local_cuda_available,
    sanitize_name,
    stable_error_signature,
    status,
    utc_timestamp,
    write_text,
)


def _variant_field(variant: VariantConfig, name: str, default):
    value = getattr(variant, name)
    return default if value is None else value


def _is_better(candidate: EvaluationResult, current: EvaluationResult | None, metric: str) -> bool:
    if current is None:
        return True
    if candidate.correctness != current.correctness:
        return candidate.correctness and not current.correctness
    if candidate.compiled != current.compiled:
        return candidate.compiled and not current.compiled
    if metric == "speedup":
        left = candidate.speedup if candidate.speedup is not None else float("-inf")
        right = current.speedup if current.speedup is not None else float("-inf")
        return left > right
    left = candidate.runtime_ms if candidate.runtime_ms is not None else float("inf")
    right = current.runtime_ms if current.runtime_ms is not None else float("inf")
    return left < right


def _select_best_records(trajectories: list[TrajectoryResult], metric: str) -> tuple[int | None, int | None]:
    best_eval: EvaluationResult | None = None
    best_ids: tuple[int | None, int | None] = (None, None)
    for trajectory in trajectories:
        for record in trajectory.records:
            if _is_better(record.evaluation, best_eval, metric):
                best_eval = record.evaluation
                best_ids = (trajectory.trajectory_index, record.iteration)
    return best_ids


class PeakStudyRunner:
    def __init__(self, study: StudyConfig):
        self.study = study
        self.client: OpenAIResponsesClient | None = None

    def _get_client(self) -> OpenAIResponsesClient:
        if self.client is None:
            self.client = OpenAIResponsesClient(
                OpenAIClientConfig(
                    api_key_env=self.study.model_defaults.api_key_env,
                    base_url=self.study.model_defaults.base_url,
                    timeout_seconds=self.study.model_defaults.timeout_seconds,
                )
            )
        return self.client

    def run(self) -> dict[str, dict[str, list[CaseRunResult]]]:
        results: dict[str, dict[str, list[CaseRunResult]]] = {}
        run_root = ensure_dir(self.study.output_dir)
        status(f"Ensured run directory exists at {run_root}")
        meta = {
            "study": self.study.name,
            "generated_at_utc": utc_timestamp(),
            "suites": [suite.name for suite in self.study.suites],
            "variants": [variant.name for variant in self.study.variants],
        }
        dump_json(run_root / "study.json", meta)
        status(f"Wrote study metadata to {run_root / 'study.json'}")
        gpu_available, gpu_reason = local_cuda_available()
        if gpu_available:
            status("CUDA GPU detected locally. Benchmark evaluations are enabled.")
        else:
            status(
                "No usable CUDA GPU detected locally. "
                f"The study will be recorded as skipped without any OpenAI API calls. Reason: {gpu_reason}"
            )
            return self._record_gpu_skipped_run(run_root, gpu_reason or "No usable CUDA GPU detected.")

        for suite in self.study.suites:
            status(f"Preparing suite '{suite.name}' from repository {suite.repo_path}")
            adapter = build_adapter(suite)
            results[suite.name] = {}
            cases = adapter.discover_cases()
            status(f"Discovered {len(cases)} case(s) for suite '{suite.name}'")
            for variant in self.study.variants:
                status(
                    f"Starting variant '{variant.name}' on suite '{suite.name}' "
                    f"with model '{variant.model}'"
                )
                variant_results = []
                for case in cases:
                    case_result = self._run_case(adapter, suite, variant, case, run_root)
                    variant_results.append(case_result)
                results[suite.name][variant.name] = variant_results
                status(
                    f"Finished variant '{variant.name}' on suite '{suite.name}'. "
                    f"Processed {len(variant_results)} case(s)"
                )
        return results

    def _run_case(self, adapter, suite: SuiteConfig, variant: VariantConfig, case, run_root: Path) -> CaseRunResult:
        max_iterations = int(_variant_field(variant, "max_iterations", self.study.pipeline_defaults.max_iterations))
        parallel_trajectories = int(
            _variant_field(variant, "parallel_trajectories", self.study.pipeline_defaults.parallel_trajectories)
        )
        max_debug_retries = int(
            _variant_field(variant, "max_debug_retries", self.study.pipeline_defaults.max_debug_retries)
        )
        use_knowledge_injection = bool(
            _variant_field(
                variant,
                "use_knowledge_injection",
                self.study.pipeline_defaults.use_knowledge_injection,
            )
        )
        use_one_shot = bool(_variant_field(variant, "use_one_shot", self.study.pipeline_defaults.use_one_shot))
        use_optimizer = bool(_variant_field(variant, "use_optimizer", self.study.pipeline_defaults.use_optimizer))
        temperature = _variant_field(variant, "temperature", None)
        max_output_tokens = int(
            _variant_field(variant, "max_output_tokens", self.study.model_defaults.max_output_tokens)
        )

        case_root = ensure_dir(
            run_root / suite.name / variant.name / sanitize_name(case.case_id + "_" + case.display_name)
        )
        status(
            f"Running case '{case.display_name}' ({case.case_id}) for variant '{variant.name}'. "
            f"Artifacts: {case_root}"
        )
        trajectories: list[TrajectoryResult] = []

        for trajectory_index in range(parallel_trajectories):
            traj_root = ensure_dir(case_root / f"trajectory_{trajectory_index:02d}")
            status(
                f"Starting trajectory {trajectory_index + 1}/{parallel_trajectories} "
                f"for case '{case.display_name}'. Iteration budget: {max_iterations}"
            )
            records: list[IterationRecord] = []
            last_code: str | None = None
            last_eval: EvaluationResult | None = None
            repeated_errors: dict[str, int] = {}
            correct_history: list[tuple[float | None, str]] = []
            example = select_example(suite.kind, case.reference_source) if use_one_shot else None

            for iteration in range(max_iterations):
                if last_eval is None:
                    action = "generate"
                    system_prompt, user_prompt = build_generator_prompt(
                        case,
                        target_gpu_name=self.study.target_gpu.name,
                        use_knowledge_injection=use_knowledge_injection,
                        example=example,
                    )
                elif not last_eval.correctness:
                    signature = stable_error_signature(last_eval.error_message or last_eval.error_type)
                    repeated_errors[signature] = repeated_errors.get(signature, 0) + 1
                    if repeated_errors[signature] > max_debug_retries:
                        action = "regenerate"
                        system_prompt, user_prompt = build_generator_prompt(
                            case,
                            target_gpu_name=self.study.target_gpu.name,
                            use_knowledge_injection=use_knowledge_injection,
                            example=example,
                        )
                    else:
                        action = "reflect"
                        system_prompt, user_prompt = build_reflection_prompt(
                            case,
                            previous_code=last_code or "",
                            evaluation=last_eval,
                            target_gpu_name=self.study.target_gpu.name,
                            use_knowledge_injection=use_knowledge_injection,
                        )
                elif use_optimizer:
                    action = "optimize"
                    ranked_history = sorted(correct_history, key=lambda item: item[0] or float("-inf"), reverse=True)[:3]
                    system_prompt, user_prompt = build_optimizer_prompt(
                        case,
                        current_code=last_code or "",
                        target_gpu_name=self.study.target_gpu.name,
                        use_knowledge_injection=use_knowledge_injection,
                        ranked_history=ranked_history,
                    )
                else:
                    break

                prompt_path = traj_root / f"iter_{iteration:03d}_{action}_prompt.txt"
                response_path = traj_root / f"iter_{iteration:03d}_{action}_response.json"
                candidate_path = traj_root / f"iter_{iteration:03d}_{action}.py"
                evaluation_path = traj_root / f"iter_{iteration:03d}_{action}_eval.json"

                status(
                    f"[{suite.name} | {variant.name} | {case.display_name} | "
                    f"traj {trajectory_index + 1}/{parallel_trajectories} | iter {iteration + 1}/{max_iterations}] "
                    f"Action: {action}"
                )
                write_text(prompt_path, f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}")
                status(f"Saved prompt to {prompt_path}")
                try:
                    status(
                        f"Calling OpenAI model '{variant.model}'"
                        + (
                            f" with reasoning effort '{variant.reasoning_effort}'"
                            if variant.reasoning_effort
                            else ""
                        )
                    )
                    response = self._get_client().generate(
                        model=variant.model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        reasoning_effort=variant.reasoning_effort,
                        temperature=temperature,
                        max_output_tokens=max_output_tokens,
                    )
                    dump_json(response_path, response)
                    status(f"Saved raw model response to {response_path}")
                    code = extract_first_code_block(self.client.extract_text(response))
                    write_text(candidate_path, code)
                    status(f"Saved candidate kernel/module to {candidate_path}")
                    status(f"Starting benchmark evaluation for {candidate_path.name}")
                    evaluation = adapter.evaluate_candidate(case, candidate_path)
                except Exception as exc:
                    status(
                        f"Iteration failed before benchmark completion with "
                        f"{type(exc).__name__}: {exc}"
                    )
                    response = {"error_type": type(exc).__name__, "error_message": str(exc)}
                    dump_json(response_path, response)
                    code = ""
                    write_text(candidate_path, code)
                    evaluation = EvaluationResult(
                        ok=False,
                        compiled=False,
                        correctness=False,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        raw=response,
                    )
                dump_json(evaluation_path, asdict(evaluation))
                if evaluation.skipped:
                    status(
                        f"Saved evaluation result to {evaluation_path}. "
                        f"Evaluation skipped: {evaluation.skip_reason}"
                    )
                else:
                    status(
                        f"Saved evaluation result to {evaluation_path}. "
                        f"compiled={evaluation.compiled}, correctness={evaluation.correctness}, "
                        f"speedup={evaluation.speedup}, runtime_ms={evaluation.runtime_ms}"
                    )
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
                last_code = code
                last_eval = evaluation
                if evaluation.correctness:
                    correct_history.append((evaluation.speedup, code))
                    status(
                        f"Recorded correct candidate for history. "
                        f"Current correct-candidate count: {len(correct_history)}"
                    )

            selected_iteration = None
            best_eval: EvaluationResult | None = None
            for record in records:
                if _is_better(record.evaluation, best_eval, self.study.pipeline_defaults.selection_metric):
                    best_eval = record.evaluation
                    selected_iteration = record.iteration
            status(
                f"Finished trajectory {trajectory_index + 1}/{parallel_trajectories} for "
                f"case '{case.display_name}'. Selected iteration: {selected_iteration}"
            )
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
        result = CaseRunResult(
            case=case,
            variant_name=variant.name,
            trajectories=trajectories,
            selected_trajectory=selected_trajectory,
            selected_iteration=selected_iteration,
            output_dir=case_root,
        )
        dump_json(case_root / "case_result.json", asdict(result))
        status(
            f"Case '{case.display_name}' complete. Best trajectory={selected_trajectory}, "
            f"best iteration={selected_iteration}. Wrote {case_root / 'case_result.json'}"
        )
        return result

    def _record_gpu_skipped_run(self, run_root: Path, reason: str) -> dict[str, dict[str, list[CaseRunResult]]]:
        results: dict[str, dict[str, list[CaseRunResult]]] = {}
        for suite in self.study.suites:
            status(f"Preparing skipped results for suite '{suite.name}'")
            adapter = build_adapter(suite)
            results[suite.name] = {}
            cases = adapter.discover_cases()
            for variant in self.study.variants:
                variant_results: list[CaseRunResult] = []
                for case in cases:
                    variant_results.append(self._build_skipped_case_result(suite, variant, case, run_root, reason))
                results[suite.name][variant.name] = variant_results
                status(
                    f"Recorded {len(variant_results)} skipped case(s) for variant "
                    f"'{variant.name}' on suite '{suite.name}'"
                )
        return results

    def _build_skipped_case_result(
        self,
        suite: SuiteConfig,
        variant: VariantConfig,
        case,
        run_root: Path,
        reason: str,
    ) -> CaseRunResult:
        case_root = ensure_dir(
            run_root / suite.name / variant.name / sanitize_name(case.case_id + "_" + case.display_name)
        )
        traj_root = ensure_dir(case_root / "trajectory_00")
        prompt_path = traj_root / "iter_000_skipped_no_gpu_prompt.txt"
        response_path = traj_root / "iter_000_skipped_no_gpu_response.json"
        candidate_path = traj_root / "iter_000_skipped_no_gpu.py"
        evaluation_path = traj_root / "iter_000_skipped_no_gpu_eval.json"

        write_text(prompt_path, "Generation skipped because no usable CUDA GPU was detected.")
        dump_json(
            response_path,
            {"skipped": True, "reason": reason, "message": "No OpenAI API call was made."},
        )
        write_text(candidate_path, f"# Skipped: no usable CUDA GPU detected.\n# Reason: {reason}\n")
        evaluation = EvaluationResult(
            ok=False,
            compiled=False,
            correctness=False,
            skipped=True,
            skip_reason=reason,
            error_type="skipped_no_gpu",
            error_message=reason,
            raw={"ok": False, "skipped": True, "skip_reason": reason},
        )
        dump_json(evaluation_path, asdict(evaluation))

        record = IterationRecord(
            iteration=0,
            action="skipped_no_gpu",
            prompt_path=prompt_path,
            response_path=response_path,
            candidate_path=candidate_path,
            evaluation_path=evaluation_path,
            evaluation=evaluation,
        )
        trajectory = TrajectoryResult(
            trajectory_index=0,
            records=[record],
            selected_iteration=0,
        )
        result = CaseRunResult(
            case=case,
            variant_name=variant.name,
            trajectories=[trajectory],
            selected_trajectory=0,
            selected_iteration=0,
            output_dir=case_root,
        )
        dump_json(case_root / "case_result.json", asdict(result))
        return result
