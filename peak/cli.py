from __future__ import annotations

import argparse
from dataclasses import asdict

from .analysis import render_summary_table, summarize_case_runs
from .config import load_study_config
from .openai_api import OpenAIClientConfig, OpenAIResponsesClient
from .paths import PROJECT_ROOT
from .orchestrator import PeakStudyRunner
from .reevaluate import PeakStudyReevaluator
from .utils import dump_json, load_dotenv_file, status


def _cmd_run(args) -> None:
    status(f"Loading study config from {args.config}")
    study = load_study_config(args.config)
    status(
        f"Loaded study '{study.name}' with {len(study.suites)} suite(s) and "
        f"{len(study.variants)} variant(s). Output directory: {study.output_dir}"
    )
    status("Initializing OpenAI client and study runner")
    runner = PeakStudyRunner(study)
    status("Starting study execution")
    results = runner.run()
    status("Study execution finished. Building summary reports")

    summary_payload: dict[str, dict[str, dict]] = {}
    for suite_name, variant_map in results.items():
        status(f"Summarizing suite '{suite_name}'")
        summary_payload[suite_name] = {}
        markdown_chunks = [f"## {suite_name}"]
        summary_table_source = {}
        for variant_name, case_runs in variant_map.items():
            summary = summarize_case_runs(case_runs)
            summary_payload[suite_name][variant_name] = asdict(summary)
            summary_table_source[variant_name] = summary
        markdown_chunks.append(render_summary_table(summary_table_source))
        dump_json(study.output_dir / suite_name / "summary.json", summary_payload[suite_name])
        (study.output_dir / suite_name / "summary.md").write_text(
            "\n\n".join(markdown_chunks),
            encoding="utf-8",
        )
        status(
            f"Wrote suite summary files to "
            f"{study.output_dir / suite_name / 'summary.json'} and "
            f"{study.output_dir / suite_name / 'summary.md'}"
        )
    dump_json(study.output_dir / "summary.json", summary_payload)
    status(f"Wrote overall study summary to {study.output_dir / 'summary.json'}")


def _cmd_list_models(args) -> None:
    status(
        f"Querying OpenAI models using base URL {args.base_url} "
        f"and API key env var {args.api_key_env}"
    )
    client = OpenAIResponsesClient(
        OpenAIClientConfig(
            api_key_env=args.api_key_env,
            base_url=args.base_url,
            timeout_seconds=args.timeout_seconds,
        )
    )
    models = client.list_models()
    status(f"Received {len(models)} model id(s)")
    for model in models:
        print(model)


def _cmd_reevaluate(args) -> None:
    status(f"Loading study config from {args.config}")
    study = load_study_config(args.config)
    reevaluator = PeakStudyReevaluator(study)
    run_dir = study.output_dir if args.run_dir is None else args.run_dir
    reevaluator.run(run_root=run_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peak")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run-study", help="Run a PEAK study config.")
    run_parser.add_argument("config")
    run_parser.set_defaults(func=_cmd_run)

    models_parser = subparsers.add_parser("list-models", help="List OpenAI models visible to your API key.")
    models_parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    models_parser.add_argument("--base-url", default="https://api.openai.com/v1")
    models_parser.add_argument("--timeout-seconds", type=int, default=120)
    models_parser.set_defaults(func=_cmd_list_models)

    reevaluate_parser = subparsers.add_parser(
        "reevaluate-study",
        help="Reevaluate existing candidate outputs without regenerating them.",
    )
    reevaluate_parser.add_argument("config")
    reevaluate_parser.add_argument("--run-dir", default=None)
    reevaluate_parser.set_defaults(func=_cmd_reevaluate)
    return parser


def main() -> None:
    loaded_keys = load_dotenv_file(PROJECT_ROOT / ".env")
    if loaded_keys:
        status(
            f"Loaded {len(loaded_keys)} environment variable(s) from "
            f"{PROJECT_ROOT / '.env'}"
        )
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:
        status(f"Command failed with {type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
