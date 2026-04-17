from __future__ import annotations

import argparse
from dataclasses import asdict

from .analysis import render_summary_table, summarize_case_runs
from .config import load_study_config
from .openai_api import OpenAIClientConfig, OpenAIResponsesClient
from .orchestrator import PeakStudyRunner
from .utils import dump_json


def _cmd_run(args) -> None:
    study = load_study_config(args.config)
    runner = PeakStudyRunner(study)
    results = runner.run()

    summary_payload: dict[str, dict[str, dict]] = {}
    for suite_name, variant_map in results.items():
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
    dump_json(study.output_dir / "summary.json", summary_payload)


def _cmd_list_models(args) -> None:
    client = OpenAIResponsesClient(
        OpenAIClientConfig(
            api_key_env=args.api_key_env,
            base_url=args.base_url,
            timeout_seconds=args.timeout_seconds,
        )
    )
    for model in client.list_models():
        print(model)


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
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

