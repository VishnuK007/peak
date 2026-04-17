from __future__ import annotations

from .knowledge import load_nvidia_best_practices, render_target_gpu
from .retrieval import ExamplePair
from .types import BenchmarkCase, EvaluationResult
from .utils import read_text


SYSTEM_PROMPT = """You are PEAK, an expert Triton kernel optimization agent for NVIDIA GPUs.

Rules:
- Return a single complete Python module in one fenced Python code block.
- Do not include explanations outside the code block.
- Preserve semantics exactly.
- Prefer Triton kernels over pure PyTorch rewrites when you optimize.
- Avoid placeholder code, TODOs, pseudocode, or omitted functions.
"""


def _example_block(example: ExamplePair | None) -> str:
    if not example:
        return ""
    return (
        "One-shot example:\n\n"
        "Reference implementation:\n"
        f"```python\n{read_text(example.reference_path).strip()}\n```\n\n"
        "Optimized implementation:\n"
        f"```python\n{read_text(example.optimized_path).strip()}\n```"
    )


def build_generator_prompt(
    case: BenchmarkCase,
    *,
    target_gpu_name: str | None,
    use_knowledge_injection: bool,
    example: ExamplePair | None,
) -> tuple[str, str]:
    sections = [
        f"Benchmark suite: {case.suite_name} ({case.suite_kind})",
        f"Case: {case.display_name}",
        case.prompt_contract.strip(),
        "Reference source:\n```python\n" + case.reference_source.strip() + "\n```",
    ]
    if use_knowledge_injection:
        sections.append("NVIDIA Triton guidance:\n" + load_nvidia_best_practices().strip())
        sections.append(render_target_gpu(target_gpu_name))
    if example:
        sections.append(_example_block(example))
    sections.append(
        "Output requirements:\n"
        "- Emit only one Python code block.\n"
        "- The module must satisfy the benchmark contract above.\n"
        "- Keep imports self-contained."
    )
    return SYSTEM_PROMPT, "\n\n".join(section for section in sections if section.strip())


def build_reflection_prompt(
    case: BenchmarkCase,
    *,
    previous_code: str,
    evaluation: EvaluationResult,
    target_gpu_name: str | None,
    use_knowledge_injection: bool,
) -> tuple[str, str]:
    sections = [
        f"Benchmark suite: {case.suite_name} ({case.suite_kind})",
        f"Case: {case.display_name}",
        case.prompt_contract.strip(),
        "Your previous candidate failed.",
        f"Failure type: {evaluation.error_type or 'unknown'}",
        f"Failure details: {evaluation.error_message or evaluation.raw}",
        "Previous candidate:\n```python\n" + previous_code.strip() + "\n```",
        "Return a corrected full module, not a diff.",
    ]
    if use_knowledge_injection:
        sections.append("NVIDIA Triton guidance:\n" + load_nvidia_best_practices().strip())
        sections.append(render_target_gpu(target_gpu_name))
    return SYSTEM_PROMPT, "\n\n".join(section for section in sections if section.strip())


def build_optimizer_prompt(
    case: BenchmarkCase,
    *,
    current_code: str,
    target_gpu_name: str | None,
    use_knowledge_injection: bool,
    ranked_history: list[tuple[float | None, str]],
) -> tuple[str, str]:
    history_lines = []
    for rank, (speedup, code) in enumerate(ranked_history, start=1):
        history_lines.append(
            f"Candidate #{rank}, speedup={speedup if speedup is not None else 'n/a'}:\n```python\n{code.strip()}\n```"
        )
    sections = [
        f"Benchmark suite: {case.suite_name} ({case.suite_kind})",
        f"Case: {case.display_name}",
        case.prompt_contract.strip(),
        "The current candidate is correct. Improve latency and memory behavior without changing semantics.",
        "Current best candidate:\n```python\n" + current_code.strip() + "\n```",
        "Historical correct candidates ranked by speedup:\n" + "\n\n".join(history_lines or ["(none)"]),
        "Return one complete improved module.",
    ]
    if use_knowledge_injection:
        sections.append("NVIDIA Triton guidance:\n" + load_nvidia_best_practices().strip())
        sections.append(render_target_gpu(target_gpu_name))
    return SYSTEM_PROMPT, "\n\n".join(section for section in sections if section.strip())

