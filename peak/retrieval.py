from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .paths import ASSETS_ROOT, PROJECT_ROOT


@dataclass(slots=True)
class ExamplePair:
    name: str
    reference_path: Path
    optimized_path: Path
    tags: tuple[str, ...]


def _score(query: str, example: ExamplePair) -> int:
    lowered = query.lower()
    return sum(1 for tag in example.tags if tag.lower() in lowered)


def _kernelbench_examples() -> list[ExamplePair]:
    return [
        ExamplePair(
            name="kernelbench_add_triton",
            reference_path=PROJECT_ROOT / "external" / "KernelBench" / "src" / "kernelbench" / "prompts" / "model_ex_add.py",
            optimized_path=PROJECT_ROOT / "external" / "KernelBench" / "src" / "kernelbench" / "prompts" / "model_new_ex_add_triton.py",
            tags=("add", "pointwise", "elementwise"),
        )
    ]


def _tritonbench_examples() -> list[ExamplePair]:
    root = ASSETS_ROOT / "examples" / "tritonbench"
    return [
        ExamplePair(
            name="tritonbench_vector_add",
            reference_path=root / "vector_add_reference.py",
            optimized_path=root / "vector_add_optimized.py",
            tags=("add", "pointwise", "elementwise", "vector"),
        )
    ]


def select_example(suite_kind: str, reference_source: str) -> ExamplePair | None:
    bank = _kernelbench_examples() if suite_kind == "kernelbench" else _tritonbench_examples()
    if not bank:
        return None
    ranked = sorted(bank, key=lambda item: _score(reference_source, item), reverse=True)
    return ranked[0]

