from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class BenchmarkCase:
    suite_name: str
    suite_kind: str
    case_id: str
    display_name: str
    source_path: Path
    reference_source: str
    prompt_contract: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvaluationResult:
    ok: bool
    compiled: bool
    correctness: bool
    skipped: bool = False
    skip_reason: str | None = None
    runtime_ms: float | None = None
    ref_runtime_ms: float | None = None
    speedup: float | None = None
    peak_memory_bytes: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IterationRecord:
    iteration: int
    action: str
    prompt_path: Path
    response_path: Path
    candidate_path: Path
    evaluation_path: Path
    evaluation: EvaluationResult


@dataclass(slots=True)
class TrajectoryResult:
    trajectory_index: int
    records: list[IterationRecord]
    selected_iteration: int | None


@dataclass(slots=True)
class CaseRunResult:
    case: BenchmarkCase
    variant_name: str
    trajectories: list[TrajectoryResult]
    selected_trajectory: int | None
    selected_iteration: int | None
    output_dir: Path
