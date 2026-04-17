from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib

from .paths import PROJECT_ROOT


@dataclass(slots=True)
class SuiteConfig:
    name: str
    kind: str
    repo_path: Path
    level: int | None = None
    problem_ids: list[int] = field(default_factory=list)
    operators: list[str] = field(default_factory=list)
    input_id: int = 0
    backend: str = "triton"
    precision: str = "fp32"
    num_correct_trials: int = 5
    num_perf_trials: int = 100


@dataclass(slots=True)
class TargetGPUConfig:
    name: str = "NVIDIA GeForce RTX 3070 Laptop GPU"
    architecture: str | None = "Ampere"


@dataclass(slots=True)
class ModelDefaults:
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str = "https://api.openai.com/v1"
    max_output_tokens: int = 16384
    timeout_seconds: int = 600


@dataclass(slots=True)
class PipelineDefaults:
    max_iterations: int = 6
    parallel_trajectories: int = 1
    max_debug_retries: int = 2
    use_knowledge_injection: bool = True
    use_one_shot: bool = True
    use_optimizer: bool = True
    selection_metric: str = "speedup"


@dataclass(slots=True)
class VariantConfig:
    name: str
    model: str
    description: str = ""
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_output_tokens: int | None = None
    max_iterations: int | None = None
    parallel_trajectories: int | None = None
    max_debug_retries: int | None = None
    use_knowledge_injection: bool | None = None
    use_one_shot: bool | None = None
    use_optimizer: bool | None = None


@dataclass(slots=True)
class StudyConfig:
    name: str
    output_dir: Path
    suites: list[SuiteConfig]
    target_gpu: TargetGPUConfig
    model_defaults: ModelDefaults
    pipeline_defaults: PipelineDefaults
    variants: list[VariantConfig]


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_toml(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_suite_config(path: Path) -> SuiteConfig:
    data = load_toml(path)["suite"]
    return SuiteConfig(
        name=data["name"],
        kind=data["kind"],
        repo_path=_resolve_path(data["repo_path"]),
        level=data.get("level"),
        problem_ids=list(data.get("problem_ids", [])),
        operators=list(data.get("operators", [])),
        input_id=int(data.get("input_id", 0)),
        backend=data.get("backend", "triton"),
        precision=data.get("precision", "fp32"),
        num_correct_trials=int(data.get("num_correct_trials", 5)),
        num_perf_trials=int(data.get("num_perf_trials", 100)),
    )


def load_study_config(path: str | Path) -> StudyConfig:
    path = _resolve_path(path)
    raw = load_toml(path)
    study = raw["study"]
    target_gpu_raw = raw.get("target_gpu", {})
    model_defaults_raw = raw.get("model_defaults", {})
    pipeline_defaults_raw = raw.get("pipeline_defaults", {})

    suites = [load_suite_config(_resolve_path(p)) for p in study["suite_paths"]]
    variants = [
        VariantConfig(
            name=item["name"],
            model=item["model"],
            description=item.get("description", ""),
            reasoning_effort=item.get("reasoning_effort"),
            temperature=item.get("temperature"),
            max_output_tokens=item.get("max_output_tokens"),
            max_iterations=item.get("max_iterations"),
            parallel_trajectories=item.get("parallel_trajectories"),
            max_debug_retries=item.get("max_debug_retries"),
            use_knowledge_injection=item.get("use_knowledge_injection"),
            use_one_shot=item.get("use_one_shot"),
            use_optimizer=item.get("use_optimizer"),
        )
        for item in raw.get("variants", [])
    ]

    return StudyConfig(
        name=study["name"],
        output_dir=_resolve_path(study.get("output_dir", f"runs/{study['name']}")),
        suites=suites,
        target_gpu=TargetGPUConfig(
            name=target_gpu_raw.get("name", "NVIDIA GeForce RTX 3070 Laptop GPU"),
            architecture=target_gpu_raw.get("architecture", "Ampere"),
        ),
        model_defaults=ModelDefaults(
            api_key_env=model_defaults_raw.get("api_key_env", "OPENAI_API_KEY"),
            base_url=model_defaults_raw.get("base_url", "https://api.openai.com/v1"),
            max_output_tokens=int(model_defaults_raw.get("max_output_tokens", 16384)),
            timeout_seconds=int(model_defaults_raw.get("timeout_seconds", 600)),
        ),
        pipeline_defaults=PipelineDefaults(
            max_iterations=int(pipeline_defaults_raw.get("max_iterations", 6)),
            parallel_trajectories=int(pipeline_defaults_raw.get("parallel_trajectories", 1)),
            max_debug_retries=int(pipeline_defaults_raw.get("max_debug_retries", 2)),
            use_knowledge_injection=bool(pipeline_defaults_raw.get("use_knowledge_injection", True)),
            use_one_shot=bool(pipeline_defaults_raw.get("use_one_shot", True)),
            use_optimizer=bool(pipeline_defaults_raw.get("use_optimizer", True)),
            selection_metric=pipeline_defaults_raw.get("selection_metric", "speedup"),
        ),
        variants=variants,
    )
