from __future__ import annotations

import tomllib
from pathlib import Path

from .paths import ASSETS_ROOT


def load_nvidia_best_practices() -> str:
    path = ASSETS_ROOT / "knowledge" / "nvidia_triton_best_practices.md"
    return path.read_text(encoding="utf-8")


def render_target_gpu(gpu_name: str | None) -> str:
    if not gpu_name:
        return ""
    path = ASSETS_ROOT / "hardware" / "nvidia_gpus.toml"
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    key = gpu_name.strip()
    gpu = data.get("gpus", {}).get(key)
    if not gpu:
        return f"Target GPU: {gpu_name}. Optimize for NVIDIA execution with Triton."
    notes = "\n".join(f"- {item}" for item in gpu.get("notes", []))
    return (
        f"Target GPU: {key}\n"
        f"Architecture: {gpu.get('architecture', 'unknown')}\n"
        f"Prompt notes:\n{notes}"
    )

