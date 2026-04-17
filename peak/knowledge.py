from __future__ import annotations

import tomllib
from pathlib import Path

from .paths import ASSETS_ROOT


GPU_ALIASES = {
    "rtx 3070 laptop gpu": "NVIDIA GeForce RTX 3070 Laptop GPU",
    "geforce rtx 3070 laptop gpu": "NVIDIA GeForce RTX 3070 Laptop GPU",
    "nvidia geforce rtx 3070 laptop gpu": "NVIDIA GeForce RTX 3070 Laptop GPU",
}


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
    canonical_key = GPU_ALIASES.get(key.lower(), key)
    gpu_table = data.get("gpus", {})
    gpu = gpu_table.get(canonical_key)
    if not gpu:
        lower_lookup = {name.lower(): name for name in gpu_table}
        matched_key = lower_lookup.get(key.lower())
        if matched_key:
            canonical_key = matched_key
            gpu = gpu_table.get(matched_key)
    if not gpu:
        return f"Target GPU: {gpu_name}. Optimize for NVIDIA execution with Triton."
    notes = "\n".join(f"- {item}" for item in gpu.get("notes", []))
    return (
        f"Target GPU: {canonical_key}\n"
        f"Architecture: {gpu.get('architecture', 'unknown')}\n"
        f"Prompt notes:\n{notes}"
    )
