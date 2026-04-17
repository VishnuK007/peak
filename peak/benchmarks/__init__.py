from __future__ import annotations

from .kernelbench import KernelBenchAdapter
from .tritonbench import TritonBenchAdapter


def build_adapter(suite_config):
    if suite_config.kind == "kernelbench":
        return KernelBenchAdapter(suite_config)
    if suite_config.kind == "tritonbench":
        return TritonBenchAdapter(suite_config)
    raise ValueError(f"Unsupported benchmark kind: {suite_config.kind}")

