from __future__ import annotations

import unittest
from pathlib import Path

from peak.prompts import build_generator_prompt
from peak.types import BenchmarkCase


class PromptTests(unittest.TestCase):
    def test_generator_prompt_sections(self) -> None:
        case = BenchmarkCase(
            suite_name="demo",
            suite_kind="kernelbench",
            case_id="1",
            display_name="demo_case",
            source_path=Path("demo.py"),
            reference_source="class Model: pass",
            prompt_contract="Return ModelNew.",
        )
        _, user = build_generator_prompt(
            case,
            target_gpu_name="NVIDIA GeForce RTX 3070 Laptop GPU",
            use_knowledge_injection=True,
            example=None,
        )
        self.assertIn("Return ModelNew.", user)
        self.assertIn("Target GPU: NVIDIA GeForce RTX 3070 Laptop GPU", user)
        self.assertIn("Architecture: Ampere", user)
        self.assertIn("NVIDIA Triton guidance", user)


if __name__ == "__main__":
    unittest.main()
