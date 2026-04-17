from __future__ import annotations

import unittest

from peak.config import load_study_config


class ConfigTests(unittest.TestCase):
    def test_load_study(self) -> None:
        study = load_study_config("configs/studies/openai_model_sweep.toml")
        self.assertEqual(study.name, "openai_model_sweep")
        self.assertEqual(len(study.suites), 2)
        self.assertEqual(study.variants[0].model, "gpt-4.1")


if __name__ == "__main__":
    unittest.main()

