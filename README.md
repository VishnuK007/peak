# PEAK

PEAK stands for Producing Efficient AI-centric Kernels. It is a greenfield final-project scaffold for 583: Advanced Compilers that reproduces the GEAK-style agent loop on NVIDIA GPUs, using Triton, TritonBench, KernelBench, and only the OpenAI API.

## What is implemented

- An OpenAI-only multi-turn kernel optimization loop:
  - generator
  - evaluator
  - reflector
  - optimizer
- Benchmark adapters for:
  - KernelBench
  - TritonBench
- GEAK-style study configs for:
  - direct prompting model sweep
  - module ablations
  - sequential scaling
  - parallel scaling
- NVIDIA-focused knowledge injection and one-shot example support
- Default study targeting for `NVIDIA GeForce RTX 3070 Laptop GPU` (`Ampere`)
- Result summaries with call accuracy, execution accuracy, speedup, runtime, peak memory, and `fast_p`

## Project layout

```text
peak/                  Core package
assets/                Knowledge injection, GPU notes, one-shot examples
configs/suites/        Benchmark suite definitions
configs/studies/       GEAK-style experiment matrices
docs/                  Methodology and benchmarking notes
external/              Cloned benchmark repositories
tests/                 Unit tests for config, prompting, and analysis
```

## Setup

1. Use Python 3.11.
2. Export `OPENAI_API_KEY`.
3. Install the upstream benchmark dependencies inside `external/KernelBench` and `external/tritonbench`.
4. Run a study:

```bash
python3.11 -m peak.cli run-study configs/studies/openai_model_sweep.toml
python3.11 -m peak.cli run-study configs/studies/module_ablations.toml
python3.11 -m peak.cli run-study configs/studies/sequential_scaling.toml
python3.11 -m peak.cli run-study configs/studies/parallel_scaling.toml
```

Equivalent package entrypoint:

```bash
python3.11 -m peak run-study configs/studies/openai_model_sweep.toml
```

5. Query live OpenAI model availability if needed:

```bash
python3.11 -m peak.cli list-models
```

## Notes

- The default model sweep now uses `gpt-4.1`, `gpt-5.4-mini`, `gpt-5.4`, and `gpt-5.3-codex`.
- All bundled study configs now target `NVIDIA GeForce RTX 3070 Laptop GPU` by default.
- `run-study` now prints progress immediately: config load, suite discovery, variant start/end, case start/end, iteration action, model call, evaluation, and summary write paths.
- If no CUDA GPU is available in the current environment, PEAK skips benchmark evaluation and records the case as a skipped evaluation instead of trying to run the harness.
- KernelBench evaluation is delegated to its upstream evaluation code through a bridge script.
- TritonBench evaluation uses a PEAK bridge that loads TritonBench operators and compares generated `run(*inputs)` modules against the registered baseline backend.
- Actual benchmark execution still requires a working NVIDIA CUDA environment and the upstream benchmark dependencies.
