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

### Reproducible Venv

1. Use Python 3.11.
2. Create the project virtual environment with the checked-in bootstrap:

```bash
python3.11 scripts/setup_venv.py
```

3. Activate it:

```bash
source .venv/bin/activate
```

4. Create your local env file:

```bash
cp .env.example .env
```

5. Add your `OPENAI_API_KEY` to `.env`.
6. Install the upstream benchmark dependencies inside `external/KernelBench` and `external/tritonbench` if you want real GPU evaluation.
7. Run a study:

```bash
python -m peak.cli run-study configs/studies/openai_model_sweep.toml
python -m peak.cli run-study configs/studies/module_ablations.toml
python -m peak.cli run-study configs/studies/sequential_scaling.toml
python -m peak.cli run-study configs/studies/parallel_scaling.toml
```

Equivalent package entrypoint:

```bash
python -m peak run-study configs/studies/openai_model_sweep.toml
```

8. Query live OpenAI model availability if needed:

```bash
python -m peak.cli list-models
```

### Bootstrap Notes

- `scripts/setup_venv.py` creates `.venv`, upgrades `pip`/`setuptools`/`wheel` to the pinned versions in [requirements/bootstrap.txt](/Users/johnxie/Documents/College/583/Final-Project/requirements/bootstrap.txt), installs the project from [requirements/dev.txt](/Users/johnxie/Documents/College/583/Final-Project/requirements/dev.txt), and runs the unit tests.
- If you need to recreate the environment from scratch:

```bash
python3.11 scripts/setup_venv.py --force
```

- If you are offline and already trust your local build tooling:

```bash
python3.11 scripts/setup_venv.py --skip-bootstrap-upgrade
```

## Notes

- The default model sweep now uses `gpt-4.1`, `gpt-5.4-mini`, `gpt-5.4`, and `gpt-5.3-codex`.
- All bundled study configs now target `NVIDIA GeForce RTX 3070 Laptop GPU` by default.
- `run-study` now prints progress immediately: config load, suite discovery, variant start/end, case start/end, iteration action, model call, evaluation, and summary write paths.
- If no CUDA GPU is available in the current environment, PEAK skips the entire study run, records every case as skipped, and does not call the OpenAI API.
- KernelBench evaluation is delegated to its upstream evaluation code through a bridge script.
- TritonBench evaluation uses a PEAK bridge that loads TritonBench operators and compares generated `run(*inputs)` modules against the registered baseline backend.
- Actual benchmark execution still requires a working NVIDIA CUDA environment and the upstream benchmark dependencies.
