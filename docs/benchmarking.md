# Benchmarking

PEAK supports two benchmark adapters:

- KernelBench: reads reference problems from `external/KernelBench/KernelBench/level*/`.
- TritonBench: reads operator sources from `external/tritonbench/tritonbench/operators/*/operator.py` and evaluates generated `run(*inputs)` modules against TritonBench baselines.

Runtime requirements:

- Python 3.11 for PEAK itself.
- A working NVIDIA CUDA environment.
- The bundled study configs are preconfigured for `NVIDIA GeForce RTX 3070 Laptop GPU` (`Ampere`).
- The benchmark repos installed according to their upstream instructions.
- `OPENAI_API_KEY` set in the environment.

Representative commands:

```bash
python3.11 -m peak.cli run-study configs/studies/openai_model_sweep.toml
python3.11 -m peak.cli run-study configs/studies/module_ablations.toml
python3.11 -m peak.cli run-study configs/studies/sequential_scaling.toml
python3.11 -m peak.cli run-study configs/studies/parallel_scaling.toml
```

Outputs land under `runs/<study_name>/`.
