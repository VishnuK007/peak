# Ablation Matrix

The study configs reproduce the GEAK-style ablation structure on NVIDIA:

- `configs/studies/openai_model_sweep.toml`
  - Direct prompting baseline across OpenAI models.
- `configs/studies/module_ablations.toml`
  - Baseline direct prompting.
  - Knowledge injection only.
  - Knowledge injection + one-shot.
  - Full PEAK (knowledge + one-shot + optimizer).
- `configs/studies/sequential_scaling.toml`
  - Varies `max_iterations`.
- `configs/studies/parallel_scaling.toml`
  - Varies `parallel_trajectories`.

Each study emits per-suite summaries with:

- Call accuracy
- Execution accuracy
- Average speedup over correct kernels
- Average runtime over correct kernels
- Average peak CUDA allocator usage when available
- `fast_p` scores for `p in {0, 1, 2}`

