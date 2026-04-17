# PEAK Methodology

PEAK mirrors the GEAK paper's four-module loop, but targets NVIDIA GPUs and only uses the OpenAI API:

- Generator: initial Triton candidate from benchmark source.
- Evaluator: benchmark-specific correctness and latency harness.
- Reflector: fixes compile/runtime/correctness failures using evaluator feedback.
- Optimizer: improves already-correct kernels using ranked prior candidates and performance metrics.

The core GEAK-inspired techniques implemented here are:

- One-shot prompting with benchmark-format examples.
- Knowledge injection with NVIDIA Triton guidance.
- Reflexion-style iterative repair on evaluator feedback.
- LLM-as-optimizer using prior correct candidates sorted by speedup.
- Debugging-trap escape via repeated-error signature caps.
- Sequential scaling through `max_iterations`.
- Parallel scaling through multiple independent trajectories per case.

