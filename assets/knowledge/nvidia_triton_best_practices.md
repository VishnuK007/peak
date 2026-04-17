Use these constraints when generating Triton for NVIDIA GPUs:

- Reduce global memory traffic first. Prefer fused kernels and direct read/write patterns over extra staging tensors.
- Keep accesses coalesced. Favor contiguous loads/stores along the fastest-changing dimension.
- Choose block sizes as multiples of the warp size (32) when practical.
- Treat `num_warps`, `num_stages`, tile sizes, and vector widths as optimization knobs, not constants.
- Use masking for ragged edges instead of unsafe bounds assumptions.
- Accumulate reductions in higher precision when numerical drift is plausible.
- Avoid excessive register pressure. A larger tile is not automatically better if it hurts occupancy or spills.
- Reuse data through shared-memory-like tiling behavior only when it actually reduces bandwidth pressure.
- Favor persistent or split-K style rewrites only when the workload shape justifies them.
- When the kernel is bandwidth-bound, prioritize bytes moved and memory ordering over extra arithmetic tricks.
- When the kernel is compute-bound, increase arithmetic intensity and reduce synchronization overhead.
- Emit code that is shape-robust: no hardcoded dimensions unless the benchmark contract explicitly permits specialization.
- Keep wrapper logic minimal. The primary optimization should live in the Triton kernel and launch configuration.
- Preserve exact semantics relative to the reference implementation before chasing speed.

