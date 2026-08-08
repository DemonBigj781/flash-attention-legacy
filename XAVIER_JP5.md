# Xavier JetPack 5 Build

This fork builds `flash-attn-legacy` specifically for the Jetson AGX Xavier
Volta GPU (`SM 7.2`) and the CUDA 11.4 toolchain supplied by JetPack 5.

Build the wheel from an environment containing the target PyTorch build:

```sh
MAX_JOBS=1 CMAKE_BUILD_PARALLEL_LEVEL=1 python -m pip wheel \
  --no-build-isolation --no-deps --wheel-dir dist .
```

The resulting wheel contains only an `sm_72` cubin. It is intentionally not a
generic Pascal/Volta wheel.

The Xavier forward kernels implement FlashAttention-2's query-row thread-block
parallelism and split-Q warp ownership with Volta WMMA instructions. They do
not use Ampere-only `cp.async`, SM80 CUTLASS kernels, or BF16 tensor cores.
Their dynamic shared-memory footprint is capped at 48 KiB per block so the
kernel does not depend on a large shared-memory carveout.

The `head_dim=256` specialization still has substantial local-memory spills in
CUDA 11.4 `ptxas` output. Treat that path as experimental; the immediate SDXL
target is `head_dim=64`, whose revised kernel compiles without spills.

## August 6 Failure Evidence

The production-style SDXL trial did not report an illegal memory access. The
FlashAttention worker reached the first of 30 denoising steps at roughly 12
seconds per iteration, after about 20 seconds total in ComfyUI. That exceeded
the worker's 15-second inference heartbeat timeout, so the supervisor replaced
the inference process. The Jetson `nvgpu` channel-unbind errors were logged
immediately after that forced replacement and are therefore teardown evidence,
not a demonstrated root cause.

## August 7 Runtime Validation

The revised `0.5.1+xavierjp5fa2` wheel passed runtime validation on the physical
Xavier with CUDA launch blocking enabled:

- 148 fixed-length, GQA, and variable-length correctness cases across head
  dimensions 32 through 256
- A repeated 4096-token stress case with 15 deterministic launches
- Maximum absolute error no larger than `1.52588e-05` in the kernel benchmark
- A complete eight-step, 1024x1024 SDXL generation with no watchdog reset,
  CUDA error, or invalid output

The SDXL run made 1,120 calls through ComfyUI's Flash Attention interface. Of
those, 560 equal-length self-attention calls used the native Xavier kernel and
560 cross-attention calls safely fell back to PyTorch SDPA. The generated image
was valid and visually consistent with the xFormers baseline.

Performance does not justify a production switch. On the same model, prompt,
seed, sampler, resolution, and step count, the native Flash Attention path took
82.8 seconds while xFormers took 49.6 seconds. Both runs reported 7,916 MiB peak
allocated and 9,230 MiB peak reserved because model storage dominates this
workload. Keep xFormers selected in production; use this wheel where Flash
Attention API compatibility or attention-workspace reduction is more important
than latency.

The isolated B=1, H=8, d=64 kernel benchmark still demonstrates the intended
linear workspace behavior:

| Sequence | Xavier flash | PyTorch SDPA | Flash peak | SDPA peak |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1.640 ms | 0.572 ms | 10.6 MiB | 19.1 MiB |
| 1024 | 5.751 ms | 1.296 ms | 13.2 MiB | 46.1 MiB |
| 2048 | 23.116 ms | 4.618 ms | 18.2 MiB | 148.1 MiB |
| 4096 | 91.058 ms | 18.019 ms | 28.2 MiB | 544.1 MiB |

The wheel also provides the top-level `flash_attn.flash_attn_func` interface
used by ComfyUI. That compatibility layer only changes tensor layout before
and after calling the native Xavier kernel. Unsupported tensor shapes fall
back to PyTorch scaled-dot-product attention, which keeps cross-attention
working while equal-length FP16 self-attention uses the Volta kernel.

Runtime constraints inherited from the upstream kernels:

- CUDA tensors only
- FP16 query, key, and value tensors
- Head dimensions 32, 64, 96, 128, or 256
- No attention dropout
- Equal query/key sequence lengths for the native fixed-length path
