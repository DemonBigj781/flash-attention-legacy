# Flash Attention Legacy - Xavier JP5

This is the Xavier-facing Flash Attention implementation for the Volta-era CUDA path. It is the concrete attention extension connected to the local Triton, xFormers, and older-GPU packaging experiments.

## Verified scope

A physical Xavier compatibility probe passed for FP16 attention at batch 1, 2 heads, sequence 256, and head dimension 128. Numerical agreement was within `1.52587890625e-05` maximum absolute error. That result validates only the tested kernel shape; it is not an end-to-end Horde Worker or FLUX success claim.

## Role in the Xavier stack

- Targets CUDA 11.4 and the Xavier Volta-class GPU.
- Produces the legacy Flash Attention wheel consumed by the v13 environment.
- Provides an optimized backend tested alongside xFormers.
- Keeps experimental kernel changes separate from read-only reference implementations.

## Build discipline

All C++ and CUDA compilation must use exactly one compiler worker.

## Upstream

Forked from `sirCamp/flash-attention-legacy`. The implementation here is maintained for Xavier-specific compatibility and validation.
