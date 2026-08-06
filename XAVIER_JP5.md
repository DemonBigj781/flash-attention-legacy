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
