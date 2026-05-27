# Changelog

## 2.0.0 — Hardware-aware runtime and deployment workflow

- Added WSL/Linux hardware doctor with NVIDIA GPU, VRAM, CUDA capability, compute capability, toolkit and `libcudart` detection.
- Added WSL-safe dependency installer that selects toolkit-only CUDA packages and avoids Linux NVIDIA driver installation.
- Added automatic `ik_llama.cpp` CUDA/CPU runtime compilation with GPU-specific architecture flags and WSL-native build location defaults.
- Added dynamic VRAM-aware target-family/quant recommendations using remote GGUF file sizes.
- Added `auto-run` orchestration for setup, recommendation, model preparation, benchmark execution and serve-profile selection.
- Upgraded benchmark runner to warmed multi-prompt measurements, retained MTP-related log diagnostics and fastest-profile output.
- Added `serve` command for localhost OpenAI-compatible API testing with safe external-bind authentication checks.
- Corrected non-dry-run assistant snapshot download argument construction.
- Expanded tests and CI lint/smoke validation.
