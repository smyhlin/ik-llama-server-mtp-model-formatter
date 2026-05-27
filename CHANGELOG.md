# Changelog

## 2.2.0 — Live benchmark observability and actionable failure reporting

- Added Rich live benchmark progress for both `auto-run` and `bench-run`: profile counters, active phase, loading elapsed time, request progress, and live throughput.
- Emits explicit `PASS` / `FAILED` records per benchmark profile instead of appearing stalled after plan creation.
- Prints a completed leaderboard with average/min/max tokens per second, acceptance percentage when present in runtime logs, and the selected best MTP API profile.
- Shows actionable failed-profile diagnostics and retained log locations while continuing remaining profiles.
- Records total benchmark elapsed time in JSON results and exposes structured progress events internally.

## 2.1.4 — Self-healing uv converter environment and nested index fix

- Correctly handles the PyTorch CPU index declared in nested `ik_llama.cpp/requirements/*.txt` files.
- Always installs converter pins with `uv --index-strategy unsafe-first-match`, the narrow compatible fallback behavior needed for upstream PyTorch-wheel indexes.
- Rebuilds stale, partially installed, or mismatched converter environments from scratch with `uv venv`.
- Hashes nested converter requirement pins and installer policy in the reuse stamp.
- `./install.sh --clear` now clears only cheap Python environments, including converter venvs, without removing downloaded models, benchmark assets, or the CUDA runtime build.

## 2.1.3 — Resolve uv / PyTorch CPU index conversion setup failure

- Fixed real assistant conversion setup failing under `uv` when upstream `ik_llama.cpp/requirements.txt` includes the PyTorch CPU wheel index and PyPI dependencies such as `requests`.
- Uses `uv --index-strategy unsafe-first-match` only for converter requirements that declare an additional package index, allowing compatible PyPI fall-through without choosing the newest version across every index.
- Keeps the converter isolated from the formatter virtual environment and retains cached downloads/runtime builds.

## 2.1.2 — Reject dry-run placeholder GGUFs during real runs

- Validates assistant artifacts by GGUF magic bytes (`GGUF`) before reuse in real conversion or benchmark flows.
- Automatically discards and rebuilds stale `DRY RUN` assistant placeholder files instead of passing them to `llama-server`.
- Validates newly converted partial artifacts before publishing them as complete outputs.
- Gives an actionable error if a manually prepared benchmark plan points at an invalid assistant GGUF.

## 2.1.1 — Idempotent reruns after cached downloads/conversions

- Fixed `uv venv` failure when an isolated converter environment existed but had no completed requirement stamp.
- Reuses or repairs an existing converter environment rather than failing on the cached directory.
- Skips converter setup entirely when all requested assistant GGUF artifacts already exist and `--force` was not selected.
- Suppresses avoidable cross-filesystem `uv` hardlink warnings for converter dependency installs by using copy link mode.
- Improved installer reruns with `uv --allow-existing` and explicit `./install.sh --clear` support.

## 2.1.0 — Resilient benchmark execution and faster local setup

- Fixed benchmark startup aborts caused by transient `ConnectionResetError` responses from `llama-server` while GGUF/CUDA initialization is still in progress.
- Failed individual profiles are now recorded in the benchmark report and skipped, allowing valid MTP profiles to complete and be selected for serving.
- Added `uv`-first installation and converter dependency setup with a pip/venv fallback.
- Isolated `ik_llama.cpp` converter dependencies from the formatter venv so converter pins cannot downgrade `huggingface_hub`.
- Reuses downloaded assistant snapshots, compatible compiled runtime binaries, and the WSL-native runtime checkout.
- Builds only the `llama-server` CMake target for automatic runtime setup instead of compiling unrelated tools/tests.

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
