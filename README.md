# ik llama server MTP Model Formatter

> v2.1.1: idempotent converter setup, cached-artifact fast path, resilient benchmarking, and cached CUDA-runtime reuse.

Hardware-aware terminal toolkit for building and publishing **Gemma 4 MTP assistant GGUFs**, pairing them with user-selected prebuilt target GGUFs, compiling `ik_llama.cpp`, measuring speculative/MTP performance, and serving the best measured pairing through a local OpenAI-compatible API endpoint.

## What v2 adds

- Automatic GPU, VRAM, WSL, CUDA Toolkit and `libcudart` detection.
- Safe Ubuntu/WSL dependency installation: under WSL it installs a **CUDA toolkit-only** package and never attempts to install a Linux NVIDIA driver.
- Automatic `ik_llama.cpp` CUDA build with the detected GPU architecture, for example RTX 5090 → `CMAKE_CUDA_ARCHITECTURES=120`.
- WSL-aware runtime build placement: when the project lives on `/mnt/c`, the compiled runtime defaults to Linux storage under `~/.cache/ik-mtp-formatter/` for faster compilation.
- VRAM-aware automatic target-model and quant recommendation with `quality`, `balanced`, and `speed` policies; it uses current available VRAM when `nvidia-smi` reports it, not only card capacity.
- One-command automated workflow: choose a viable pairing, build/download assets, compile runtime, execute a multi-prompt MTP benchmark and select the fastest measured serving profile.
- Standalone `serve` command for local API tests with safe localhost defaults and authenticated external binding protection.
- A corrected real Hugging Face assistant download path and enhanced target file-size metadata handling.

## Supported Gemma 4 pairings

| Key | Official assistant converted/published by this tool | Target GGUF used only for local tests |
|---|---|---|
| `e2b` | `google/gemma-4-E2B-it-assistant` | `bartowski/google_gemma-4-E2B-it-GGUF` |
| `e4b` | `google/gemma-4-E4B-it-assistant` | `bartowski/google_gemma-4-E4B-it-GGUF` |
| `26b-a4b` | `google/gemma-4-26B-A4B-it-assistant` | `bartowski/google_gemma-4-26B-A4B-it-GGUF` |
| `31b` | `google/gemma-4-31B-it-assistant` | `bartowski/google_gemma-4-31B-it-GGUF` |

The assistant is an MTP drafter, not a standalone model. The full target GGUF is downloaded only to run paired benchmarks or local API serving and is never placed in an assistant Hugging Face upload folder.

## Install the formatter

Ubuntu / WSL:

```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-pip
cp .env.example .env
# Put HF_TOKEN into .env, or run `hf auth login`, for gated Google assistant downloads/uploads.
./install.sh  # bootstraps uv when available, then installs into .venv
./run.sh
```

`uv` speeds Python environment and dependency installation; CUDA compilation and multi-gigabyte GGUF downloads remain the dominant runtime costs. The formatter installs `ik_llama.cpp` converter requirements in a separate cached environment so its pins cannot downgrade the formatter application dependencies. When requested assistant GGUFs already exist, `auto-run` now skips converter setup and rebuild entirely unless `--force` is requested.

The default TUI now begins with hardware detection and offers automatic safe dependency setup, runtime compilation, VRAM-aware model selection and automatic benchmark execution.

## Recommended flow for an RTX 5090 in WSL

Your Windows NVIDIA driver supplies WSL GPU access, while the Linux CUDA Toolkit is needed to compile `llama-server`. Run:

```bash
./run.sh doctor
./run.sh setup --install --build-runtime --ik-ref main
./run.sh recommend --policy quality
```

For a complete automatic benchmark of the highest-quality GPU-fitting recommendation:

```bash
./run.sh auto-run \
  --policy quality \
  --install-missing \
  --formats bf16,q8_0 \
  --repetitions 2
```

To benchmark every family whose recommended target quant conservatively fits detected VRAM:

```bash
./run.sh auto-run \
  --policy quality \
  --benchmark-all-fits \
  --install-missing \
  --formats bf16,q8_0 \
  --repetitions 2
```

If your assistant and target GGUF outputs already exist, they are reused unless you pass `--force` to the ordinary `run` command. `auto-run` also reuses a compatible compiled `llama-server`; pass `--clean-build` only when you intentionally want to update/rebuild the CUDA runtime.

## Hardware and CUDA commands

### Detect current system

```bash
./run.sh doctor
./run.sh doctor --json --save work/hardware_report.json
```

The detector checks NVIDIA GPU name, VRAM, compute capability, driver-supported CUDA version, WSL status, `nvcc`, and `libcudart`.

### Install dependencies and build `ik_llama.cpp`

```bash
./run.sh setup --install --build-runtime
```

For WSL, setup installs the Ubuntu build tools and chooses a toolkit-only package from the driver-reported CUDA capability, e.g. an RTX 5090 system reporting CUDA 13.2 selects `cuda-toolkit-13-2`. It does not install `cuda-drivers` or `nvidia-driver-*` in WSL.

Compile again without dependency installation:

```bash
./run.sh runtime-build --clean
```

You can pin a tested runtime commit:

```bash
./run.sh runtime-build --ik-ref COMMIT_SHA --clean
```

## Automatic model/quant picker

The recommender reads actual Bartowski GGUF file metadata, reserves VRAM for runtime/KV cache and the assistant, and then selects an appropriate target quant.

```bash
./run.sh recommend --policy quality
./run.sh recommend --policy balanced
./run.sh recommend --policy speed --json
```

Policies:

| Policy | Purpose |
|---|---|
| `quality` | Prefer the strongest/largest family and the highest-quality target quant fitting a conservative full-GPU budget. |
| `balanced` | Prefer a practical quality/throughput pairing. |
| `speed` | Prefer smaller families and high-throughput full-GPU operation. |

This is a starting recommendation. Real selection is finalized by benchmark results, not by VRAM math alone.

## Manual formatting and paired-target workflow

Assistant formats built by this tool:

| Option | Assistant artifact suffix | Purpose |
|---|---|---|
| `bf16` | `-BF16.gguf` | Maximum-fidelity assistant GGUF. |
| `q8_0` | `-Q8_0.gguf` | Smaller near-reference assistant GGUF. |

You can still choose a different target quant for every model family:

```bash
./run.sh run \
  --models all \
  --formats bf16,q8_0 \
  --stages download,optimize,target_download,benchmark \
  --target-quants e2b=Q8_0,e4b=Q5_K_M,26b-a4b=Q4_K_M,31b=IQ3_M \
  --draft-max 1,2,3 \
  --spec-autotune \
  --n-gpu-layers 999 \
  --n-gpu-layers-draft 99
```

View available target files and their remote sizes first:

```bash
./run.sh targets --models e2b,e4b,26b-a4b,31b
```

## Automatic benchmark execution

A generated plan contains baseline inference without MTP, each selected assistant format with each `--draft-max` value, and optional `--spec-autotune` profiles. The improved runner warms each profile and measures the same built-in three-prompt suite rather than relying on one prompt.

```bash
./run.sh bench-run \
  --plan benchmarks/31b/benchmark_plan.json \
  --llama-server "$HOME/.cache/ik-mtp-formatter/ik_llama.cpp/build-mtp-runtime/bin/llama-server" \
  --repetitions 2 \
  --warmup-requests 1
```

Results:

```text
benchmarks/31b/benchmark_results.json
benchmarks/31b/benchmark_summary.md
benchmarks/31b/recommended_serve_profile.json
benchmarks/31b/logs/
```

### Live benchmark visibility

Both `auto-run` and `bench-run` now display a live terminal workflow while inference is running:

```text
▶ Benchmarking e2b: 9 profiles, 3 prompts × 2 repetitions; logs → benchmarks/e2b/logs
⠙ Loading [1/9] e2b-q8_0-baseline · 6s · server alive
✓ PASS e2b-q8_0-baseline · 89.61 tok/s · 6 requests · 18.4s
⠸ Measuring e2b-q8_0-mtp-q8_0-d1 · 112.20 tok/s avg 111.47
```

The display shows: profile-level progress, model-load waiting time, warm-up activity, each measured request result, profile `PASS`/`FAILED` status, useful failure diagnostics and log paths, any acceptance percentage exposed by the runtime log, and a final leaderboard with the best MTP serve profile. Large target models may legitimately spend time in the `Loading` phase; the live elapsed timer distinguishes normal startup from an unresponsive tool.

`recommended_serve_profile.json` selects the fastest measured **MTP** profile. Health checks tolerate transient connection resets while large models are initializing, and a genuinely failing profile is recorded/skipped rather than aborting every remaining Q8/BF16 test. Logs preserve available speculative/MTP/acceptance diagnostic lines for later inspection.

## Start the local API endpoint

After creating a benchmark plan, start the best measured MTP profile:

```bash
./run.sh serve --model 31b --profile best --port 8080
```

Or explicitly choose a profile:

```bash
./run.sh serve \
  --plan benchmarks/e4b/benchmark_plan.json \
  --profile e4b-q5_k_m-mtp-q8_0-d1 \
  --port 8080
```

Use it as an OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain this English phrase simply."}],"max_tokens":128}'
```

The command binds to `127.0.0.1` by default. When binding outside localhost, it refuses to start without authentication unless you explicitly override the protection:

```bash
IK_API_KEY='local-secret' ./run.sh serve --model 31b --profile best --host 0.0.0.0 --api-key "$IK_API_KEY"
```

## Output boundaries

```text
outputs/                                  # HF upload scope: assistant-only repositories
  gemma-4-E4B-it-assistant-GGUF-ik/
    README.md
    SHA256SUMS
    conversion_manifest.json
    gemma-4-E4B-it-assistant-BF16.gguf
    gemma-4-E4B-it-assistant-Q8_0.gguf

work/benchmark-targets/                  # downloaded target GGUFs; local-only
  e4b/Q4_K_M/
    .ik_mtp_target.json
    gemma-4-E4B-it-Q4_K_M.gguf

benchmarks/                               # plans, measurements, endpoint profile choice
  e4b/
    benchmark_plan.json
    benchmark_results.json
    benchmark_summary.md
    recommended_serve_profile.json
    logs/
```

## Safety and accuracy notes

- WSL dependency automation intentionally avoids Linux NVIDIA driver packages.
- The auto picker is conservative and is not a substitute for measured performance.
- `ik_llama.cpp` Gemma 4 MTP uses an external assistant/drafter path: generated profiles use `--spec-type mtp -md ASSISTANT.gguf -ngld ... --draft-max ... --draft-p-min 0.0`.
- Target GGUF downloads and benchmark data never enter the assistant upload source directories.
- For reproducible model publication and benchmark claims, pin `IK_REF`, `SOURCE_REVISION`, and `TARGET_REVISION` after a successful run.

## Push the formatter project to GitHub

```bash
git init
git add .
git commit -m "Build hardware-aware Gemma 4 MTP formatting and local-serving toolkit"
git branch -M main
gh repo create ik-llama-server-mtp-model-formatter --source=. --private --remote=origin --push
```

## Development checks

```bash
python -m pip install -e '.[dev]'
pytest
ruff check .
python -m ik_mtp_formatter run --dry-run --models all --formats bf16,q8_0 \
  --stages download,optimize,target_download,benchmark \
  --target-quants e2b=Q4_K_M,e4b=Q4_K_M,26b-a4b=Q4_K_M,31b=Q4_K_M
python -m ik_mtp_formatter verify --output-root outputs
```

## Primary sources

- Google Gemma 4 MTP guide: <https://ai.google.dev/gemma/docs/mtp/mtp>
- `ik_llama.cpp` repository and build instructions: <https://github.com/ikawrakow/ik_llama.cpp>
- NVIDIA CUDA on WSL guide: <https://docs.nvidia.com/cuda/wsl-user-guide/index.html>
- NVIDIA CUDA compute capability list: <https://developer.nvidia.com/cuda/gpus>
- Bartowski target GGUF repositories listed in the pairing table above.

### Dry-run placeholders are never reused as real models

A prior `--dry-run` creates tiny placeholder `.gguf` files for workflow testing only. In v2.1.2+, any real `run` or `auto-run` checks for the `GGUF` file magic header and automatically rebuilds invalid `DRY RUN` artifacts before benchmarking or upload. v2.1.4 handles the PyTorch CPU index even when it is declared in nested upstream converter requirements, and automatically replaces stale or partially installed converter environments using `uv venv`.
