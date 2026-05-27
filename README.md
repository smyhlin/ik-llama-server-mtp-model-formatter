# ik llama server MTP Model Formatter

A GitHub-ready terminal workflow for turning the official **Gemma 4 Multi-Token Prediction (MTP) assistant** checkpoints into **GGUF drafter repositories for `ik_llama.cpp`**.

It replaces the original one-model E4B/Q8 shell script with a reusable pipeline:

```text
Hugging Face snapshot  →  BF16 / Q8_0 GGUF build  →  HF push-ready folder  →  optional upload
```

## What it supports

| Key | Official assistant / drafter source | Matching target model | Local HF repository folder |
|---|---|---|---|
| `e2b` | `google/gemma-4-E2B-it-assistant` | `google/gemma-4-E2B-it` | `gemma-4-E2B-it-assistant-GGUF-ik/` |
| `e4b` | `google/gemma-4-E4B-it-assistant` | `google/gemma-4-E4B-it` | `gemma-4-E4B-it-assistant-GGUF-ik/` |
| `26b-a4b` | `google/gemma-4-26B-A4B-it-assistant` | `google/gemma-4-26B-A4B-it` | `gemma-4-26B-A4B-it-assistant-GGUF-ik/` |
| `31b` | `google/gemma-4-31B-it-assistant` | `google/gemma-4-31B-it` | `gemma-4-31B-it-assistant-GGUF-ik/` |

The last entry intentionally adds the official **31B** member of the Gemma 4 family; the provided starting script listed the 26B-A4B URL twice.

### Output formats

| Option | Produced file suffix | Purpose |
|---|---|---|
| `bf16` | `-BF16.gguf` | Reference/high-fidelity GGUF output. |
| `q8_0` | `-Q8_0.gguf` | Optimized 8-bit output for smaller upload/storage with very high drafter fidelity. |

Both can be produced in one run from a single downloaded assistant snapshot.

## Terminal UI

The guided terminal UI makes the three phases explicit:

1. **Hugging Face step** — download a pinned assistant snapshot through `huggingface_hub`/Xet acceleration and record the exact source commit.
2. **Optimization step** — obtain/pin `ik_llama.cpp`, build selected `BF16` and/or `Q8_0` GGUF outputs, then generate repository metadata.
3. **Upload step** — verify local files and optionally create/upload one Hugging Face model repository per assistant.

Each generated folder is ready to publish and includes:

```text
outputs/
  gemma-4-E4B-it-assistant-GGUF-ik/
    .gitattributes
    README.md
    SHA256SUMS
    conversion_manifest.json
    gemma-4-E4B-it-assistant-BF16.gguf
    gemma-4-E4B-it-assistant-Q8_0.gguf
```

## Install and launch on Ubuntu / WSL

```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-pip

cp .env.example .env
# Add HF_TOKEN in .env (or run `hf auth login`) when the Google repository
# requires accepted access, or when using the upload step.

./install.sh
./run.sh
```

The TUI defaults to all four models and both output formats; you can select a smaller run interactively.

## Windows PowerShell launcher

```powershell
Copy-Item .env.example .env
.\install.ps1
.\run.ps1
```

Model conversion is generally more convenient in WSL because the converter and CLI ecosystem are Linux-first.

## Non-interactive examples

Build both formats for E2B and E4B without uploading:

```bash
./run.sh run --models e2b,e4b --formats bf16,q8_0 --stages download,optimize
```

Build all official assistants and upload one repository per model:

```bash
./run.sh run \
  --models all \
  --formats bf16,q8_0 \
  --stages download,optimize,upload \
  --namespace YOUR_HF_USERNAME
```

Upload previously generated folders without reconverting them:

```bash
./run.sh upload --models all --namespace YOUR_HF_USERNAME
```

Verify every existing local publish folder:

```bash
./run.sh verify
```

Generate lightweight placeholder repository folders to inspect naming and metadata without downloading model weights:

```bash
./run.sh run --dry-run --models all --formats bf16,q8_0 --stages download,optimize
```

## Configuration

Copy `.env.example` to `.env`. Important settings:

```dotenv
# HF_TOKEN=hf_replace_with_your_token
HF_TOKEN=
HF_NAMESPACE=YOUR_USERNAME
HF_PRIVATE=0
WORK_ROOT=./work
OUTPUT_ROOT=./outputs
IK_REPO=https://github.com/ikawrakow/ik_llama.cpp.git
IK_REF=main
SOURCE_REVISION=main
```

Recent `huggingface_hub` installs include `hf_xet` acceleration for large repository downloads.

For a reproducible publication run, replace `IK_REF=main` with the converter commit recorded in a successful `conversion_manifest.json`, then rerun with a fresh output folder.

## Generated Hugging Face repository behavior

A generated folder is scoped to exactly one assistant model and may contain one or both selected formats. The generated model card:

- identifies the matching target model;
- states that the artifact is an MTP drafter, not a standalone chat model;
- records the exact source and converter commits;
- includes an `ik_llama.cpp` server invocation example.

`SHA256SUMS` and `conversion_manifest.json` are regenerated from the actual GGUF artifacts before upload. The upload stage refuses repositories with missing or mismatching generated files.

## Notes on MTP serving

Google describes each Gemma 4 assistant as a lightweight MTP drafter paired with its matching target model. `ik_llama.cpp` lists Gemma 4 MTP decoding support; these generated assistant GGUFs are meant for that runtime rather than general standalone `llama.cpp` chat loading.

## Push this formatter project to GitHub

This ZIP is the source repository itself; generated GGUF folders stay ignored under `outputs/` and are published separately to Hugging Face.

```bash
git init
git add .
git commit -m "Build Gemma 4 MTP GGUF formatter TUI"
git branch -M main
git remote add origin YOUR_GITHUB_REMOTE
git push -u origin main
```

GitHub Actions runs unit tests and a full four-model dry-run repository generation check on every push or pull request.

## Development checks

```bash
python -m pip install -e '.[dev]'
pytest
python -m ik_mtp_formatter run --dry-run --models all --formats bf16,q8_0 --stages download,optimize
python -m ik_mtp_formatter verify --output-root outputs
```

## Source references

- Official MTP guide: <https://ai.google.dev/gemma/docs/mtp/mtp>
- Official Gemma 4 collection: <https://huggingface.co/collections/google/gemma-4>
- Converter/runtime: <https://github.com/ikawrakow/ik_llama.cpp>
