# Architecture

## Goal

Create format-converted Gemma 4 assistant/drafter artifacts that are reproducible, auditable, and separable by Hugging Face model repository.

## Modules

| Module | Responsibility |
|---|---|
| `models.py` | Canonical registry of the four official Gemma 4 assistant ↔ target pairings and supported output formats. |
| `config.py` | Validated pipeline configuration and secret-safe `.env` loading. |
| `pipeline.py` | Three-stage executor: download, optimize/build, upload; command streaming and verification gates. |
| `publish.py` | Per-model HF repository assembly, README/model-card rendering, manifests, checksums, validation. |
| `ui.py` | Rich terminal wizard for selecting models, formats, stages, paths and upload parameters. |
| `cli.py` | Scriptable commands for CI or repeated conversions. |

## Filesystem layout

```text
work/
  ik_llama.cpp/                  # pinned converter checkout
  sources/
    e4b/                         # pinned HF assistant snapshot
      .ik_mtp_source.json        # exact resolved source commit

outputs/
  gemma-4-E4B-it-assistant-GGUF-ik/
    .gitattributes               # Git LFS for GGUF files
    README.md                    # generated Hugging Face model card
    SHA256SUMS
    conversion_manifest.json
    *.gguf
```

## Reproducibility guarantees

- Source downloads resolve the requested revision into its exact Hugging Face commit SHA.
- The converter checkout is recorded as its exact Git commit SHA.
- Every artifact receives a streaming SHA-256 checksum.
- Upload operates only after local validation of manifests and artifacts.
- `HF_TOKEN` is never written into generated repositories or printed by the pipeline.

## Stage semantics

### Download

Resolves and stores assistant snapshots once per selected model. A single source snapshot is reused to produce both `BF16` and `Q8_0`.

### Optimize / build

Runs `convert_hf_to_gguf.py` from `ik_llama.cpp` with `--outtype bf16` and/or `--outtype q8_0`. Outputs are first produced as `.part` files and atomically renamed when complete to prevent accidental publishing of interrupted conversions.

### Upload

Creates one Hugging Face model repository per assistant output folder, then uploads that folder. It never merges model families into one repository.
