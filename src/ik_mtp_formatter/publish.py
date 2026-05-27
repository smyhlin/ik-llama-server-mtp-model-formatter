from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from . import __version__
from .models import FORMAT_LABELS, ModelSpec


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def human_mib(size: int) -> str:
    return f"{size / 1024 / 1024:.2f} MiB"


def build_artifact_records(
    repo_folder: Path, formats: Iterable[str], spec: ModelSpec
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for output_format in formats:
        artifact = repo_folder / spec.artifact_filename(output_format)
        if not artifact.is_file():
            raise FileNotFoundError(f"Expected GGUF output is missing: {artifact}")
        records.append(
            {
                "filename": artifact.name,
                "output_type": output_format,
                "output_label": FORMAT_LABELS[output_format],
                "size_bytes": artifact.stat().st_size,
                "sha256": sha256sum(artifact),
            }
        )
    return records


def write_publish_repository(
    *,
    repo_folder: Path,
    spec: ModelSpec,
    formats: Iterable[str],
    source_revision_requested: str,
    source_commit: str,
    converter_repository: str,
    converter_ref_requested: str,
    converter_commit: str,
) -> dict[str, Any]:
    repo_folder.mkdir(parents=True, exist_ok=True)
    records = build_artifact_records(repo_folder, formats, spec)
    created = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest: dict[str, Any] = {
        "tool": {
            "name": "ik-llama-server-mtp-model-formatter",
            "version": __version__,
        },
        "role": "Gemma 4 Multi-Token Prediction (MTP) assistant / drafter",
        "format": "GGUF",
        "source": {
            "assistant_model": spec.assistant_repo,
            "target_model": spec.target_repo,
            "revision_requested": source_revision_requested,
            "commit": source_commit,
        },
        "converter": {
            "repository": converter_repository,
            "ref_requested": converter_ref_requested,
            "commit": converter_commit,
        },
        "compatibility": {
            "runtime": "ikawrakow/ik_llama.cpp",
            "target_family": spec.target_family,
            "architecture": spec.architecture,
            "standalone_chat_model": False,
        },
        "artifacts": records,
        "created_utc": created,
    }
    (repo_folder / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (repo_folder / "SHA256SUMS").write_text(
        "".join(f"{record['sha256']}  {record['filename']}\n" for record in records), encoding="utf-8"
    )
    (repo_folder / ".gitattributes").write_text(
        "*.gguf filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8"
    )
    (repo_folder / "README.md").write_text(render_model_card(spec, records, manifest), encoding="utf-8")
    return manifest


def render_model_card(spec: ModelSpec, records: list[dict[str, Any]], manifest: dict[str, Any]) -> str:
    artifact_rows = "\n".join(
        f"| `{item['filename']}` | `{item['output_label']}` | {human_mib(item['size_bytes'])} | `{item['sha256']}` |"
        for item in records
    )
    example_filename = records[-1]["filename"]
    formats = ", ".join(item["output_label"] for item in records)
    return f"""---
license: apache-2.0
library_name: gguf
pipeline_tag: text-generation
base_model:
- {spec.assistant_repo}
tags:
- gguf
- gemma-4
- mtp
- speculative-decoding
- ik_llama.cpp
---

# {spec.display_name} — {formats} GGUF for ik_llama.cpp

This repository contains GGUF conversions of Google's official
[`{spec.assistant_repo}`](https://huggingface.co/{spec.assistant_repo}) assistant model.
It is an **MTP drafter**, not a standalone chat model: pair it with the matching target
[`{spec.target_repo}`](https://huggingface.co/{spec.target_repo}) in `ik_llama.cpp`. For local paired
testing, the formatter can download a user-selected target GGUF quant from
[`{spec.target_gguf_repo}`](https://huggingface.co/{spec.target_gguf_repo}).

## Files

| File | Output type | Size | SHA-256 |
|---|---:|---:|---|
{artifact_rows}

## Compatibility

| Item | Value |
|---|---|
| Matching target | `{spec.target_repo}` |
| Selectable prebuilt target GGUF source | `{spec.target_gguf_repo}` |
| Runtime | `ikawrakow/ik_llama.cpp` |
| Assistant role | Gemma 4 Multi-Token Prediction (MTP) drafter |
| Source commit | `{manifest["source"]["commit"]}` |
| Converter commit | `{manifest["converter"]["commit"]}` |

## Example server invocation

The target model file is intentionally a placeholder: choose a compatible GGUF of
`{spec.target_repo}` or use the formatter benchmark flow to select/download one from
`{spec.target_gguf_repo}`, then pair it with one assistant artifact from this repository.

```bash
./build/bin/llama-server \\
  --model /models/{spec.target_repo.split("/")[-1]}-TARGET.gguf \\
  --spec-type mtp \\
  -md /models/{example_filename} \\
  -ngl 999 -ngld 99 --jinja \\
  --draft-max 3 --draft-p-min 0.0
```

## Provenance

Full reproducibility metadata and checksums are provided in `conversion_manifest.json`
and `SHA256SUMS`. These files were generated by
`ik-llama-server-mtp-model-formatter` v{__version__}.
"""


def verify_publish_repository(repo_folder: Path) -> list[str]:
    issues: list[str] = []
    manifest_path = repo_folder / "conversion_manifest.json"
    sums_path = repo_folder / "SHA256SUMS"
    readme_path = repo_folder / "README.md"
    for required in (manifest_path, sums_path, readme_path, repo_folder / ".gitattributes"):
        if not required.exists():
            issues.append(f"missing {required.name}")
    if issues:
        return issues
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"invalid conversion_manifest.json: {exc}"]
    tracked_artifacts = {artifact["filename"] for artifact in manifest.get("artifacts", [])}
    actual_artifacts = {path.name for path in repo_folder.glob("*.gguf")}
    for extra in sorted(actual_artifacts - tracked_artifacts):
        issues.append(f"untracked GGUF artifact {extra}")
    for artifact in manifest.get("artifacts", []):
        file_path = repo_folder / artifact["filename"]
        if not file_path.exists():
            issues.append(f"missing artifact {artifact['filename']}")
        elif sha256sum(file_path) != artifact["sha256"]:
            issues.append(f"checksum mismatch for {artifact['filename']}")
    expected_sums = "".join(f"{a['sha256']}  {a['filename']}\n" for a in manifest.get("artifacts", []))
    if sums_path.read_text(encoding="utf-8") != expected_sums:
        issues.append("SHA256SUMS does not match manifest")
    return issues
