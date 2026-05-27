import json
from pathlib import Path

from ik_mtp_formatter.models import MODEL_REGISTRY
from ik_mtp_formatter.publish import verify_publish_repository, write_publish_repository


def test_writes_push_ready_hf_repository(tmp_path: Path) -> None:
    spec = MODEL_REGISTRY["e4b"]
    folder = tmp_path / spec.publish_folder
    folder.mkdir()
    (folder / spec.artifact_filename("bf16")).write_bytes(b"bf16")
    (folder / spec.artifact_filename("q8_0")).write_bytes(b"q8")

    write_publish_repository(
        repo_folder=folder,
        spec=spec,
        formats=("bf16", "q8_0"),
        source_revision_requested="main",
        source_commit="source-sha",
        converter_repository="https://github.com/ikawrakow/ik_llama.cpp.git",
        converter_ref_requested="main",
        converter_commit="converter-sha",
    )

    manifest = json.loads((folder / "conversion_manifest.json").read_text())
    assert len(manifest["artifacts"]) == 2
    assert manifest["compatibility"]["target_family"] == "Gemma 4 E4B IT"
    assert "bartowski/google_gemma-4-E4B-it-GGUF" in (folder / "README.md").read_text()
    assert (folder / ".gitattributes").exists()
    assert verify_publish_repository(folder) == []


def test_verify_detects_changed_gguf(tmp_path: Path) -> None:
    spec = MODEL_REGISTRY["e2b"]
    folder = tmp_path / spec.publish_folder
    folder.mkdir()
    artifact = folder / spec.artifact_filename("q8_0")
    artifact.write_bytes(b"first")
    write_publish_repository(
        repo_folder=folder,
        spec=spec,
        formats=("q8_0",),
        source_revision_requested="main",
        source_commit="source-sha",
        converter_repository="repo",
        converter_ref_requested="main",
        converter_commit="converter-sha",
    )
    artifact.write_bytes(b"changed")
    assert "checksum mismatch" in " ".join(verify_publish_repository(folder))


def test_verify_rejects_untracked_gguf(tmp_path: Path) -> None:
    spec = MODEL_REGISTRY["31b"]
    folder = tmp_path / spec.publish_folder
    folder.mkdir()
    (folder / spec.artifact_filename("bf16")).write_bytes(b"official-output")
    write_publish_repository(
        repo_folder=folder,
        spec=spec,
        formats=("bf16",),
        source_revision_requested="main",
        source_commit="source-sha",
        converter_repository="repo",
        converter_ref_requested="main",
        converter_commit="converter-sha",
    )
    (folder / "unexpected-extra.gguf").write_bytes(b"do-not-upload")
    assert "untracked GGUF artifact" in " ".join(verify_publish_repository(folder))
