from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .config import PipelineConfig
from .models import FORMAT_LABELS, MODEL_REGISTRY, ModelSpec
from .publish import verify_publish_repository, write_publish_repository


class PipelineError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class PipelineEvent:
    kind: str
    message: str
    model: str | None = None
    stage: str | None = None


EventSink = Callable[[PipelineEvent], None]


class PipelineRunner:
    def __init__(self, config: PipelineConfig, emit: EventSink | None = None) -> None:
        config.validate()
        self.config = config
        self.emit = emit or (lambda event: None)
        self.converter_dir = config.work_root / "ik_llama.cpp"
        self.sources_dir = config.work_root / "sources"
        self.converter_commit: str | None = None

    def event(self, kind: str, message: str, *, model: str | None = None, stage: str | None = None) -> None:
        self.emit(PipelineEvent(kind=kind, message=message, model=model, stage=stage))

    def run(self) -> list[Path]:
        self.config.work_root.mkdir(parents=True, exist_ok=True)
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        built: list[Path] = []
        self.event("info", f"Starting stages: {', '.join(self.config.stages)}")

        if "download" in self.config.stages:
            for key in self.config.models:
                self.download_source(MODEL_REGISTRY[key])

        if "optimize" in self.config.stages:
            self.prepare_converter()
            for key in self.config.models:
                folder = self.optimize_model(MODEL_REGISTRY[key])
                built.append(folder)

        if "upload" in self.config.stages:
            for key in self.config.models:
                self.upload_repository(MODEL_REGISTRY[key])

        self.event("success", "Pipeline completed.")
        return built

    def source_folder(self, spec: ModelSpec) -> Path:
        return self.sources_dir / spec.key

    def publish_folder(self, spec: ModelSpec) -> Path:
        return self.config.output_root / spec.publish_folder

    def source_metadata_path(self, spec: ModelSpec) -> Path:
        return self.source_folder(spec) / ".ik_mtp_source.json"

    def download_source(self, spec: ModelSpec) -> Path:
        stage = "download"
        folder = self.source_folder(spec)
        folder.mkdir(parents=True, exist_ok=True)
        self.event("stage", f"Hugging Face snapshot: {spec.assistant_repo}", model=spec.key, stage=stage)
        if self.config.dry_run:
            metadata = {
                "repository": spec.assistant_repo,
                "revision_requested": self.config.source_revision,
                "commit": "DRY_RUN_SOURCE_COMMIT",
            }
            self.source_metadata_path(spec).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            self.event("success", "Dry-run snapshot prepared.", model=spec.key, stage=stage)
            return folder
        try:
            from huggingface_hub import HfApi, snapshot_download

            api = HfApi(token=self.config.hf_token)
            info = api.model_info(
                repo_id=spec.assistant_repo,
                revision=self.config.source_revision,
                token=self.config.hf_token,
            )
            snapshot_download(
                repo_id=spec.assistant_repo,
                revision=info.sha,
                local_dir=str(folder),
                token=self.config.hf_token,
            )
        except Exception as exc:  # network and HF errors need one contextual error
            raise PipelineError(f"Failed downloading {spec.assistant_repo}: {exc}") from exc
        metadata = {
            "repository": spec.assistant_repo,
            "revision_requested": self.config.source_revision,
            "commit": info.sha,
        }
        self.source_metadata_path(spec).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        self.event("success", f"Pinned source commit {info.sha}", model=spec.key, stage=stage)
        return folder

    def read_source_metadata(self, spec: ModelSpec) -> dict[str, str]:
        path = self.source_metadata_path(spec)
        if not path.exists():
            raise PipelineError(
                f"No downloaded snapshot metadata for {spec.key}. Include the download stage before optimize."
            )
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PipelineError(f"Damaged source metadata file: {path}") from exc

    def prepare_converter(self) -> None:
        stage = "optimize"
        self.event("stage", "Preparing ik_llama.cpp converter", stage=stage)
        if self.config.dry_run:
            self.converter_commit = "DRY_RUN_CONVERTER_COMMIT"
            self.event("success", "Dry-run converter prepared.", stage=stage)
            return
        if shutil.which("git") is None:
            raise PipelineError("git is required. Install it before starting conversion.")
        if not (self.converter_dir / ".git").is_dir():
            self.converter_dir.parent.mkdir(parents=True, exist_ok=True)
            self._run(["git", "clone", self.config.ik_repo, str(self.converter_dir)], stage=stage)
        self._run(["git", "-C", str(self.converter_dir), "fetch", "origin", self.config.ik_ref], stage=stage)
        self._run(["git", "-C", str(self.converter_dir), "checkout", "--force", "FETCH_HEAD"], stage=stage)
        self.converter_commit = self._capture(["git", "-C", str(self.converter_dir), "rev-parse", "HEAD"]).strip()
        if self.config.install_converter_requirements:
            requirements = self.converter_dir / "requirements.txt"
            if requirements.exists():
                self.event("info", "Installing converter Python requirements in the active venv.", stage=stage)
                self._run([sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements)], stage=stage)
        self.event("success", f"Converter commit {self.converter_commit}", stage=stage)

    def optimize_model(self, spec: ModelSpec) -> Path:
        stage = "optimize"
        source = self.source_folder(spec)
        metadata = self.read_source_metadata(spec)
        repo_folder = self.publish_folder(spec)
        repo_folder.mkdir(parents=True, exist_ok=True)
        if self.converter_commit is None:
            raise PipelineError("Converter was not prepared before optimization.")
        self.event("stage", f"Building {spec.display_name}", model=spec.key, stage=stage)
        for output_format in self.config.formats:
            artifact = repo_folder / spec.artifact_filename(output_format)
            if artifact.exists() and not self.config.force:
                self.event("info", f"Reusing existing {artifact.name}", model=spec.key, stage=stage)
                continue
            if self.config.dry_run:
                artifact.write_bytes(
                    f"DRY RUN GGUF PLACEHOLDER for {spec.assistant_repo} {FORMAT_LABELS[output_format]}\n".encode()
                )
            else:
                converter = self.converter_dir / "convert_hf_to_gguf.py"
                if not converter.exists():
                    raise PipelineError(f"Converter script not found: {converter}")
                partial = artifact.with_name(f".{artifact.stem}.part.gguf")
                partial.unlink(missing_ok=True)
                self._run(
                    [
                        sys.executable,
                        str(converter),
                        str(source),
                        "--outtype",
                        output_format,
                        "--outfile",
                        str(partial),
                        "--verbose",
                    ],
                    model=spec.key,
                    stage=stage,
                )
                if not partial.exists() or partial.stat().st_size == 0:
                    raise PipelineError(f"Converter did not create {partial}")
                partial.replace(artifact)
            self.event("success", f"Created {artifact.name}", model=spec.key, stage=stage)
        repository_formats = tuple(
            output_format
            for output_format in FORMAT_LABELS
            if (repo_folder / spec.artifact_filename(output_format)).is_file()
        )
        write_publish_repository(
            repo_folder=repo_folder,
            spec=spec,
            formats=repository_formats,
            source_revision_requested=metadata["revision_requested"],
            source_commit=metadata["commit"],
            converter_repository=self.config.ik_repo,
            converter_ref_requested=self.config.ik_ref,
            converter_commit=self.converter_commit,
        )
        self.event("success", f"HF-ready repository folder: {repo_folder}", model=spec.key, stage=stage)
        return repo_folder

    def upload_repository(self, spec: ModelSpec) -> None:
        stage = "upload"
        folder = self.publish_folder(spec)
        if not folder.exists():
            raise PipelineError(f"Upload source folder does not exist: {folder}. Run optimize first.")
        issues = verify_publish_repository(folder)
        if issues:
            raise PipelineError(f"Cannot upload {folder.name}: {'; '.join(issues)}")
        if self.config.dry_run:
            target = f"{self.config.hf_namespace or 'DRY_RUN_NAMESPACE'}/{spec.publish_folder}"
            self.event("success", f"Dry-run upload target: {target}", model=spec.key, stage=stage)
            return
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=self.config.hf_token)
            namespace = self.config.hf_namespace or api.whoami(token=self.config.hf_token)["name"]
            repo_id = f"{namespace}/{spec.publish_folder}"
            self.event("stage", f"Uploading to {repo_id}", model=spec.key, stage=stage)
            api.create_repo(
                repo_id=repo_id,
                repo_type="model",
                private=self.config.private,
                exist_ok=True,
                token=self.config.hf_token,
            )
            api.upload_folder(
                folder_path=str(folder),
                repo_id=repo_id,
                repo_type="model",
                token=self.config.hf_token,
                commit_message=f"Publish {spec.display_name} GGUF MTP artifacts",
            )
        except Exception as exc:
            raise PipelineError(f"Failed uploading {spec.display_name}: {exc}") from exc
        self.event("success", f"Uploaded Hugging Face model repository: {repo_id}", model=spec.key, stage=stage)

    def _run(self, command: list[str], *, model: str | None = None, stage: str | None = None) -> None:
        safe = " ".join(command)
        self.event("command", f"$ {safe}", model=model, stage=stage)
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )
        assert process.stdout is not None
        for line in process.stdout:
            clean = line.rstrip()
            if clean:
                self.event("log", clean, model=model, stage=stage)
        result = process.wait()
        if result != 0:
            raise PipelineError(f"Command failed with exit code {result}: {safe}")

    @staticmethod
    def _capture(command: Iterable[str]) -> str:
        try:
            return subprocess.check_output(list(command), text=True, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as exc:
            raise PipelineError(exc.output.strip() or "Command failed") from exc


def verify_all(output_root: Path) -> dict[str, list[str]]:
    results: dict[str, list[str]] = {}
    for spec in MODEL_REGISTRY.values():
        folder = output_root / spec.publish_folder
        if folder.exists():
            results[spec.key] = verify_publish_repository(folder)
    return results
