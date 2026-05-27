from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .benchmark import BenchmarkError, ProgressSink, execute_benchmark_plan, write_benchmark_bundle
from .config import PipelineConfig
from .hardware import detect_hardware
from .models import FORMAT_LABELS, MODEL_REGISTRY, ModelSpec
from .publish import verify_publish_repository, write_publish_repository
from .targets import dry_run_selection, fetch_target_catalogue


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
    def __init__(
        self, config: PipelineConfig, emit: EventSink | None = None, benchmark_progress: ProgressSink | None = None
    ) -> None:
        config.validate()
        self.config = config
        self.emit = emit or (lambda event: None)
        self.benchmark_progress = benchmark_progress
        self.converter_dir = config.converter_source_dir or (config.work_root / "ik_llama.cpp")
        self.converter_venv_dir = config.converter_venv_dir or (config.work_root / ".venvs" / "ik-gguf-converter")
        self.converter_python: Path | None = None
        self.sources_dir = config.work_root / "sources"
        self.targets_dir = config.work_root / "benchmark-targets"
        self.converter_commit: str | None = None

    def event(self, kind: str, message: str, *, model: str | None = None, stage: str | None = None) -> None:
        self.emit(PipelineEvent(kind=kind, message=message, model=model, stage=stage))

    def run(self) -> list[Path]:
        self.config.work_root.mkdir(parents=True, exist_ok=True)
        self.config.output_root.mkdir(parents=True, exist_ok=True)
        self.config.benchmark_root.mkdir(parents=True, exist_ok=True)
        built: list[Path] = []
        self.event("info", f"Starting stages: {', '.join(self.config.stages)}")

        if "download" in self.config.stages:
            for key in self.config.models:
                self.download_source(MODEL_REGISTRY[key])

        if "optimize" in self.config.stages:
            if not self.config.force and self._all_requested_assistant_artifacts_exist():
                self.event(
                    "info",
                    "All requested assistant GGUF artifacts already exist; skipping converter setup and rebuild. "
                    "Use --force to regenerate them.",
                    stage="optimize",
                )
                built.extend(self.publish_folder(MODEL_REGISTRY[key]) for key in self.config.models)
            else:
                self.prepare_converter()
                for key in self.config.models:
                    built.append(self.optimize_model(MODEL_REGISTRY[key]))

        if "target_download" in self.config.stages:
            for key in self.config.models:
                self.download_target_gguf(MODEL_REGISTRY[key])

        if "benchmark" in self.config.stages:
            for key in self.config.models:
                built.append(self.prepare_benchmark(MODEL_REGISTRY[key]))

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

    def target_folder(self, spec: ModelSpec) -> Path:
        return self.targets_dir / spec.key / self.config.target_quants[spec.key]

    def target_metadata_path(self, spec: ModelSpec) -> Path:
        return self.target_folder(spec) / ".ik_mtp_target.json"

    @staticmethod
    def _has_gguf_magic(path: Path) -> bool:
        """Return True only for a real GGUF container, never a dry-run placeholder."""
        if not path.is_file() or path.stat().st_size < 4:
            return False
        try:
            with path.open("rb") as handle:
                return handle.read(4) == b"GGUF"
        except OSError:
            return False

    def _assistant_artifact_is_reusable(self, path: Path) -> bool:
        if self.config.dry_run:
            return path.is_file() and path.stat().st_size > 0
        return self._has_gguf_magic(path)

    def _all_requested_assistant_artifacts_exist(self) -> bool:
        return all(
            self._assistant_artifact_is_reusable(
                self.publish_folder(MODEL_REGISTRY[key])
                / MODEL_REGISTRY[key].artifact_filename(output_format)
            )
            for key in self.config.models
            for output_format in self.config.formats
        )

    def download_source(self, spec: ModelSpec) -> Path:
        stage = "download"
        folder = self.source_folder(spec)
        folder.mkdir(parents=True, exist_ok=True)
        self.event(
            "stage", f"Hugging Face assistant snapshot: {spec.assistant_repo}", model=spec.key, stage=stage
        )
        metadata_path = self.source_metadata_path(spec)
        if metadata_path.exists() and not self.config.force and any(folder.glob("*.safetensors")):
            metadata = self._read_json(metadata_path)
            self.event(
                "info",
                f"Reusing downloaded assistant snapshot pinned at {str(metadata.get('commit', 'unknown'))[:12]}.",
                model=spec.key,
                stage=stage,
            )
            return folder
        if self.config.dry_run:
            metadata = {
                "repository": spec.assistant_repo,
                "revision_requested": self.config.source_revision,
                "commit": "DRY_RUN_SOURCE_COMMIT",
            }
            self.source_metadata_path(spec).write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
            self.event("success", "Dry-run assistant snapshot prepared.", model=spec.key, stage=stage)
            return folder
        try:
            from huggingface_hub import HfApi, snapshot_download

            api = HfApi(token=self.config.hf_token)
            info = api.model_info(
                repo_id=spec.assistant_repo, revision=self.config.source_revision, token=self.config.hf_token
            )
            snapshot_download(
                repo_id=spec.assistant_repo,
                revision=info.sha,
                local_dir=str(folder),
                token=self.config.hf_token,
            )
        except Exception as exc:
            raise PipelineError(f"Failed downloading {spec.assistant_repo}: {exc}") from exc
        metadata = {
            "repository": spec.assistant_repo,
            "revision_requested": self.config.source_revision,
            "commit": info.sha,
        }
        self.source_metadata_path(spec).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        self.event("success", f"Pinned assistant source commit {info.sha}", model=spec.key, stage=stage)
        return folder

    def read_source_metadata(self, spec: ModelSpec) -> dict[str, str]:
        path = self.source_metadata_path(spec)
        if not path.exists():
            raise PipelineError(
                f"No downloaded assistant metadata for {spec.key}. Include the download stage before optimize."
            )
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PipelineError(f"Damaged source metadata file: {path}") from exc

    def download_target_gguf(self, spec: ModelSpec) -> Path:
        stage = "target_download"
        quant = self.config.target_quants[spec.key]
        folder = self.target_folder(spec)
        metadata_path = self.target_metadata_path(spec)
        folder.mkdir(parents=True, exist_ok=True)
        self.event(
            "stage",
            f"Benchmark target GGUF: {spec.target_gguf_repo} / {quant}",
            model=spec.key,
            stage=stage,
        )
        if metadata_path.exists() and not self.config.force:
            metadata = self._read_json(metadata_path)
            existing = [folder / path for path in metadata.get("files", [])]
            if existing and all(path.is_file() for path in existing):
                self.event(
                    "info",
                    f"Reusing downloaded target {quant} ({len(existing)} file(s)).",
                    model=spec.key,
                    stage=stage,
                )
                return folder
        if self.config.dry_run:
            selection = dry_run_selection(spec, quant)
            target_commit = "DRY_RUN_TARGET_COMMIT"
            for remote_file in selection.files:
                target_path = folder / remote_file
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_bytes(f"DRY RUN TARGET GGUF {spec.target_gguf_repo} {quant}\n".encode())
        else:
            try:
                from huggingface_hub import snapshot_download

                catalogue, target_commit = fetch_target_catalogue(
                    spec,
                    revision=self.config.target_revision,
                    token=self.config.hf_token,
                )
                if quant not in catalogue:
                    choices = ", ".join(catalogue)
                    raise PipelineError(
                        f"Quant {quant} is not available for {spec.key}. Available: {choices}"
                    )
                selection = catalogue[quant]
                snapshot_download(
                    repo_id=spec.target_gguf_repo,
                    revision=target_commit,
                    allow_patterns=list(selection.files),
                    local_dir=str(folder),
                    token=self.config.hf_token,
                )
            except PipelineError:
                raise
            except Exception as exc:
                raise PipelineError(
                    f"Failed downloading target GGUF {spec.target_gguf_repo} / {quant}: {exc}"
                ) from exc
        metadata = {
            "repository": spec.target_gguf_repo,
            "target_model": spec.target_repo,
            "revision_requested": self.config.target_revision,
            "commit": target_commit,
            "quant": selection.quant,
            "split": selection.split,
            "files": list(selection.files),
            "primary_file": selection.primary_remote_file,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        self.event(
            "success",
            f"Target {quant} ready ({len(selection.files)} GGUF file(s)); primary: {selection.primary_remote_file}",
            model=spec.key,
            stage=stage,
        )
        return folder

    def read_target_metadata(self, spec: ModelSpec) -> dict[str, object]:
        path = self.target_metadata_path(spec)
        if not path.exists():
            raise PipelineError(
                f"No downloaded target GGUF metadata for {spec.key}/{self.config.target_quants[spec.key]}. "
                "Include target_download before benchmark."
            )
        metadata = self._read_json(path)
        primary = self.target_folder(spec) / str(metadata.get("primary_file", ""))
        if not primary.is_file():
            raise PipelineError(f"Target GGUF primary file is missing: {primary}")
        return metadata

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
        self.converter_commit = self._capture(
            ["git", "-C", str(self.converter_dir), "rev-parse", "HEAD"]
        ).strip()
        self.converter_python = Path(sys.executable)
        if self.config.install_converter_requirements:
            requirements = self.converter_dir / "requirements.txt"
            if requirements.exists():
                self.converter_python = self._prepare_converter_environment(requirements, stage)
        self.event("success", f"Converter commit {self.converter_commit}", stage=stage)

    def _converter_requirements_fingerprint(self, requirements: Path) -> str:
        """Hash root and nested converter pins plus environment setup policy.

        ik_llama.cpp keeps package indexes and many pins in nested files referenced by
        requirements.txt. Hashing only the root file caused stale/incomplete converter
        environments to be reused after upstream dependency changes.
        """
        candidates = [requirements]
        nested = requirements.parent / "requirements"
        if nested.is_dir():
            candidates.extend(sorted(nested.rglob("*.txt")))
        digest = hashlib.sha256(b"converter-env-v3;uv-index-strategy=unsafe-first-match\n")
        for candidate in candidates:
            digest.update(str(candidate.relative_to(requirements.parent)).encode("utf-8"))
            digest.update(b"\0")
            digest.update(candidate.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    def _prepare_converter_environment(self, requirements: Path, stage: str) -> Path:
        """Create a clean converter-only uv environment and never pollute the app venv."""
        python = self.converter_venv_dir / "bin" / "python"
        stamp = self.converter_venv_dir / ".requirements.sha256"
        digest = self._converter_requirements_fingerprint(requirements)
        if python.exists() and stamp.exists() and stamp.read_text(encoding="utf-8").strip() == digest:
            self.event("info", f"Reusing isolated converter environment: {self.converter_venv_dir}", stage=stage)
            return python

        self.converter_venv_dir.parent.mkdir(parents=True, exist_ok=True)
        uv = shutil.which("uv")
        if self.converter_venv_dir.exists():
            self.event("info", f"Resetting stale/incomplete converter environment: {self.converter_venv_dir}", stage=stage)
            shutil.rmtree(self.converter_venv_dir)

        if uv:
            self.event("info", "Creating fresh isolated converter environment with uv.", stage=stage)
            self._run([uv, "venv", "--python", sys.executable, str(self.converter_venv_dir)], stage=stage)
            uv_install = [
                uv, "pip", "install", "--link-mode", "copy",
                "--index-strategy", "unsafe-first-match",
                "--python", str(python), "-q", "-r", str(requirements),
            ]
            self.event(
                "info",
                "Installing converter dependencies with compatible multi-index resolution for upstream PyTorch wheels.",
                stage=stage,
            )
            try:
                self._run(uv_install, stage=stage)
            except Exception:
                shutil.rmtree(self.converter_venv_dir, ignore_errors=True)
                raise
        else:
            self.event(
                "info",
                "Creating fresh isolated converter environment; install uv for faster dependency setup.",
                stage=stage,
            )
            self._run([sys.executable, "-m", "venv", str(self.converter_venv_dir)], stage=stage)
            try:
                self._run([str(python), "-m", "pip", "install", "-q", "-r", str(requirements)], stage=stage)
            except Exception:
                shutil.rmtree(self.converter_venv_dir, ignore_errors=True)
                raise
        stamp.write_text(digest + "\n", encoding="utf-8")
        return python

    def optimize_model(self, spec: ModelSpec) -> Path:
        stage = "optimize"
        source = self.source_folder(spec)
        metadata = self.read_source_metadata(spec)
        repo_folder = self.publish_folder(spec)
        repo_folder.mkdir(parents=True, exist_ok=True)
        if self.converter_commit is None:
            raise PipelineError("Converter was not prepared before optimization.")
        self.event("stage", f"Building assistant GGUFs: {spec.display_name}", model=spec.key, stage=stage)
        for output_format in self.config.formats:
            artifact = repo_folder / spec.artifact_filename(output_format)
            if artifact.exists() and not self.config.force:
                if self._assistant_artifact_is_reusable(artifact):
                    self.event("info", f"Reusing existing {artifact.name}", model=spec.key, stage=stage)
                    continue
                self.event(
                    "warning",
                    f"Discarding invalid/non-GGUF artifact {artifact.name}; rebuilding it (likely a previous dry-run placeholder).",
                    model=spec.key,
                    stage=stage,
                )
                artifact.unlink(missing_ok=True)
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
                converter_python = self.converter_python or Path(sys.executable)
                self._run(
                    [
                        str(converter_python),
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
                if not self._has_gguf_magic(partial):
                    partial.unlink(missing_ok=True)
                    raise PipelineError(f"Converter output is not a valid GGUF container: {artifact}")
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
        self.event(
            "success", f"HF-ready assistant repository folder: {repo_folder}", model=spec.key, stage=stage
        )
        return repo_folder

    def prepare_benchmark(self, spec: ModelSpec) -> Path:
        stage = "benchmark"
        target_metadata = self.read_target_metadata(spec)
        target_path = (self.target_folder(spec) / str(target_metadata["primary_file"])).resolve()
        assistant_folder = self.publish_folder(spec).resolve()
        assistant_files = {
            fmt: assistant_folder / spec.artifact_filename(fmt)
            for fmt in self.config.formats
            if (assistant_folder / spec.artifact_filename(fmt)).is_file()
        }
        if not assistant_files:
            raise PipelineError(
                f"No built assistant GGUF exists for {spec.key}; run download + optimize first."
            )
        if not self.config.dry_run:
            invalid_assistants = [path.name for path in assistant_files.values() if not self._has_gguf_magic(path)]
            if invalid_assistants:
                names = ", ".join(invalid_assistants)
                raise PipelineError(
                    f"Invalid assistant GGUF artifact(s) for {spec.key}: {names}. "
                    "These are likely dry-run placeholders. Run the optimize stage again to rebuild real GGUF files."
                )
        self.event(
            "stage",
            f"Preparing MTP benchmark pairing: target {self.config.target_quants[spec.key]} + {', '.join(assistant_files)} assistant",
            model=spec.key,
            stage=stage,
        )
        plan_path = write_benchmark_bundle(
            benchmark_root=self.config.benchmark_root,
            spec=spec,
            target_metadata=target_metadata,
            target_path=target_path,
            target_quant=self.config.target_quants[spec.key],
            assistant_folder=assistant_folder,
            assistant_files=assistant_files,
            draft_max_values=self.config.benchmark_draft_max,
            target_gpu_layers=self.config.target_gpu_layers,
            draft_gpu_layers=self.config.draft_gpu_layers,
            context_size=self.config.context_size,
            benchmark_tokens=self.config.benchmark_tokens,
            include_spec_autotune=self.config.include_spec_autotune,
            hardware_report=detect_hardware().as_json() if not self.config.dry_run else {"dry_run": True},
            runtime_manifest={"llama_server": str(self.config.llama_server)} if self.config.llama_server else None,
        )
        self.event(
            "success", f"Benchmark plan and launch scripts: {plan_path.parent}", model=spec.key, stage=stage
        )
        if self.config.execute_benchmarks and not self.config.dry_run:
            assert self.config.llama_server is not None
            try:
                results_json, _ = execute_benchmark_plan(
                    plan_path=plan_path,
                    llama_server=self.config.llama_server,
                    port=self.config.benchmark_port,
                    repetitions=self.config.benchmark_repetitions,
                    warmup_requests=self.config.benchmark_warmup_requests,
                    continue_on_error=self.config.benchmark_continue_on_error,
                    emit=self.benchmark_progress,
                )
            except BenchmarkError as exc:
                raise PipelineError(str(exc)) from exc
            self.event("success", f"Measured benchmark results: {results_json}", model=spec.key, stage=stage)
        return plan_path.parent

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
        self.event(
            "success", f"Uploaded Hugging Face model repository: {repo_id}", model=spec.key, stage=stage
        )

    def _run(self, command: list[str], *, model: str | None = None, stage: str | None = None) -> None:
        safe = " ".join(command)
        self.event("command", f"$ {safe}", model=model, stage=stage)
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy()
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

    @staticmethod
    def _read_json(path: Path) -> dict[str, object]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PipelineError(f"Damaged metadata file: {path}") from exc


def verify_all(output_root: Path) -> dict[str, list[str]]:
    results: dict[str, list[str]] = {}
    for spec in MODEL_REGISTRY.values():
        folder = output_root / spec.publish_folder
        if folder.exists():
            results[spec.key] = verify_publish_repository(folder)
    return results
