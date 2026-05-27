from pathlib import Path

from ik_mtp_formatter.config import PipelineConfig
from ik_mtp_formatter.models import MODEL_REGISTRY
from ik_mtp_formatter.pipeline import PipelineRunner
import ik_mtp_formatter.pipeline as pipeline


def config(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        models=("e2b",),
        formats=("q8_0",),
        stages=("optimize",),
        work_root=tmp_path / "work",
        output_root=tmp_path / "outputs",
        benchmark_root=tmp_path / "benchmarks",
    )


def test_cached_artifact_skips_converter_setup_on_auto_rerun(monkeypatch, tmp_path: Path) -> None:
    cfg = config(tmp_path)
    artifact = cfg.output_root / MODEL_REGISTRY["e2b"].publish_folder / MODEL_REGISTRY["e2b"].artifact_filename("q8_0")
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"GGUF" + b"existing gguf")
    runner = PipelineRunner(cfg)
    monkeypatch.setattr(runner, "prepare_converter", lambda: (_ for _ in ()).throw(AssertionError("must skip")))
    built = runner.run()
    assert built == [artifact.parent]


def test_unstamped_existing_converter_venv_is_cleared_and_recreated_with_uv(monkeypatch, tmp_path: Path) -> None:
    cfg = config(tmp_path)
    cfg.converter_venv_dir = tmp_path / "converter"
    runner = PipelineRunner(cfg)
    python = runner.converter_venv_dir / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("stale-binary")
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("numpy==1.0\n")
    commands: list[list[str]] = []

    monkeypatch.setattr(pipeline.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)

    def fake_run(command: list[str], **_kwargs: object) -> None:
        commands.append(command)
        if command[1] == "venv":
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("fresh-binary")

    monkeypatch.setattr(runner, "_run", fake_run)
    returned = runner._prepare_converter_environment(requirements, "optimize")
    assert returned == python
    assert commands[0][1] == "venv"
    assert commands[1][1:3] == ["pip", "install"]
    assert "--index-strategy" in commands[1]
    assert (runner.converter_venv_dir / ".requirements.sha256").exists()
    assert python.read_text() == "fresh-binary"


def test_dry_run_placeholder_is_not_reused_in_real_pipeline(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    artifact = cfg.output_root / MODEL_REGISTRY["e2b"].publish_folder / MODEL_REGISTRY["e2b"].artifact_filename("q8_0")
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"DRY RUN GGUF PLACEHOLDER")
    runner = PipelineRunner(cfg)
    assert runner._all_requested_assistant_artifacts_exist() is False
    assert runner._has_gguf_magic(artifact) is False


def test_real_gguf_magic_is_reusable(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    artifact = cfg.output_root / MODEL_REGISTRY["e2b"].publish_folder / MODEL_REGISTRY["e2b"].artifact_filename("q8_0")
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"GGUF\x03\x00\x00\x00")
    runner = PipelineRunner(cfg)
    assert runner._all_requested_assistant_artifacts_exist() is True


def test_uv_converter_strategy_applies_when_extra_index_is_nested(monkeypatch, tmp_path: Path) -> None:
    cfg = config(tmp_path)
    cfg.converter_venv_dir = tmp_path / "converter"
    runner = PipelineRunner(cfg)
    requirements = tmp_path / "requirements.txt"
    nested = tmp_path / "requirements"
    nested.mkdir()
    requirements.write_text("-r ./requirements/requirements-convert_hf_to_gguf.txt\n")
    (nested / "requirements-convert_hf_to_gguf.txt").write_text(
        "--extra-index-url https://download.pytorch.org/whl/cpu\nrequests>=2.32.3\n"
    )
    commands: list[list[str]] = []
    python = runner.converter_venv_dir / "bin" / "python"
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)

    def fake_run(command: list[str], **_kwargs: object) -> None:
        commands.append(command)
        if command[1] == "venv":
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_text("binary")

    monkeypatch.setattr(runner, "_run", fake_run)
    runner._prepare_converter_environment(requirements, "optimize")
    install_command = commands[1]
    assert "--index-strategy" in install_command
    strategy_index = install_command.index("--index-strategy")
    assert install_command[strategy_index + 1] == "unsafe-first-match"


def test_nested_requirement_change_invalidates_converter_stamp(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    runner = PipelineRunner(cfg)
    requirements = tmp_path / "requirements.txt"
    nested = tmp_path / "requirements"
    nested.mkdir()
    requirements.write_text("-r ./requirements/converter.txt\n")
    pin = nested / "converter.txt"
    pin.write_text("requests==2.32.3\n")
    first = runner._converter_requirements_fingerprint(requirements)
    pin.write_text("requests==2.32.4\n")
    second = runner._converter_requirements_fingerprint(requirements)
    assert first != second
