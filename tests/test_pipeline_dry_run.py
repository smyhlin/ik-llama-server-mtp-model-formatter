from pathlib import Path

from ik_mtp_formatter.config import PipelineConfig
from ik_mtp_formatter.models import MODEL_REGISTRY
from ik_mtp_formatter.pipeline import PipelineRunner, verify_all


def test_dry_run_creates_separate_repositories_for_each_model(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        models=tuple(MODEL_REGISTRY),
        formats=("bf16", "q8_0"),
        stages=("download", "optimize"),
        work_root=tmp_path / "work",
        output_root=tmp_path / "outputs",
        dry_run=True,
    )
    PipelineRunner(cfg).run()
    validation = verify_all(cfg.output_root)
    assert set(validation) == set(MODEL_REGISTRY)
    assert all(not issues for issues in validation.values())
    for spec in MODEL_REGISTRY.values():
        folder = cfg.output_root / spec.publish_folder
        assert (folder / spec.artifact_filename("bf16")).exists()
        assert (folder / spec.artifact_filename("q8_0")).exists()
