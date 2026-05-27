import json
from pathlib import Path

from ik_mtp_formatter.config import PipelineConfig
from ik_mtp_formatter.models import MODEL_REGISTRY
from ik_mtp_formatter.pipeline import PipelineRunner, verify_all


def test_dry_run_creates_assistant_repos_targets_and_benchmark_bundles(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        models=tuple(MODEL_REGISTRY),
        formats=("bf16", "q8_0"),
        stages=("download", "optimize", "target_download", "benchmark"),
        target_quants={"e2b": "Q8_0", "e4b": "Q5_K_M", "26b-a4b": "Q4_K_M", "31b": "IQ3_M"},
        work_root=tmp_path / "work",
        output_root=tmp_path / "outputs",
        benchmark_root=tmp_path / "benchmarks",
        dry_run=True,
    )
    PipelineRunner(cfg).run()
    validation = verify_all(cfg.output_root)
    assert set(validation) == set(MODEL_REGISTRY)
    assert all(not issues for issues in validation.values())
    for key, spec in MODEL_REGISTRY.items():
        folder = cfg.output_root / spec.publish_folder
        assert (folder / spec.artifact_filename("bf16")).exists()
        assert (folder / spec.artifact_filename("q8_0")).exists()
        assert not list(folder.glob(f"*{cfg.target_quants[key]}*TARGET*"))
        metadata = json.loads(
            (
                cfg.work_root / "benchmark-targets" / key / cfg.target_quants[key] / ".ik_mtp_target.json"
            ).read_text()
        )
        assert metadata["repository"] == spec.target_gguf_repo
        plan = json.loads((cfg.benchmark_root / key / "benchmark_plan.json").read_text())
        assert plan["model"]["target_quant"] == cfg.target_quants[key]
        assert (
            len(plan["profiles"]) == 9
        )  # baseline + two assistant formats × (three draft-max values + autotune)
        assert (cfg.benchmark_root / key / "serve_profile.sh").exists()
