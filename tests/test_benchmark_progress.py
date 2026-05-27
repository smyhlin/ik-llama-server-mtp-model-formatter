import json
from pathlib import Path

import ik_mtp_formatter.benchmark as benchmark


class FakeProcess:
    def __init__(self, *_args, **_kwargs):
        self.returncode = None

    def terminate(self):
        self.returncode = 0

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def kill(self):
        self.returncode = -9


def _plan(tmp_path: Path) -> Path:
    plan = {
        "model": {"key": "e2b", "target_gguf_repository": "target", "target_quant": "Q8_0"},
        "settings": {"completion_tokens": 16},
        "profiles": [
            {"id": "mtp", "label": "MTP q8", "assistant_format": "q8_0", "draft_max": 1, "args": []},
        ],
    }
    path = tmp_path / "benchmark_plan.json"
    path.write_text(json.dumps(plan))
    return path


def test_benchmark_emits_live_phase_and_throughput_events(monkeypatch, tmp_path: Path) -> None:
    server = tmp_path / "llama-server"
    server.write_text("placeholder")
    events: list[dict] = []
    monkeypatch.setattr(benchmark.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(benchmark, "_wait_for_server", lambda *_args, **_kwargs: 2.5)
    monkeypatch.setattr(
        benchmark,
        "_request_completion",
        lambda **_kwargs: {"elapsed_seconds": 1.0, "completion_tokens": 10, "wall_tokens_per_second": 10.0},
    )

    benchmark.execute_benchmark_plan(
        plan_path=_plan(tmp_path),
        llama_server=server,
        prompts=("prompt",),
        repetitions=2,
        warmup_requests=1,
        emit=events.append,
    )

    kinds = [event["kind"] for event in events]
    assert kinds[0] == "benchmark_start"
    assert "profile_start" in kinds
    assert "server_ready" in kinds
    assert kinds.count("measurement_completed") == 2
    completed = next(event for event in events if event["kind"] == "profile_completed")
    assert completed["average_tokens_per_second"] == 10.0
    final = events[-1]
    assert final["kind"] == "benchmark_completed"
    assert final["selected_profile"]["selected_profile_id"] == "mtp"
