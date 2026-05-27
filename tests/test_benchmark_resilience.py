import json
from pathlib import Path

import ik_mtp_formatter.benchmark as benchmark


class RunningProcess:
    def poll(self):
        return None


def test_wait_for_server_retries_transient_connection_reset(monkeypatch, tmp_path: Path) -> None:
    events = iter([ConnectionResetError(104, "reset"), object()])

    class HealthResponse:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return False

    def fake_urlopen(_request, timeout=0):
        event = next(events)
        if isinstance(event, Exception):
            raise event
        return HealthResponse()

    monkeypatch.setattr(benchmark.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(benchmark.time, "sleep", lambda _seconds: None)
    benchmark._wait_for_server(RunningProcess(), 8090, 10, tmp_path / "server.log")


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


def test_failed_profile_is_recorded_and_next_profile_can_win(monkeypatch, tmp_path: Path) -> None:
    plan = {
        "model": {"key": "e2b", "target_gguf_repository": "target", "target_quant": "Q8_0"},
        "settings": {"completion_tokens": 16},
        "profiles": [
            {"id": "bad", "label": "bad bf16", "assistant_format": "bf16", "draft_max": 1, "args": []},
            {"id": "good", "label": "good q8", "assistant_format": "q8_0", "draft_max": 1, "args": []},
        ],
    }
    plan_path = tmp_path / "benchmark_plan.json"
    plan_path.write_text(json.dumps(plan))
    server = tmp_path / "llama-server"
    server.write_text("placeholder")
    calls = iter([benchmark.BenchmarkError("model load failed"), None])

    def fake_wait(*_args, **_kwargs):
        error = next(calls)
        if error:
            raise error

    monkeypatch.setattr(benchmark.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(benchmark, "_wait_for_server", fake_wait)
    monkeypatch.setattr(benchmark, "_request_completion", lambda **_kwargs: {"elapsed_seconds": 1.0, "completion_tokens": 10, "wall_tokens_per_second": 10.0})

    results_json, _ = benchmark.execute_benchmark_plan(
        plan_path=plan_path, llama_server=server, prompts=("test",), warmup_requests=0
    )
    result = json.loads(results_json.read_text())
    assert result["failures"][0]["profile_id"] == "bad"
    assert result["measurements"][0]["profile_id"] == "good"
    recommended = json.loads((tmp_path / "recommended_serve_profile.json").read_text())
    assert recommended["selected_profile_id"] == "good"
