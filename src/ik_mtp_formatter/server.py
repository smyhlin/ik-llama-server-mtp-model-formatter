from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable


class ServerLaunchError(RuntimeError):
    pass


def load_plan(plan_path: Path) -> dict[str, Any]:
    if not plan_path.exists():
        raise ServerLaunchError(f"Benchmark/server plan not found: {plan_path}")
    return json.loads(plan_path.read_text(encoding="utf-8"))


def select_profile(plan: dict[str, Any], bundle: Path, requested: str = "best") -> dict[str, Any]:
    profiles = plan.get("profiles", [])
    if not profiles:
        raise ServerLaunchError("This plan contains no server profiles.")
    if requested not in {"best", "auto"}:
        for profile in profiles:
            if profile["id"] == requested or (requested == "baseline" and not profile["assistant_format"]):
                return profile
        raise ServerLaunchError(f"Unknown profile: {requested}")
    selected_path = bundle / "recommended_serve_profile.json"
    if selected_path.exists():
        selected = json.loads(selected_path.read_text(encoding="utf-8"))
        selected_id = selected.get("selected_profile_id")
        if selected_id:
            return next(profile for profile in profiles if profile["id"] == selected_id)
    results_path = bundle / "benchmark_results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        measured = [
            item
            for item in results.get("measurements", [])
            if item.get("wall_tokens_per_second") is not None and item.get("assistant_format")
        ]
        if measured:
            best = max(measured, key=lambda item: float(item["wall_tokens_per_second"]))
            return next(profile for profile in profiles if profile["id"] == best["profile_id"])
    mtp = [profile for profile in profiles if profile.get("assistant_format")]
    autotuned = [profile for profile in mtp if profile.get("draft_max") == "autotune"]
    return (autotuned or mtp or profiles)[0]


def build_server_command(
    *,
    llama_server: Path,
    profile: dict[str, Any],
    host: str,
    port: int,
    api_key: str | None,
    webui: str,
) -> list[str]:
    if not llama_server.exists():
        raise ServerLaunchError(f"llama-server not found: {llama_server}")
    command = [str(llama_server), *profile["args"], "--host", host, "--port", str(port), "--webui", webui]
    if api_key:
        command.extend(["--api-key", api_key])
    return command


def serve_plan(
    *,
    plan_path: Path,
    llama_server: Path,
    profile_id: str = "best",
    host: str = "127.0.0.1",
    port: int = 8080,
    api_key: str | None = None,
    webui: str = "auto",
    allow_unauthenticated_network: bool = False,
    emit: Callable[[str], None] = print,
) -> int:
    if host not in {"127.0.0.1", "localhost", "::1"} and not api_key and not allow_unauthenticated_network:
        raise ServerLaunchError(
            "Refusing to expose an unauthenticated API outside localhost. Pass --api-key or explicitly allow it."
        )
    plan = load_plan(plan_path)
    profile = select_profile(plan, plan_path.parent, profile_id)
    command = build_server_command(
        llama_server=llama_server,
        profile=profile,
        host=host,
        port=port,
        api_key=api_key,
        webui=webui,
    )
    safe = command.copy()
    if api_key and "--api-key" in safe:
        safe[safe.index("--api-key") + 1] = "***"
    emit(f"Serving profile: {profile['id']}")
    emit("$ " + " ".join(safe))
    emit(f"OpenAI-compatible endpoint: http://{host}:{port}/v1")
    return subprocess.run(command, check=False).returncode
