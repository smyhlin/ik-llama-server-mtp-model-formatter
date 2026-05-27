from __future__ import annotations

import datetime as dt
import json
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence

from . import __version__
from .models import ModelSpec


class BenchmarkError(RuntimeError):
    pass


DEFAULT_BENCHMARK_PROMPTS: tuple[str, ...] = (
    "Explain multi-token prediction in two concise paragraphs.",
    "Write a Python function that returns unique strings while preserving order, then explain it briefly.",
    "Translate 'I almost missed the train, but it arrived late too.' into Ukrainian and explain the nuance.",
)


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def build_profiles(
    *,
    spec: ModelSpec,
    target_path: Path,
    target_quant: str,
    assistant_folder: Path,
    assistant_files: dict[str, Path],
    draft_max_values: Iterable[int],
    target_gpu_layers: int,
    draft_gpu_layers: int,
    context_size: int,
    include_spec_autotune: bool,
) -> list[dict[str, Any]]:
    del assistant_folder
    common = [
        "--model",
        str(target_path),
        "-c",
        str(context_size),
        "-ngl",
        str(target_gpu_layers),
        "--jinja",
    ]
    profiles: list[dict[str, Any]] = [
        {
            "id": f"{spec.key}-{target_quant.lower()}-baseline",
            "label": f"{spec.target_family} {target_quant} without MTP",
            "assistant_format": None,
            "draft_max": None,
            "args": common,
        }
    ]
    for output_format, assistant_path in assistant_files.items():
        for draft_max in draft_max_values:
            profiles.append(
                {
                    "id": f"{spec.key}-{target_quant.lower()}-mtp-{output_format}-d{draft_max}",
                    "label": (
                        f"{spec.target_family} {target_quant} + {output_format.upper()} assistant, "
                        f"draft-max={draft_max}"
                    ),
                    "assistant_format": output_format,
                    "draft_max": draft_max,
                    "args": common
                    + [
                        "--spec-type",
                        "mtp",
                        "-md",
                        str(assistant_path),
                        "-ngld",
                        str(draft_gpu_layers),
                        "--draft-max",
                        str(draft_max),
                        "--draft-p-min",
                        "0.0",
                    ],
                }
            )
        if include_spec_autotune:
            profiles.append(
                {
                    "id": f"{spec.key}-{target_quant.lower()}-mtp-{output_format}-autotune",
                    "label": f"{spec.target_family} {target_quant} + {output_format.upper()} assistant, spec-autotune",
                    "assistant_format": output_format,
                    "draft_max": "autotune",
                    "args": common
                    + [
                        "--spec-type",
                        "mtp",
                        "-md",
                        str(assistant_path),
                        "-ngld",
                        str(draft_gpu_layers),
                        "--draft-p-min",
                        "0.0",
                        "--spec-autotune",
                    ],
                }
            )
    return profiles


def write_benchmark_bundle(
    *,
    benchmark_root: Path,
    spec: ModelSpec,
    target_metadata: dict[str, Any],
    target_path: Path,
    target_quant: str,
    assistant_folder: Path,
    assistant_files: dict[str, Path],
    draft_max_values: Iterable[int],
    target_gpu_layers: int,
    draft_gpu_layers: int,
    context_size: int,
    benchmark_tokens: int,
    include_spec_autotune: bool,
    hardware_report: dict[str, Any] | None = None,
    runtime_manifest: dict[str, Any] | None = None,
) -> Path:
    bundle = benchmark_root / spec.key
    bundle.mkdir(parents=True, exist_ok=True)
    profiles = build_profiles(
        spec=spec,
        target_path=target_path,
        target_quant=target_quant,
        assistant_folder=assistant_folder,
        assistant_files=assistant_files,
        draft_max_values=draft_max_values,
        target_gpu_layers=target_gpu_layers,
        draft_gpu_layers=draft_gpu_layers,
        context_size=context_size,
        include_spec_autotune=include_spec_autotune,
    )
    plan: dict[str, Any] = {
        "tool": {"name": "ik-llama-server-mtp-model-formatter", "version": __version__},
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": {
            "key": spec.key,
            "target_model": spec.target_repo,
            "target_gguf_repository": spec.target_gguf_repo,
            "target_quant": target_quant,
            "target_files": target_metadata.get("files", []),
            "target_local_model_path": str(target_path),
            "assistant_source": spec.assistant_repo,
            "assistant_repository_folder": str(assistant_folder),
        },
        "settings": {
            "context_size": context_size,
            "completion_tokens": benchmark_tokens,
            "target_gpu_layers": target_gpu_layers,
            "draft_gpu_layers": draft_gpu_layers,
            "draft_max_values": list(draft_max_values),
            "include_spec_autotune": include_spec_autotune,
        },
        "hardware": hardware_report,
        "runtime": runtime_manifest,
        "profiles": profiles,
    }
    plan_path = bundle / "benchmark_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    _write_launch_scripts(bundle, plan)
    _write_bundle_readme(bundle, plan)
    return plan_path


def _write_launch_scripts(bundle: Path, plan: dict[str, Any]) -> None:
    bash: list[str] = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'SERVER="${LLAMA_SERVER:-./build/bin/llama-server}"',
        'PORT="${PORT:-8090}"',
        'PROFILE="${1:-baseline}"',
        'case "$PROFILE" in',
    ]
    powershell: list[str] = [
        "param(",
        "  [string]$Profile = 'baseline',",
        "  [string]$Server = './build/bin/llama-server',",
        "  [int]$Port = 8090",
        ")",
        "$ErrorActionPreference = 'Stop'",
        "switch ($Profile) {",
    ]
    for index, profile in enumerate(plan["profiles"]):
        alias = "baseline" if index == 0 else profile["id"]
        args = list(profile["args"]) + ["--host", "127.0.0.1", "--port", "$PORT"]
        bash_args = " ".join(shlex.quote(value) if value != "$PORT" else '"$PORT"' for value in args)
        bash.append(f'  {shlex.quote(alias)}) exec "$SERVER" {bash_args} ;; # {profile["label"]}')
        ps_args = list(profile["args"]) + ["--host", "127.0.0.1", "--port", "$Port"]
        ps_rendered = ", ".join(_ps_quote(value) if value != "$Port" else "$Port" for value in ps_args)
        powershell.append(f"  {_ps_quote(alias)} {{ & $Server @({ps_rendered}); break }} # {profile['label']}")
    bash.extend(['  *) echo "Unknown profile: $PROFILE" >&2; exit 2 ;;', "esac", ""])
    powershell.extend(['  default { throw "Unknown profile: $Profile" }', "}", ""])
    bash_path = bundle / "serve_profile.sh"
    bash_path.write_text("\n".join(bash), encoding="utf-8")
    bash_path.chmod(0o755)
    (bundle / "serve_profile.ps1").write_text("\n".join(powershell), encoding="utf-8")


def _write_bundle_readme(bundle: Path, plan: dict[str, Any]) -> None:
    target = plan["model"]
    profile_rows = "\n".join(
        f"| `{profile['id']}` | {profile['assistant_format'] or 'none'} | {profile['draft_max'] or '-'} |"
        for profile in plan["profiles"]
    )
    (bundle / "README.md").write_text(
        f"""# MTP benchmark bundle — {target['key']}\n\nTarget GGUF: `{target['target_gguf_repository']}` / `{target['target_quant']}`\n\nThis folder is local benchmark state. It is deliberately separate from the Hugging Face-ready assistant repository.\n\n## Profiles\n\n| Profile ID | Assistant format | `--draft-max` |\n|---|---:|---:|\n{profile_rows}\n\n## Measured benchmark\n\n```bash\nik-mtp-formatter bench-run --plan {bundle / 'benchmark_plan.json'} --llama-server /path/to/llama-server --repetitions 2\n```\n\nAfter the sweep, `recommended_serve_profile.json` identifies the fastest measured MTP profile.\n\n## Start local API endpoint\n\n```bash\nik-mtp-formatter serve --plan {bundle / 'benchmark_plan.json'} --llama-server /path/to/llama-server --profile best\n```\n\nThe endpoint defaults to localhost only; add an API key before binding to another network interface.\n""",
        encoding="utf-8",
    )


def execute_benchmark_plan(
    *,
    plan_path: Path,
    llama_server: Path,
    port: int = 8090,
    startup_timeout: int = 600,
    repetitions: int = 1,
    prompt: str | None = None,
    prompts: Sequence[str] | None = None,
    warmup_requests: int = 1,
    continue_on_error: bool = True,
) -> tuple[Path, Path]:
    if not plan_path.exists():
        raise BenchmarkError(f"Benchmark plan not found: {plan_path}")
    if not llama_server.exists():
        raise BenchmarkError(f"llama-server executable not found: {llama_server}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    bundle = plan_path.parent
    log_dir = bundle / "logs"
    log_dir.mkdir(exist_ok=True)
    # A previous winning profile must never survive a later run in which all MTP profiles fail.
    (bundle / "recommended_serve_profile.json").unlink(missing_ok=True)
    selected_prompts = tuple(prompts or ((prompt,) if prompt else DEFAULT_BENCHMARK_PROMPTS))
    measurements: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for profile in plan["profiles"]:
        log_path = log_dir / f"{profile['id']}.log"
        command = [str(llama_server), *profile["args"], "--host", "127.0.0.1", "--port", str(port)]
        profile_error: str | None = None
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, text=True)
            try:
                _wait_for_server(process, port, startup_timeout, log_path)
                for _ in range(max(0, warmup_requests)):
                    _request_completion(
                        port=port,
                        prompt=selected_prompts[0],
                        max_tokens=min(32, int(plan["settings"]["completion_tokens"])),
                    )
                for prompt_index, test_prompt in enumerate(selected_prompts, start=1):
                    for repetition in range(1, repetitions + 1):
                        measurement = _request_completion(
                            port=port,
                            prompt=test_prompt,
                            max_tokens=int(plan["settings"]["completion_tokens"]),
                        )
                        measurement.update(
                            {
                                "profile_id": profile["id"],
                                "label": profile["label"],
                                "assistant_format": profile["assistant_format"],
                                "draft_max": profile["draft_max"],
                                "prompt_index": prompt_index,
                                "repetition": repetition,
                                "command": command,
                                "log": str(log_path),
                            }
                        )
                        measurements.append(measurement)
            except BenchmarkError as exc:
                profile_error = str(exc)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
        diagnostics = _extract_log_diagnostics(log_path)
        for measurement in measurements:
            if measurement["profile_id"] == profile["id"]:
                measurement["runtime_diagnostics"] = diagnostics
        if profile_error:
            failure = {
                "profile_id": profile["id"],
                "label": profile["label"],
                "assistant_format": profile["assistant_format"],
                "error": profile_error,
                "log": str(log_path),
                "log_tail": _tail_log(log_path),
                "runtime_diagnostics": diagnostics,
            }
            failures.append(failure)
            if not continue_on_error:
                raise BenchmarkError(f"{profile_error}; inspect {log_path}")
    result = {
        "plan": str(plan_path),
        "llama_server": str(llama_server),
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "repetitions": repetitions,
        "warmup_requests": warmup_requests,
        "prompts": list(selected_prompts),
        "measurements": measurements,
        "failures": failures,
    }
    results_json = bundle / "benchmark_results.json"
    results_md = bundle / "benchmark_summary.md"
    results_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    results_md.write_text(_render_results_markdown(plan, measurements, failures), encoding="utf-8")
    _write_recommended_profile(bundle, plan, measurements)
    if not measurements:
        first = failures[0]["error"] if failures else "No completed measurements were recorded."
        raise BenchmarkError(f"No benchmark profile completed. {first} Report: {results_md}")
    return results_json, results_md


def _wait_for_server(process: subprocess.Popen[str], port: int, timeout: int, log_path: Path) -> None:
    deadline = time.monotonic() + timeout
    health = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise BenchmarkError(f"llama-server exited during model load; inspect {log_path}")
        try:
            with urllib.request.urlopen(health, timeout=2) as response:
                if 200 <= response.status < 300:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            # A server loading large CUDA/GGUF models may accept and reset a probe connection
            # before its HTTP health endpoint is fully ready. Retry while the process remains alive.
            time.sleep(1)
    raise BenchmarkError(f"Timed out waiting for llama-server; inspect {log_path}")


def _request_completion(*, port: int, prompt: str, max_tokens: int) -> dict[str, Any]:
    payload = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            body = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise BenchmarkError(f"Benchmark request failed: {exc}") from exc
    elapsed = time.monotonic() - start
    completion_tokens = body.get("usage", {}).get("completion_tokens")
    throughput = completion_tokens / elapsed if completion_tokens else None
    return {
        "elapsed_seconds": round(elapsed, 4),
        "completion_tokens": completion_tokens,
        "wall_tokens_per_second": round(throughput, 4) if throughput is not None else None,
    }


def _tail_log(log_path: Path, lines: int = 40) -> list[str]:
    if not log_path.exists():
        return []
    return log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]


def _extract_log_diagnostics(log_path: Path) -> dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    relevant = [line.strip() for line in text.splitlines() if re.search(r"mtp|spec|draft|accept", line, re.I)]
    acceptance = None
    for line in relevant:
        match = re.search(r"accept(?:ance|ed)?[^0-9]*(\d+(?:\.\d+)?)\s*%", line, re.I)
        if match:
            acceptance = float(match.group(1))
    return {"acceptance_percent": acceptance, "relevant_log_lines": relevant[-20:]}


def _write_recommended_profile(bundle: Path, plan: dict[str, Any], measurements: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[float]] = {}
    for entry in measurements:
        speed = entry.get("wall_tokens_per_second")
        if speed is not None and entry.get("assistant_format"):
            grouped.setdefault(entry["profile_id"], []).append(float(speed))
    if not grouped:
        return
    averages = {key: mean(values) for key, values in grouped.items()}
    profile_id = max(averages, key=averages.get)
    profile = next(item for item in plan["profiles"] if item["id"] == profile_id)
    output = {
        "selected_profile_id": profile_id,
        "average_wall_tokens_per_second": round(averages[profile_id], 4),
        "profile": profile,
        "all_mtp_profile_average_wall_tokens_per_second": {key: round(value, 4) for key, value in averages.items()},
    }
    (bundle / "recommended_serve_profile.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


def _render_results_markdown(
    plan: dict[str, Any], measurements: list[dict[str, Any]], failures: list[dict[str, Any]] | None = None
) -> str:
    grouped: dict[str, list[float]] = {}
    for entry in measurements:
        speed = entry.get("wall_tokens_per_second")
        if speed is not None:
            grouped.setdefault(entry["profile_id"], []).append(float(speed))
    rows = "\n".join(
        f"| `{profile}` | {len(values)} | {mean(values):.4f} | {min(values):.4f} | {max(values):.4f} |"
        for profile, values in sorted(grouped.items(), key=lambda item: mean(item[1]), reverse=True)
    )
    failed_rows = "\n".join(
        f"| `{entry['profile_id']}` | {entry['error']} | `{entry['log']}` |" for entry in (failures or [])
    )
    failures_section = (
        "\n## Profiles that failed\n\n| Profile | Error | Log |\n|---|---|---|\n" + failed_rows + "\n"
        if failed_rows
        else ""
    )
    return f"""# MTP benchmark results — {plan['model']['key']}\n\nTarget: `{plan['model']['target_gguf_repository']}` / `{plan['model']['target_quant']}`\n\n| Profile | Requests | Average wall tok/s | Minimum | Maximum |\n|---|---:|---:|---:|---:|\n{rows}\n{failures_section}\nEach profile is warmed once and measured over the same multi-prompt request set. A failing assistant/profile is recorded and skipped so viable profiles can still be compared. The fastest measured MTP profile is saved in `recommended_serve_profile.json` for `ik-mtp-formatter serve --profile best`. Runtime logs are retained for available MTP/speculative diagnostics.\n"""
