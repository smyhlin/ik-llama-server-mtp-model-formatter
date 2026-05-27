from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from .benchmark import BenchmarkError, execute_benchmark_plan
from .config import PipelineConfig, load_dotenv
from .hardware import HardwareProfile, detect_hardware, write_hardware_report
from .models import FORMAT_DESCRIPTIONS, MODEL_REGISTRY, parse_formats, parse_models
from .pipeline import PipelineError, PipelineEvent, PipelineRunner, verify_all
from .recommend import RecommendationSet, recommend_models
from .runtime import (
    RuntimeSetupError,
    build_runtime,
    default_runtime_source,
    dependency_plan,
    find_llama_server,
    run_dependency_plan,
)
from .server import ServerLaunchError, serve_plan
from .targets import fetch_target_catalogue, parse_target_quants
from .ui import run_tui

console = Console()


class BenchmarkConsoleReporter:
    """Live benchmark status renderer for automatic and manual sweeps."""

    def __init__(self, output: Console) -> None:
        self.console = output
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(bar_width=28),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=output,
            transient=False,
            refresh_per_second=8,
        )
        self.started = False
        self.overall_task: int | None = None
        self.profile_task: int | None = None
        self.model_key: str | None = None

    def _start(self) -> None:
        if not self.started:
            self.progress.start()
            self.started = True

    def close(self) -> None:
        if self.started:
            self.progress.stop()
            self.started = False
        self.overall_task = None
        self.profile_task = None

    def emit(self, event: dict[str, Any]) -> None:
        kind = event["kind"]
        if kind == "benchmark_start":
            self.close()
            self._start()
            self.model_key = str(event["model_key"])
            total = int(event["profile_total"])
            requests = int(event["measured_request_total"])
            self.overall_task = self.progress.add_task(
                f"[bold cyan]{self.model_key}[/] profiles · {requests} measured requests", total=total
            )
            self.profile_task = self.progress.add_task("Waiting to start first profile", total=1)
            self.progress.console.print(
                f"[bold cyan]▶ Benchmarking {self.model_key}[/bold cyan]: {total} profiles, "
                f"{event['prompt_count']} prompts × {event['repetitions']} repetitions; "
                f"logs → [dim]{event['bundle']}/logs[/dim]"
            )
            return
        if not self.started:
            return
        assert self.profile_task is not None
        if kind == "profile_start":
            label = event["profile_id"]
            self.progress.reset(
                self.profile_task,
                total=int(event["steps_total"]),
                completed=0,
                description=f"[yellow]Loading[/] [{event['profile_index']}/{event['profile_total']}] {label}",
            )
        elif kind == "phase":
            phase = event.get("phase")
            if phase == "loading":
                elapsed = float(event.get("elapsed_seconds", 0.0))
                self.progress.update(
                    self.profile_task,
                    description=(
                        f"[yellow]Loading[/] [{event['profile_index']}/{event['profile_total']}] "
                        f"{event['profile_id']} · {elapsed:.0f}s · server alive"
                    ),
                )
            elif phase == "warmup":
                self.progress.update(
                    self.profile_task,
                    description=f"[magenta]Warm-up[/] {event['profile_id']} · {event['message']}",
                )
            elif phase == "measuring":
                self.progress.update(
                    self.profile_task,
                    description=f"[cyan]Measuring[/] {event['profile_id']} · {event['message']}",
                )
        elif kind == "server_ready":
            self.progress.update(
                self.profile_task,
                description=f"[green]Loaded[/] {event['profile_id']} in {event['elapsed_seconds']:.1f}s · warming up",
            )
        elif kind == "warmup_completed":
            self.progress.update(self.profile_task, completed=int(event["step_index"]))
        elif kind == "measurement_completed":
            speed = event.get("tokens_per_second")
            average = event.get("average_tokens_per_second")
            rendered = f"{speed:.2f} tok/s" if speed is not None else "no token count"
            avg_rendered = f"avg {average:.2f}" if average is not None else ""
            self.progress.update(
                self.profile_task,
                completed=int(event["step_index"]),
                description=f"[cyan]Measured[/] {event['profile_id']} · {rendered} {avg_rendered}",
            )
        elif kind == "profile_completed":
            self.progress.update(self.profile_task, completed=self.progress.tasks[self.profile_task].total or 1)
            if self.overall_task is not None:
                self.progress.advance(self.overall_task)
            avg = event.get("average_tokens_per_second")
            rate = f"{avg:.2f} tok/s" if avg is not None else "no token count"
            acceptance = event.get("runtime_diagnostics", {}).get("acceptance_percent")
            acceptance_text = f" · accept {acceptance:.2f}%" if acceptance is not None else ""
            self.progress.console.print(
                f"[green]✓ PASS[/green] {event['profile_id']} · {rate}{acceptance_text} · "
                f"{event['request_count']} requests · {event['elapsed_seconds']:.1f}s"
            )
        elif kind == "profile_failed":
            if self.overall_task is not None:
                self.progress.advance(self.overall_task)
            self.progress.update(
                self.profile_task,
                completed=self.progress.tasks[self.profile_task].total or 1,
                description=f"[red]FAILED[/] {event['profile_id']}",
            )
            diagnostic = event.get("diagnostic_summary") or event["error"]
            self.progress.console.print(
                Panel(
                    f"[red]{diagnostic}[/red]\n[dim]Log: {event['log_path']}[/dim]",
                    title=f"✗ FAILED {event['profile_id']}",
                    border_style="red",
                )
            )
        elif kind == "benchmark_completed":
            self.close()
            self._render_leaderboard(event)

    def _render_leaderboard(self, event: dict[str, Any]) -> None:
        grouped: dict[str, list[float]] = {}
        for measurement in event.get("measurements", []):
            speed = measurement.get("wall_tokens_per_second")
            if speed is not None:
                grouped.setdefault(measurement["profile_id"], []).append(float(speed))
        table = Table(title=f"{event['model_key']} benchmark leaderboard")
        table.add_column("Rank", justify="right")
        table.add_column("Profile", style="cyan")
        table.add_column("Requests", justify="right")
        table.add_column("Average tok/s", justify="right")
        table.add_column("Range", justify="right")
        table.add_column("Acceptance", justify="right")
        acceptance_by_profile: dict[str, float] = {}
        for measurement in event.get("measurements", []):
            acceptance = measurement.get("runtime_diagnostics", {}).get("acceptance_percent")
            if acceptance is not None:
                acceptance_by_profile[measurement["profile_id"]] = float(acceptance)
        ordered = sorted(grouped.items(), key=lambda item: mean(item[1]), reverse=True)
        for rank, (profile, speeds) in enumerate(ordered, start=1):
            acceptance = acceptance_by_profile.get(profile)
            acceptance_text = f"{acceptance:.2f}%" if acceptance is not None else "-"
            table.add_row(str(rank), profile, str(len(speeds)), f"{mean(speeds):.2f}", f"{min(speeds):.2f}–{max(speeds):.2f}", acceptance_text)
        if ordered:
            self.console.print(table)
        chosen = event.get("selected_profile")
        if chosen:
            self.console.print(
                f"[bold green]✓ Best MTP API profile:[/bold green] {chosen['selected_profile_id']} "
                f"({chosen['average_wall_tokens_per_second']:.2f} tok/s average)"
            )
        failures = event.get("failures", [])
        if failures:
            self.console.print(f"[yellow]{len(failures)} profile(s) failed; their log paths are recorded in the summary.[/yellow]")
        self.console.print(
            f"[dim]Elapsed: {event['elapsed_seconds']:.1f}s · Summary: {event['result_markdown']} · JSON: {event['result_json']}[/dim]"
        )


def add_shared_pipeline_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", default="all", help="all or comma-separated: e2b,e4b,26b-a4b,31b")
    parser.add_argument("--formats", default="bf16,q8_0", help="assistant outputs: bf16,q8_0")
    parser.add_argument(
        "--target-quants",
        default="",
        help="paired target selections, e.g. e2b=Q4_K_M,e4b=Q5_K_M",
    )
    parser.add_argument("--work-root", type=Path, help="assistant/target download and converter cache directory")
    parser.add_argument("--output-root", type=Path, help="HF-ready assistant repository directory")
    parser.add_argument("--benchmark-root", type=Path, help="benchmark plans and result directory")
    parser.add_argument("--source-revision", help="official assistant HF revision; default is main")
    parser.add_argument("--target-revision", help="Bartowski target GGUF revision; default is main")
    parser.add_argument("--ik-repo", help="ik_llama.cpp Git repository URL")
    parser.add_argument("--ik-ref", help="ik_llama.cpp branch/tag/commit; default is main")
    parser.add_argument("--namespace", help="Hugging Face upload namespace")
    parser.add_argument("--private", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--force", action="store_true", help="replace already-created/downloaded GGUF artifacts")
    parser.add_argument("--no-install-converter-requirements", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="create placeholder model files without downloads")
    parser.add_argument("--draft-max", default="1,2,3", help="benchmark MTP --draft-max sweep values")
    parser.add_argument(
        "--spec-autotune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include ik_llama.cpp --spec-autotune MTP profiles",
    )
    parser.add_argument("--n-gpu-layers", type=int, default=999, help="target model -ngl setting")
    parser.add_argument("--n-gpu-layers-draft", type=int, default=99, help="assistant -ngld setting")
    parser.add_argument("--context-size", type=int, default=4096, help="benchmark context size")
    parser.add_argument("--benchmark-tokens", type=int, default=128, help="generated tokens per request")
    parser.add_argument("--execute-benchmarks", action="store_true", help="execute benchmark after preparation")
    parser.add_argument("--llama-server", type=Path, help="compiled ik_llama.cpp llama-server executable")
    parser.add_argument("--benchmark-port", type=int, default=8090)
    parser.add_argument("--benchmark-repetitions", type=int, default=1)
    parser.add_argument("--warmup-requests", type=int, default=1)


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--work-root", type=Path, default=Path("work"))
    parser.add_argument("--runtime-source", type=Path, help="ik_llama.cpp runtime checkout directory")
    parser.add_argument("--ik-repo", default="https://github.com/ikawrakow/ik_llama.cpp.git")
    parser.add_argument("--ik-ref", default="main")
    parser.add_argument("--clean", action="store_true", help="remove the runtime build tree before compiling")
    parser.add_argument("--jobs", type=int, help="parallel compilation jobs")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="ik-mtp-formatter",
        description="Automated Gemma 4 MTP GGUF formatting, runtime setup, benchmarking and local serving.",
    )
    root.add_argument("--env-file", type=Path, default=Path(".env"), help="environment settings file")
    commands = root.add_subparsers(dest="command")
    commands.add_parser("tui", help="launch the guided terminal UI")
    commands.add_parser("models", help="show assistant and target pairings")

    doctor = commands.add_parser("doctor", help="detect GPU, CUDA/toolchain readiness and safe install actions")
    doctor.add_argument("--json", action="store_true", help="print JSON hardware report")
    doctor.add_argument("--save", type=Path, help="write hardware report JSON")

    setup = commands.add_parser("setup", help="detect and optionally install dependencies and build llama-server")
    setup.add_argument("--install", action="store_true", help="execute missing dependency installation commands")
    setup.add_argument("--build-runtime", action="store_true", help="compile ik_llama.cpp after checks/install")
    add_runtime_args(setup)

    runtime_build = commands.add_parser("runtime-build", help="compile ik_llama.cpp for detected CPU/GPU")
    add_runtime_args(runtime_build)

    targets = commands.add_parser("targets", help="list remotely available Bartowski target quants")
    targets.add_argument("--models", default="all")
    targets.add_argument("--target-revision", default="main")

    recommend = commands.add_parser("recommend", help="auto-select target quant/model from detected GPU VRAM")
    recommend.add_argument("--policy", choices=("quality", "balanced", "speed"), default="balanced")
    recommend.add_argument("--target-revision", default="main")
    recommend.add_argument("--json", action="store_true")

    run = commands.add_parser("run", help="execute a download/build/benchmark/upload pipeline")
    run.add_argument(
        "--stages",
        default="download,optimize",
        help="comma-separated: download,optimize,target_download,benchmark,upload",
    )
    add_shared_pipeline_args(run)

    auto = commands.add_parser("auto-run", help="detect → recommend → build runtime → benchmark automatically")
    auto.add_argument("--policy", choices=("quality", "balanced", "speed"), default="balanced")
    auto.add_argument(
        "--benchmark-all-fits",
        action="store_true",
        help="benchmark every family with a full-GPU-fitting recommendation instead of the preferred family only",
    )
    auto.add_argument("--install-missing", action="store_true", help="install required Ubuntu/WSL build/CUDA packages")
    auto.add_argument("--build-runtime", action=argparse.BooleanOptionalAction, default=True)
    auto.add_argument("--formats", default="q8_0", help="assistant outputs to test: bf16,q8_0")
    auto.add_argument("--work-root", type=Path, default=Path("work"))
    auto.add_argument("--output-root", type=Path, default=Path("outputs"))
    auto.add_argument("--benchmark-root", type=Path, default=Path("benchmarks"))
    auto.add_argument("--runtime-source", type=Path)
    auto.add_argument("--ik-repo", default="https://github.com/ikawrakow/ik_llama.cpp.git")
    auto.add_argument("--ik-ref", default="main")
    auto.add_argument("--source-revision", default="main")
    auto.add_argument("--target-revision", default="main")
    auto.add_argument("--draft-max", default="1,2,3")
    auto.add_argument("--spec-autotune", action=argparse.BooleanOptionalAction, default=True)
    auto.add_argument("--context-size", type=int, default=4096)
    auto.add_argument("--benchmark-tokens", type=int, default=128)
    auto.add_argument("--repetitions", type=int, default=2)
    auto.add_argument("--warmup-requests", type=int, default=1)
    auto.add_argument("--benchmark-port", type=int, default=8090)
    auto.add_argument("--dry-run", action="store_true")
    auto.add_argument("--clean-build", action="store_true", help="force a clean CUDA/runtime rebuild instead of reusing a compatible binary")

    upload = commands.add_parser("upload", help="upload existing HF-ready assistant repository folders")
    add_shared_pipeline_args(upload)

    verify = commands.add_parser("verify", help="verify manifests/checksums in assistant output folders")
    verify.add_argument("--output-root", type=Path)

    bench_run = commands.add_parser("bench-run", help="execute a generated benchmark plan")
    bench_run.add_argument("--plan", required=True, type=Path)
    bench_run.add_argument("--llama-server", required=True, type=Path)
    bench_run.add_argument("--port", type=int, default=8090)
    bench_run.add_argument("--startup-timeout", type=int, default=600)
    bench_run.add_argument("--repetitions", type=int, default=1)
    bench_run.add_argument("--warmup-requests", type=int, default=1)
    bench_run.add_argument("--prompt", action="append", help="repeat to use a custom benchmark prompt suite")

    serve = commands.add_parser("serve", help="run a prepared MTP profile as a local OpenAI-compatible API endpoint")
    serve.add_argument("--plan", type=Path, help="benchmark plan; defaults to benchmarks/<model>/benchmark_plan.json")
    serve.add_argument("--model", choices=tuple(MODEL_REGISTRY), help="family whose prepared plan should be served")
    serve.add_argument("--benchmark-root", type=Path, default=Path("benchmarks"))
    serve.add_argument("--work-root", type=Path, default=Path("work"))
    serve.add_argument("--llama-server", type=Path, help="compiled binary; autodetected when omitted")
    serve.add_argument("--profile", default="best", help="best, baseline, or a profile ID")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--api-key", default=os.environ.get("IK_API_KEY"))
    serve.add_argument("--webui", default="auto", choices=("auto", "none", "llamacpp"))
    serve.add_argument("--allow-unauthenticated-network", action="store_true")
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    load_dotenv(args.env_file)
    command = args.command or "tui"
    try:
        if command == "tui":
            raise SystemExit(run_tui())
        if command == "models":
            show_models()
        elif command == "doctor":
            show_doctor(args)
        elif command == "setup":
            run_setup(args)
        elif command == "runtime-build":
            run_runtime_build(args)
        elif command == "targets":
            show_targets(args)
        elif command == "recommend":
            show_recommendation(args)
        elif command == "auto-run":
            run_auto(args)
        elif command == "verify":
            verify_outputs(args.output_root)
        elif command == "bench-run":
            run_benchmark_command(args)
        elif command == "serve":
            run_server_command(args)
        elif command in {"run", "upload"}:
            execute_cli(args, upload_only=(command == "upload"))
    except (ValueError, PipelineError, BenchmarkError, RuntimeError, RuntimeSetupError, ServerLaunchError) as exc:
        console.print(Panel(str(exc), title="Error", border_style="red"))
        raise SystemExit(1) from exc


def _parse_draft_max(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(dict.fromkeys(int(piece.strip()) for piece in value.split(",") if piece.strip()))
    except ValueError as exc:
        raise ValueError("--draft-max must be comma-separated integers.") from exc
    if not parsed or any(item < 1 for item in parsed):
        raise ValueError("--draft-max must contain positive integers.")
    return parsed


def render_hardware(profile: HardwareProfile) -> None:
    table = Table(title="Detected hardware and runtime readiness")
    table.add_column("Item", style="cyan")
    table.add_column("Value")
    table.add_row("Platform", f"{profile.system} {'(WSL)' if profile.is_wsl else ''}")
    table.add_row("Distribution", f"{profile.distro_id or '-'} {profile.distro_version or ''}".strip())
    table.add_row("System RAM", f"{profile.total_ram_mib / 1024:.1f} GiB" if profile.total_ram_mib else "unknown")
    gpu = profile.primary_gpu
    table.add_row("GPU", gpu.name if gpu else "No NVIDIA GPU detected")
    if gpu:
        table.add_row("GPU VRAM", f"{gpu.memory_mib / 1024:.1f} GiB")
        table.add_row("GPU VRAM available now", f"{gpu.available_memory_mib / 1024:.1f} GiB")
        table.add_row("Driver / CUDA max", f"{gpu.driver_version or '-'} / {gpu.driver_cuda_max or '-'}")
        table.add_row("Compute capability / build arch", f"{gpu.compute_capability or '-'} / sm_{gpu.cuda_architecture or '-'}")
    table.add_row("CUDA Toolkit", profile.cuda_toolkit_version or "not detected")
    table.add_row("libcudart", "ready" if profile.cudart_paths else "missing")
    console.print(table)


def show_doctor(args: argparse.Namespace) -> None:
    profile = detect_hardware()
    if args.save:
        write_hardware_report(profile, args.save)
    if args.json:
        console.print_json(json.dumps(profile.as_json()))
        return
    render_hardware(profile)
    plan = dependency_plan(profile)
    for note in plan.notes:
        console.print(f"[yellow]•[/yellow] {note}")
    if not profile.cuda_toolkit_ready and profile.has_nvidia_gpu:
        console.print("\n[bold]Safe automatic setup command[/bold]\n  ./run.sh setup --install --build-runtime")


def _runtime_source(args: argparse.Namespace, profile: HardwareProfile) -> Path:
    return args.runtime_source or default_runtime_source(profile, args.work_root)


def run_setup(args: argparse.Namespace) -> None:
    profile = detect_hardware()
    render_hardware(profile)
    plan = dependency_plan(profile)
    for note in plan.notes:
        console.print(f"[yellow]•[/yellow] {note}")
    if args.install:
        run_dependency_plan(plan, lambda line: console.print(line, style="dim"))
        profile = detect_hardware()
        render_hardware(profile)
    else:
        console.print("[blue]Dry setup plan only.[/blue] Pass --install to execute package installation.")
    if args.build_runtime:
        result = build_runtime(
            profile,
            source_dir=_runtime_source(args, profile),
            repo=args.ik_repo,
            ref=args.ik_ref,
            clean=args.clean,
            jobs=args.jobs,
            emit=lambda line: console.print(line, style="dim"),
        )
        console.print(f"[green]✓[/green] llama-server: {result.llama_server}")


def run_runtime_build(args: argparse.Namespace) -> None:
    profile = detect_hardware()
    render_hardware(profile)
    result = build_runtime(
        profile,
        source_dir=_runtime_source(args, profile),
        repo=args.ik_repo,
        ref=args.ik_ref,
        clean=args.clean,
        jobs=args.jobs,
        emit=lambda line: console.print(line, style="dim"),
    )
    console.print_json(json.dumps(result.__dict__ if hasattr(result, "__dict__") else {
        "llama_server": result.llama_server,
        "backend": result.backend,
        "cuda_architecture": result.cuda_architecture,
        "git_commit": result.git_commit,
    }))


def show_models() -> None:
    table = Table(title="Gemma 4 MTP assistant ↔ selectable target GGUF registry")
    table.add_column("Key", style="bold cyan")
    table.add_column("Assistant source")
    table.add_column("Official target")
    table.add_column("Bartowski target GGUF source")
    for spec in MODEL_REGISTRY.values():
        table.add_row(spec.key, spec.assistant_repo, spec.target_repo, spec.target_gguf_repo)
    console.print(table)
    for fmt, description in FORMAT_DESCRIPTIONS.items():
        console.print(f"  [cyan]{fmt}[/cyan]  {description}")


def show_targets(args: argparse.Namespace) -> None:
    for key in parse_models(args.models):
        spec = MODEL_REGISTRY[key]
        catalogue, commit = fetch_target_catalogue(spec, revision=args.target_revision)
        table = Table(title=f"{key}: {spec.target_gguf_repo} @ {commit[:12]}")
        table.add_column("Quant", style="cyan")
        table.add_column("Size GiB")
        table.add_column("Files")
        table.add_column("Split")
        for quant, item in catalogue.items():
            size = f"{item.total_size_bytes / (1024**3):.2f}" if item.total_size_bytes else "-"
            table.add_row(quant, size, str(len(item.files)), "yes" if item.split else "no")
        console.print(table)


def render_recommendation(result: RecommendationSet) -> None:
    table = Table(title=f"VRAM-aware target recommendations · policy={result.policy}")
    table.add_column("Model", style="cyan")
    table.add_column("Target quant")
    table.add_column("Target GiB")
    table.add_column("GPU-fit")
    table.add_column("Reason")
    for item in result.recommendations:
        size = f"{item.target_size_mib / 1024:.2f}" if item.target_size_mib else "unknown"
        table.add_row(item.model_key, item.target_quant, size, "yes" if item.full_gpu_fit else "no", item.reason)
    console.print(table)
    console.print(f"[bold green]Preferred automatic benchmark model:[/bold green] {result.recommended_model}")


def show_recommendation(args: argparse.Namespace) -> None:
    profile = detect_hardware()
    result = recommend_models(profile, policy=args.policy, revision=args.target_revision)
    if args.json:
        console.print_json(json.dumps(result.as_json()))
    else:
        render_hardware(profile)
        render_recommendation(result)


def execute_cli(args: argparse.Namespace, *, upload_only: bool) -> None:
    stages = ("upload",) if upload_only else tuple(s.strip() for s in args.stages.split(",") if s.strip())
    models = parse_models(args.models)
    target_quants = parse_target_quants(args.target_quants, models) if {"target_download", "benchmark"} & set(stages) else {}
    cfg = PipelineConfig.with_environment(
        models=models,
        formats=parse_formats(args.formats),
        stages=stages,
        target_quants=target_quants,
        work_root=args.work_root,
        output_root=args.output_root,
        benchmark_root=args.benchmark_root,
        source_revision=args.source_revision,
        target_revision=args.target_revision,
        ik_repo=args.ik_repo,
        ik_ref=args.ik_ref,
        hf_namespace=args.namespace,
        private=args.private,
        install_converter_requirements=not args.no_install_converter_requirements,
        force=args.force,
        dry_run=args.dry_run,
        benchmark_draft_max=_parse_draft_max(args.draft_max),
        include_spec_autotune=args.spec_autotune,
        target_gpu_layers=args.n_gpu_layers,
        draft_gpu_layers=args.n_gpu_layers_draft,
        context_size=args.context_size,
        benchmark_tokens=args.benchmark_tokens,
        execute_benchmarks=args.execute_benchmarks,
        llama_server=args.llama_server,
        benchmark_port=args.benchmark_port,
        benchmark_repetitions=args.benchmark_repetitions,
        benchmark_warmup_requests=args.warmup_requests,
    )
    console.print_json(json.dumps(cfg.public_summary()))
    reporter = BenchmarkConsoleReporter(console) if cfg.execute_benchmarks and not cfg.dry_run else None
    try:
        PipelineRunner(cfg, print_event, benchmark_progress=reporter.emit if reporter else None).run()
    finally:
        if reporter:
            reporter.close()


def run_auto(args: argparse.Namespace) -> None:
    profile = detect_hardware()
    render_hardware(profile)
    if args.install_missing and not profile.cuda_toolkit_ready:
        run_dependency_plan(dependency_plan(profile), lambda line: console.print(line, style="dim"))
        profile = detect_hardware()
    recommendation = recommend_models(profile, policy=args.policy, revision=args.target_revision)
    render_recommendation(recommendation)
    recommended = {item.model_key: item for item in recommendation.recommendations}
    models = (
        tuple(item.model_key for item in recommendation.recommendations if item.full_gpu_fit)
        if args.benchmark_all_fits
        else (recommendation.recommended_model,)
    )
    if not models:
        models = (recommendation.recommended_model,)
    runtime_source = args.runtime_source or default_runtime_source(profile, args.work_root)
    llama_server = find_llama_server(args.work_root, profile)
    if args.build_runtime and not args.dry_run:
        result = build_runtime(
            profile,
            source_dir=runtime_source,
            repo=args.ik_repo,
            ref=args.ik_ref,
            clean=args.clean_build,
            reuse_existing=not args.clean_build,
            emit=lambda line: console.print(line, style="dim"),
        )
        runtime_source = Path(result.source_dir)
        llama_server = Path(result.llama_server)
    if not args.dry_run and not llama_server:
        raise RuntimeSetupError("No compiled llama-server found. Add --build-runtime or run setup/runtime-build first.")
    cfg = PipelineConfig.with_environment(
        models=models,
        formats=parse_formats(args.formats),
        stages=("download", "optimize", "target_download", "benchmark"),
        target_quants={key: recommended[key].target_quant for key in models},
        work_root=args.work_root,
        output_root=args.output_root,
        benchmark_root=args.benchmark_root,
        converter_source_dir=runtime_source if not args.dry_run else None,
        converter_venv_dir=(runtime_source.parent / "venvs" / "converter") if not args.dry_run else None,
        source_revision=args.source_revision,
        target_revision=args.target_revision,
        ik_repo=args.ik_repo,
        ik_ref=args.ik_ref,
        dry_run=args.dry_run,
        benchmark_draft_max=_parse_draft_max(args.draft_max),
        include_spec_autotune=args.spec_autotune,
        target_gpu_layers=999 if profile.primary_gpu else 0,
        draft_gpu_layers=99 if profile.primary_gpu else 0,
        context_size=args.context_size,
        benchmark_tokens=args.benchmark_tokens,
        execute_benchmarks=not args.dry_run,
        llama_server=llama_server,
        benchmark_port=args.benchmark_port,
        benchmark_repetitions=args.repetitions,
        benchmark_warmup_requests=args.warmup_requests,
    )
    reporter = BenchmarkConsoleReporter(console)
    try:
        PipelineRunner(cfg, print_event, benchmark_progress=reporter.emit).run()
    finally:
        reporter.close()
    missing_best = [key for key in models if not (args.benchmark_root / key / "recommended_serve_profile.json").exists()]
    if missing_best:
        console.print(
            "[yellow]Automatic flow completed, but no successful MTP serving profile was selected for: "
            + ", ".join(missing_best)
            + ". Inspect benchmark summaries/logs before serving.[/yellow]"
        )
    else:
        console.print("[green]✓[/green] Automatic flow completed. Use `./run.sh serve --model MODEL --profile best` to start the local API.")


def print_event(event: PipelineEvent) -> None:
    prefix = f"[{event.model}] " if event.model else ""
    style = {"success": "green", "stage": "bold cyan", "command": "dim", "log": "dim", "info": "blue"}.get(event.kind, "white")
    console.print(f"{prefix}{event.message}", style=style)


def run_benchmark_command(args: argparse.Namespace) -> None:
    reporter = BenchmarkConsoleReporter(console)
    try:
        results_json, results_md = execute_benchmark_plan(
            plan_path=args.plan,
            llama_server=args.llama_server,
            port=args.port,
            startup_timeout=args.startup_timeout,
            repetitions=args.repetitions,
            prompts=args.prompt,
            warmup_requests=args.warmup_requests,
            emit=reporter.emit,
        )
    finally:
        reporter.close()
    console.print(f"[green]✓[/green] Benchmark JSON: {results_json}")
    console.print(f"[green]✓[/green] Benchmark summary: {results_md}")
    console.print(f"[green]✓[/green] Best serving profile: {args.plan.parent / 'recommended_serve_profile.json'}")


def run_server_command(args: argparse.Namespace) -> None:
    plan = args.plan or (args.benchmark_root / (args.model or "e2b") / "benchmark_plan.json")
    server = args.llama_server or find_llama_server(args.work_root)
    if not server:
        raise ServerLaunchError("No compiled llama-server detected; run `./run.sh setup --install --build-runtime`.")
    raise SystemExit(
        serve_plan(
            plan_path=plan,
            llama_server=server,
            profile_id=args.profile,
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            webui=args.webui,
            allow_unauthenticated_network=args.allow_unauthenticated_network,
            emit=lambda line: console.print(line),
        )
    )


def verify_outputs(output_root: Path | None) -> None:
    root = output_root or Path(os.environ.get("OUTPUT_ROOT", "outputs"))
    found = verify_all(root)
    if not found:
        raise PipelineError(f"No generated assistant repository folders found in {root}")
    bad = False
    for model, issues in found.items():
        if issues:
            bad = True
            console.print(f"[red]✗ {model}:[/red] {'; '.join(issues)}")
        else:
            console.print(f"[green]✓ {model}: checksums and manifest are valid[/green]")
    if bad:
        raise PipelineError("Verification failed.")


if __name__ == "__main__":
    main(sys.argv[1:])
