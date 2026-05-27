from __future__ import annotations

import os
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from .config import PipelineConfig
from .hardware import HardwareProfile, detect_hardware
from .models import FORMAT_DESCRIPTIONS, MODEL_REGISTRY, parse_formats, parse_models
from .pipeline import PipelineError, PipelineEvent, PipelineRunner
from .recommend import RecommendationSet, recommend_models
from .runtime import RuntimeSetupError, build_runtime, default_runtime_source, dependency_plan, run_dependency_plan
from .targets import DEFAULT_TARGET_QUANT, TARGET_QUANT_ORDER, fetch_target_catalogue, normalize_quant


class TerminalWizard:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def run(self) -> int:
        self.render_header()
        profile = detect_hardware()
        self.render_hardware(profile)
        if Confirm.ask("Use automated hardware-aware setup, model selection and benchmark flow?", default=True):
            return self.run_automatic(profile)
        return self.run_manual(profile)

    def run_automatic(self, profile: HardwareProfile) -> int:
        work_root = Path(Prompt.ask("Work/cache directory", default=os.environ.get("WORK_ROOT", "work")))
        output_root = Path(Prompt.ask("HF-ready assistant output directory", default="outputs"))
        benchmark_root = Path(Prompt.ask("Benchmark/result directory", default="benchmarks"))
        ik_ref = Prompt.ask("ik_llama.cpp ref or commit", default=os.environ.get("IK_REF", "main"))
        if profile.has_nvidia_gpu and not profile.cuda_toolkit_ready:
            plan = dependency_plan(profile)
            self.console.print(Panel("\n".join(plan.notes), title="Missing CUDA/build dependencies", border_style="yellow"))
            if Confirm.ask("Install safe Ubuntu/WSL build and CUDA Toolkit dependencies now?", default=True):
                try:
                    run_dependency_plan(plan, lambda line: self.console.print(f"[dim]{line}[/dim]"))
                    profile = detect_hardware()
                    self.render_hardware(profile)
                except RuntimeSetupError as exc:
                    self.console.print(Panel(str(exc), title="Dependency installation failed", border_style="red"))
                    return 1
        llama_server: Path | None = None
        runtime_source: Path | None = None
        if Confirm.ask("Compile/update ik_llama.cpp llama-server for detected hardware now?", default=True):
            source_default = default_runtime_source(profile, work_root)
            source_dir = Path(Prompt.ask("Runtime source/build directory", default=str(source_default))).expanduser()
            runtime_source = source_dir
            try:
                result = build_runtime(
                    profile,
                    source_dir=source_dir,
                    repo="https://github.com/ikawrakow/ik_llama.cpp.git",
                    ref=ik_ref,
                    emit=lambda line: self.console.print(f"[dim]{line}[/dim]"),
                    reuse_existing=True,
                )
                llama_server = Path(result.llama_server)
                self.console.print(f"[green]✓[/green] Built llama-server: {llama_server}")
            except (RuntimeSetupError, OSError) as exc:
                self.console.print(Panel(str(exc), title="Runtime build failed", border_style="red"))
                return 1
        policy = Prompt.ask("Model-picking policy", choices=["quality", "balanced", "speed"], default="balanced")
        try:
            recommendation = recommend_models(profile, policy=policy)
        except RuntimeError as exc:
            self.console.print(Panel(str(exc), title="Auto-selection failed", border_style="red"))
            return 1
        self.render_recommendation(recommendation)
        test_all = Confirm.ask("Benchmark all full-GPU-fitting families instead of only preferred model?", default=False)
        models = (
            tuple(item.model_key for item in recommendation.recommendations if item.full_gpu_fit)
            if test_all
            else (recommendation.recommended_model,)
        )
        formats = self.ask_formats(default="q8_0")
        execute = Confirm.ask("Execute the benchmark sweep automatically after downloads/build?", default=bool(llama_server))
        cfg = PipelineConfig.with_environment(
            models=models,
            formats=formats,
            stages=("download", "optimize", "target_download", "benchmark"),
            target_quants={key: recommendation.target_quants[key] for key in models},
            work_root=work_root,
            output_root=output_root,
            benchmark_root=benchmark_root,
            converter_source_dir=runtime_source,
            converter_venv_dir=(runtime_source.parent / "venvs" / "converter") if runtime_source else None,
            ik_ref=ik_ref,
            benchmark_draft_max=(1, 2, 3),
            include_spec_autotune=True,
            target_gpu_layers=999 if profile.primary_gpu else 0,
            draft_gpu_layers=99 if profile.primary_gpu else 0,
            context_size=IntPrompt.ask("Benchmark context size", default=4096),
            benchmark_tokens=IntPrompt.ask("Generated tokens per request", default=128),
            execute_benchmarks=execute,
            llama_server=llama_server if execute else None,
            benchmark_repetitions=IntPrompt.ask("Measured repetitions per prompt/profile", default=2) if execute else 1,
            benchmark_warmup_requests=1,
        )
        return self.execute_pipeline(cfg)

    def run_manual(self, profile: HardwareProfile) -> int:
        del profile
        self.render_models()
        models = self.ask_models()
        formats = self.ask_formats(default="bf16,q8_0")
        stages = self.ask_stages()
        target_quants: dict[str, str] = {}
        if {"target_download", "benchmark"} & set(stages):
            target_quants = self.ask_target_quants(models, os.environ.get("TARGET_REVISION", "main"))
        cfg = PipelineConfig.with_environment(
            models=models,
            formats=formats,
            stages=stages,
            target_quants=target_quants,
            work_root=Path(Prompt.ask("Work/cache directory", default="work")),
            output_root=Path(Prompt.ask("HF-ready output directory", default="outputs")),
            benchmark_root=Path(Prompt.ask("Benchmark/result directory", default="benchmarks")),
            ik_ref=Prompt.ask("ik_llama.cpp ref or commit", default=os.environ.get("IK_REF", "main")),
            target_gpu_layers=999,
            draft_gpu_layers=99,
        )
        return self.execute_pipeline(cfg)

    def execute_pipeline(self, cfg: PipelineConfig) -> int:
        self.render_plan(cfg)
        if not Confirm.ask("Run this workflow now?", default=True):
            return 0
        try:
            PipelineRunner(cfg, self.log_event).run()
        except (PipelineError, ValueError) as exc:
            self.console.print(Panel(str(exc), title="Pipeline failed", border_style="red"))
            return 1
        self.console.print(
            Panel(
                f"Assistant repositories: [bold]{cfg.output_root}[/bold]\n"
                f"Benchmark plans/results: [bold]{cfg.benchmark_root}[/bold]\n"
                "Use the Serve command to run the fastest measured MTP profile as a local API endpoint.",
                border_style="green",
            )
        )
        return 0

    def render_header(self) -> None:
        self.console.print(
            Panel.fit(
                "[bold cyan]ik llama server · MTP Model Formatter v2[/bold cyan]\n"
                "Hardware-aware CUDA setup · GGUF publishing · automatic MTP benchmarks · local API serving",
                border_style="cyan",
            )
        )

    def render_hardware(self, profile: HardwareProfile) -> None:
        table = Table(title="System detection", header_style="bold magenta")
        table.add_column("Item", style="cyan")
        table.add_column("Detected")
        gpu = profile.primary_gpu
        table.add_row("Platform", f"{profile.system}{' / WSL' if profile.is_wsl else ''}")
        table.add_row("GPU", gpu.name if gpu else "CPU mode")
        table.add_row("VRAM total", f"{gpu.memory_mib / 1024:.1f} GiB" if gpu else "-")
        table.add_row("VRAM available now", f"{gpu.available_memory_mib / 1024:.1f} GiB" if gpu else "-")
        table.add_row("CUDA build arch", f"sm_{gpu.cuda_architecture}" if gpu and gpu.cuda_architecture else "-")
        table.add_row("CUDA Toolkit", profile.cuda_toolkit_version or "missing")
        table.add_row("CUDA compilation ready", "yes" if profile.cuda_toolkit_ready else "no")
        self.console.print(table)

    def render_models(self) -> None:
        table = Table(title="Gemma 4 MTP pairings", header_style="bold magenta")
        table.add_column("Key", style="bold cyan")
        table.add_column("Assistant source → HF output")
        table.add_column("Benchmark target GGUF source")
        for spec in MODEL_REGISTRY.values():
            table.add_row(spec.key, f"{spec.assistant_repo}\n→ {spec.publish_folder}", spec.target_gguf_repo)
        self.console.print(table)

    def render_recommendation(self, result: RecommendationSet) -> None:
        table = Table(title=f"Automatic recommendation · {result.policy}")
        table.add_column("Family", style="cyan")
        table.add_column("Target quant")
        table.add_column("Size GiB")
        table.add_column("Full-GPU fit")
        for item in result.recommendations:
            size = f"{item.target_size_mib / 1024:.2f}" if item.target_size_mib else "unknown"
            table.add_row(item.model_key, item.target_quant, size, "yes" if item.full_gpu_fit else "no")
        self.console.print(table)
        self.console.print(f"Preferred family: [bold green]{result.recommended_model}[/bold green]")

    def ask_models(self) -> tuple[str, ...]:
        while True:
            try:
                return parse_models(Prompt.ask("Models [all or comma-separated keys]", default="all"))
            except ValueError as exc:
                self.console.print(f"[red]{exc}[/red]")

    def ask_formats(self, *, default: str) -> tuple[str, ...]:
        table = Table(title="Assistant GGUF output formats")
        table.add_column("Key", style="cyan")
        table.add_column("Purpose")
        for key, text in FORMAT_DESCRIPTIONS.items():
            table.add_row(key, text)
        self.console.print(table)
        while True:
            try:
                return parse_formats(Prompt.ask("Assistant output formats", default=default))
            except ValueError as exc:
                self.console.print(f"[red]{exc}[/red]")

    def ask_stages(self) -> tuple[str, ...]:
        stages: list[str] = []
        if Confirm.ask("Download official assistant snapshots?", default=True):
            stages.append("download")
        if Confirm.ask("Build assistant BF16/Q8_0 GGUF outputs?", default=True):
            stages.append("optimize")
        if Confirm.ask("Download selectable Bartowski target GGUFs?", default=True):
            stages.append("target_download")
        if Confirm.ask("Prepare benchmark plans?", default=True):
            stages.append("benchmark")
        if Confirm.ask("Upload assistant repositories to Hugging Face?", default=False):
            stages.append("upload")
        return tuple(stages or ("download", "optimize"))

    def ask_target_quants(self, models: tuple[str, ...], revision: str) -> dict[str, str]:
        selected: dict[str, str] = {}
        for key in models:
            spec = MODEL_REGISTRY[key]
            catalogue, commit = fetch_target_catalogue(spec, revision=revision)
            table = Table(title=f"{key}: {spec.target_gguf_repo} @ {commit[:10]}")
            table.add_column("Quant", style="cyan")
            table.add_column("Size GiB")
            for quant in TARGET_QUANT_ORDER:
                if quant in catalogue:
                    item = catalogue[quant]
                    size = f"{item.total_size_bytes / (1024**3):.2f}" if item.total_size_bytes else "-"
                    table.add_row(quant, size)
            self.console.print(table)
            default = DEFAULT_TARGET_QUANT if DEFAULT_TARGET_QUANT in catalogue else next(iter(catalogue))
            selected[key] = normalize_quant(Prompt.ask(f"Target quant for {key}", default=default))
        return selected

    def render_plan(self, cfg: PipelineConfig) -> None:
        table = Table(title="Execution plan")
        table.add_column("Setting", style="cyan")
        table.add_column("Value")
        table.add_row("Models", ", ".join(cfg.models))
        table.add_row("Assistant formats", ", ".join(cfg.formats))
        table.add_row("Stages", " → ".join(cfg.stages))
        table.add_row("Targets", ", ".join(f"{key}={value}" for key, value in cfg.target_quants.items()) or "-")
        table.add_row("Measured benchmark", "yes" if cfg.execute_benchmarks else "no")
        self.console.print(table)

    def log_event(self, event: PipelineEvent) -> None:
        scope = f"[{event.model}] " if event.model else ""
        style = {"success": "green", "stage": "bold cyan", "command": "dim", "log": "dim"}.get(event.kind)
        self.console.print(f"{scope}{event.message}", style=style)


def run_tui() -> int:
    return TerminalWizard().run()
