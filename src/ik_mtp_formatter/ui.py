from __future__ import annotations

import os
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from .config import PipelineConfig
from .models import FORMAT_DESCRIPTIONS, MODEL_REGISTRY, parse_formats, parse_models
from .pipeline import PipelineError, PipelineEvent, PipelineRunner


class TerminalWizard:
    """A guided terminal UI that keeps long conversions inspectable and repeatable."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def run(self) -> int:
        self.render_header()
        self.render_models()
        models = self.ask_models()
        formats = self.ask_formats()
        stages = self.ask_stages()
        work_root = Path(Prompt.ask("Work/cache directory", default=os.environ.get("WORK_ROOT", "work"))).expanduser()
        output_root = Path(Prompt.ask("HF-ready output repositories directory", default=os.environ.get("OUTPUT_ROOT", "outputs"))).expanduser()
        source_revision = Prompt.ask("Hugging Face source revision", default=os.environ.get("SOURCE_REVISION", "main")).strip()
        ik_ref = Prompt.ask("ik_llama.cpp ref or commit", default=os.environ.get("IK_REF", "main")).strip()

        namespace: str | None = None
        token: str | None = None
        private = False
        if "upload" in stages:
            namespace = Prompt.ask("Hugging Face namespace (blank = token account)", default="").strip() or None
            token = Prompt.ask("HF write token (blank = HF_TOKEN / existing hf auth login)", password=True, default="").strip() or None
            private = Confirm.ask("Create private Hugging Face repositories?", default=False)

        cfg = PipelineConfig.with_environment(
            models=models,
            formats=formats,
            stages=stages,
            work_root=work_root,
            output_root=output_root,
            source_revision=source_revision,
            ik_ref=ik_ref,
            hf_namespace=namespace,
            hf_token=token,
            private=private,
        )
        self.render_plan(cfg)
        if not Confirm.ask("Run this pipeline now?", default=True):
            self.console.print("[yellow]Cancelled without changing model files.[/yellow]")
            return 0
        try:
            PipelineRunner(cfg, self.log_event).run()
        except (PipelineError, ValueError) as exc:
            self.console.print(Panel(str(exc), title="Pipeline failed", border_style="red"))
            return 1
        self.console.print(Panel(f"Repositories are ready in [bold]{cfg.output_root}[/bold]", border_style="green"))
        return 0

    def render_header(self) -> None:
        self.console.print(
            Panel.fit(
                "[bold cyan]ik llama server · MTP Model Formatter[/bold cyan]\n"
                "Gemma 4 assistant → GGUF → Hugging Face repository folders",
                border_style="cyan",
            )
        )

    def render_models(self) -> None:
        table = Table(title="Official Gemma 4 MTP assistant family", header_style="bold magenta")
        table.add_column("Key", style="bold cyan")
        table.add_column("Assistant source")
        table.add_column("Matching target")
        table.add_column("Publish folder")
        for spec in MODEL_REGISTRY.values():
            table.add_row(spec.key, spec.assistant_repo, spec.target_repo, spec.publish_folder)
        self.console.print(table)

    def ask_models(self) -> tuple[str, ...]:
        while True:
            try:
                return parse_models(Prompt.ask("Models [all or comma-separated keys]", default="all"))
            except ValueError as exc:
                self.console.print(f"[red]{exc}[/red]")

    def ask_formats(self) -> tuple[str, ...]:
        formats = Table(title="Output formats")
        formats.add_column("Key", style="bold cyan")
        formats.add_column("Purpose")
        for key, text in FORMAT_DESCRIPTIONS.items():
            formats.add_row(key, text)
        self.console.print(formats)
        while True:
            try:
                return parse_formats(Prompt.ask("Output formats [comma-separated]", default="bf16,q8_0"))
            except ValueError as exc:
                self.console.print(f"[red]{exc}[/red]")

    def ask_stages(self) -> tuple[str, ...]:
        stages: list[str] = []
        if Confirm.ask("1 / 3  Download pinned Hugging Face snapshots?", default=True):
            stages.append("download")
        if Confirm.ask("2 / 3  Build / optimize GGUF outputs?", default=True):
            stages.append("optimize")
        if Confirm.ask("3 / 3  Upload generated repository folders to Hugging Face now?", default=False):
            stages.append("upload")
        if not stages:
            self.console.print("[yellow]No stage selected; selecting download + optimize.[/yellow]")
            stages = ["download", "optimize"]
        return tuple(stages)

    def render_plan(self, cfg: PipelineConfig) -> None:
        table = Table(title="Execution plan", header_style="bold green")
        table.add_column("Setting", style="cyan")
        table.add_column("Value")
        table.add_row("Models", ", ".join(cfg.models))
        table.add_row("Formats", ", ".join(cfg.formats))
        table.add_row("Stages", " → ".join(cfg.stages))
        table.add_row("Work root", str(cfg.work_root))
        table.add_row("HF-ready output root", str(cfg.output_root))
        table.add_row("HF source revision", cfg.source_revision)
        table.add_row("Converter ref", cfg.ik_ref)
        if "upload" in cfg.stages:
            table.add_row("Upload namespace", cfg.hf_namespace or "authenticated token owner")
            table.add_row("Repository visibility", "private" if cfg.private else "public")
        self.console.print(table)

    def log_event(self, event: PipelineEvent) -> None:
        scope = f"[{event.model}] " if event.model else ""
        if event.kind == "success":
            self.console.print(f"[green]✓[/green] {scope}{event.message}")
        elif event.kind == "stage":
            self.console.print(f"\n[bold cyan]▶ {scope}{event.message}[/bold cyan]")
        elif event.kind == "command":
            self.console.print(f"[dim]{scope}{event.message}[/dim]")
        elif event.kind == "log":
            self.console.print(f"[dim]{scope}  {event.message}[/dim]")
        else:
            self.console.print(f"[blue]•[/blue] {scope}{event.message}")


def run_tui() -> int:
    return TerminalWizard().run()
