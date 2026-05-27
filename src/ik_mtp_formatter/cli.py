from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import PipelineConfig, load_dotenv
from .models import FORMAT_DESCRIPTIONS, MODEL_REGISTRY, parse_formats, parse_models
from .pipeline import PipelineError, PipelineEvent, PipelineRunner, verify_all
from .ui import run_tui

console = Console()


def add_shared_pipeline_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", default="all", help="all or comma-separated: e2b,e4b,26b-a4b,31b")
    parser.add_argument("--formats", default="bf16,q8_0", help="comma-separated: bf16,q8_0")
    parser.add_argument("--work-root", type=Path, help="download/converter cache directory")
    parser.add_argument("--output-root", type=Path, help="HF-ready model repository directory")
    parser.add_argument("--source-revision", help="Hugging Face model revision; default is main")
    parser.add_argument("--ik-repo", help="ik_llama.cpp Git repository URL")
    parser.add_argument("--ik-ref", help="ik_llama.cpp branch/tag/commit; default is main")
    parser.add_argument("--namespace", help="Hugging Face upload namespace")
    parser.add_argument("--private", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--force", action="store_true", help="replace already-created GGUF artefacts")
    parser.add_argument("--no-install-converter-requirements", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="build tiny placeholder repos without downloading models")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="ik-mtp-formatter",
        description="Format official Gemma 4 MTP assistant models into ik_llama.cpp GGUF HF repositories.",
    )
    root.add_argument("--env-file", type=Path, default=Path(".env"), help="environment settings file")
    commands = root.add_subparsers(dest="command")
    commands.add_parser("tui", help="launch the guided terminal interface")
    commands.add_parser("models", help="show supported official Gemma 4 assistant models")

    run = commands.add_parser("run", help="execute download / optimize / upload stages non-interactively")
    add_shared_pipeline_args(run)
    run.add_argument(
        "--stages",
        default="download,optimize",
        help="comma-separated pipeline stages: download,optimize,upload",
    )

    upload = commands.add_parser("upload", help="upload existing HF-ready output folders")
    add_shared_pipeline_args(upload)

    verify = commands.add_parser("verify", help="verify manifests and SHA-256 checksums in output folders")
    verify.add_argument("--output-root", type=Path)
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
            return
        if command == "verify":
            verify_outputs(args.output_root)
            return
        if command in {"run", "upload"}:
            execute_cli(args, upload_only=(command == "upload"))
            return
    except (ValueError, PipelineError) as exc:
        console.print(Panel(str(exc), title="Error", border_style="red"))
        raise SystemExit(1) from exc


def execute_cli(args: argparse.Namespace, *, upload_only: bool) -> None:
    stages = ("upload",) if upload_only else tuple(s.strip() for s in args.stages.split(",") if s.strip())
    cfg = PipelineConfig.with_environment(
        models=parse_models(args.models),
        formats=parse_formats(args.formats),
        stages=stages,
        work_root=args.work_root,
        output_root=args.output_root,
        source_revision=args.source_revision,
        ik_repo=args.ik_repo,
        ik_ref=args.ik_ref,
        hf_namespace=args.namespace,
        private=args.private,
        install_converter_requirements=not args.no_install_converter_requirements,
        force=args.force,
        dry_run=args.dry_run,
    )
    console.print_json(json.dumps(cfg.public_summary()))
    PipelineRunner(cfg, print_event).run()


def print_event(event: PipelineEvent) -> None:
    prefix = f"[{event.model}] " if event.model else ""
    style = {
        "success": "green",
        "stage": "bold cyan",
        "command": "dim",
        "log": "dim",
        "info": "blue",
    }.get(event.kind, "white")
    console.print(f"{prefix}{event.message}", style=style)


def show_models() -> None:
    table = Table(title="Gemma 4 MTP assistant model registry")
    table.add_column("Key", style="bold cyan")
    table.add_column("HF source")
    table.add_column("Matching target")
    table.add_column("HF output folder")
    for spec in MODEL_REGISTRY.values():
        table.add_row(spec.key, spec.assistant_repo, spec.target_repo, spec.publish_folder)
    console.print(table)
    console.print("\n[bold]Formats[/bold]")
    for fmt, description in FORMAT_DESCRIPTIONS.items():
        console.print(f"  [cyan]{fmt}[/cyan]  {description}")


def verify_outputs(output_root: Path | None) -> None:
    import os

    root = output_root or Path(os.environ.get("OUTPUT_ROOT", "outputs"))
    found = verify_all(root)
    if not found:
        raise PipelineError(f"No generated model repository folders found in {root}")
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
