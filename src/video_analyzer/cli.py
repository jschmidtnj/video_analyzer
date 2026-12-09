"""CLI entrypoint for analyzing 360-degree and flat videos/photos into per-clip JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from video_analyzer.media import discover_media
from video_analyzer.pipeline import MediaAnalyzerPipeline, PipelineConfig

app = typer.Typer(
    name="analyze-media",
    help="Analyze 360-degree (.lrv/.insv/.insp) and flat videos/photos into objective per-clip JSON.",
    add_completion=False,
)
console = Console()


def output_path_for(item_source: Path, output_dir: Optional[Path]) -> Path:
    """Return the JSON output path for a media item.

    Defaults to the same directory as the source file, named '<stem>_analysis.json'.
    """
    target_dir = output_dir if output_dir is not None else item_source.parent
    return target_dir / f"{item_source.stem}_analysis.json"


@app.command()
def run(
    input_path: Path = typer.Argument(
        ...,
        exists=True,
        help="Path to a single media file or a folder of videos and photos.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Optional directory for JSON outputs. Defaults to the same folder as each input file.",
    ),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Scan subdirectories recursively."),
    skip: int = typer.Option(0, "--skip", "-s", min=0, help="Skip the first N discovered media items."),
    limit: Optional[int] = typer.Option(None, "--limit", "-n", min=1, help="Process at most N media items (after --skip)."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Re-analyze even if output JSON exists."),
    model: str = typer.Option("gemini-4-hydrogen", "--model", help="Gemini model ID."),
    thinking_level: str = typer.Option("LOW", "--thinking-level", help="Gemini thinking level (LOW/MEDIUM/HIGH)."),
    sample_fps: float = typer.Option(1.0, "--sample-fps", help="Frame sampling rate (fps) for YOLO/metrics."),
    segment_sec: float = typer.Option(2.0, "--segment-sec", help="Base segment window duration in seconds."),
    max_segment_sec: float = typer.Option(24.0, "--max-segment-sec", help="Max duration of a merged steady segment."),
    merge_similarity: float = typer.Option(
        0.72, "--merge-similarity", help="Visual similarity threshold [0..1] for merging adjacent segments (1.0 disables)."
    ),
    yolo_model: str = typer.Option("yolo11n.pt", "--yolo-model", help="Ultralytics YOLO model weights."),
    whisper_model: str = typer.Option("base", "--whisper-model", help="faster-whisper model size."),
    skip_vlm: bool = typer.Option(False, "--skip-vlm", help="Skip Gemini API calls (local YOLO + Whisper only)."),
    skip_whisper: bool = typer.Option(False, "--skip-whisper", help="Skip Whisper audio transcription."),
    save_debug_sheets: Optional[Path] = typer.Option(
        None, "--save-debug-sheets", help="Optional directory to save dewarped 2x2 contact sheets for inspection."
    ),
) -> None:
    """Analyze media files and write one objective JSON description per clip."""
    load_dotenv()

    items = discover_media(input_path, recursive=recursive)
    if skip:
        items = items[skip:]
    if limit is not None:
        items = items[:limit]

    if not items:
        console.print(f"[yellow]No supported media files found in {input_path}[/yellow]")
        raise typer.Exit(code=1)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    table = Table(title=f"Discovered {len(items)} media item(s)")
    table.add_column("Clip ID", style="cyan")
    table.add_column("Type", style="magenta")
    table.add_column("Source")
    table.add_column("Analyzed From", style="green")
    for item in items[:20]:
        table.add_row(item.clip_id, item.media_type, item.source_path.name, item.analysis_path.name)
    if len(items) > 20:
        table.add_row("...", "...", f"+{len(items) - 20} more", "")
    console.print(table)

    cfg = PipelineConfig(
        model=model,
        thinking_level=thinking_level,
        sample_fps=sample_fps,
        segment_sec=segment_sec,
        max_segment_sec=max_segment_sec,
        merge_similarity=merge_similarity,
        yolo_model=yolo_model,
        whisper_model=whisper_model,
        skip_vlm=skip_vlm,
        skip_whisper=skip_whisper,
        save_debug_sheets=save_debug_sheets,
    )
    pipeline = MediaAnalyzerPipeline(cfg)

    analyzed_count = 0
    for idx, item in enumerate(items, start=1):
        out_file = output_path_for(item.source_path, output_dir)
        if out_file.exists() and not overwrite:
            console.print(f"[{idx}/{len(items)}] [dim]Skipping {item.source_path.name} ({out_file.name} exists)[/dim]")
            continue

        console.print(f"[{idx}/{len(items)}] Analyzing [bold]{item.source_path.name}[/bold] ({item.media_type})...")
        result = pipeline.analyze(item)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(result.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        analyzed_count += 1

        seg_part = f", {len(result.segments)} segs" if result.segments is not None else ""
        usage_str = ""
        if pipeline.gemini is not None:
            u = pipeline.gemini.last_usage
            cost = u.estimate_cost_usd(model)
            cost_part = f" | est. ${cost:.4f}" if cost is not None else ""
            usage_str = (
                f" [dim]({u.input_tokens:,} in / {u.output_tokens:,} out"
                f" + {u.thought_tokens:,} thought{seg_part}{cost_part})[/dim]"
            )
        console.print(f"  -> Wrote [green]{out_file}[/green]{usage_str}")

    if pipeline.gemini is not None and analyzed_count > 0:
        tot = pipeline.gemini.total_usage
        tot_cost = tot.estimate_cost_usd(model)
        cost_str = f"${tot_cost:.4f}" if tot_cost is not None else "n/a"
        console.print(
            f"\n[bold]Batch usage ({analyzed_count} file(s), {model}):[/bold] "
            f"{tot.input_tokens:,} input, {tot.output_tokens:,} output, "
            f"{tot.thought_tokens:,} thought tokens ({tot.calls} API calls) | "
            f"[bold green]Est. cost: {cost_str}[/bold green]"
        )


if __name__ == "__main__":
    app()
