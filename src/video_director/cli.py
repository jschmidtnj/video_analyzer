"""CLI entrypoints for the Video Director pipeline (plan, preview, validate, export)."""

from __future__ import annotations

import shlex
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from video_director.catalog import (
    MediaCatalog,
    build_catalog,
    build_catalog_index,
    inspect_catalog_clips,
    search_catalog_entries,
)
from video_director.schemas import EditPlan

DEFAULT_DIRECTOR_MODEL = "gemini-4-neon"
DEFAULT_THINKING_LEVEL = "medium"

app = typer.Typer(
    name="video-director",
    help="Plan edits with the Antigravity Director Agent, preview .lrv frames, and export clips & editor export data.",
    add_completion=False,
)
console = Console()


@app.command("build-catalog")
def cmd_build_catalog(
    media_dir: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder containing *_analysis.json files."
    ),
    output: Path = typer.Option(Path("catalog.json"), "--output", "-o", help="Output full catalog JSON path."),
    index_output: Path | None = typer.Option(
        None,
        "--index-output",
        help="Optional compact index JSON path (defaults to '<output_stem>_index.json').",
    ),
    max_objects: int = typer.Option(4, "--max-objects", min=1, help="Max object hints per segment."),
) -> None:
    """Compile all *_analysis.json files into catalog.json + compact catalog_index.json."""
    catalog = build_catalog(media_dir, max_objects_per_segment=max_objects)
    index = build_catalog_index(catalog)
    idx_path = index_output or output.with_name(f"{output.stem}_index.json")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(catalog.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
    idx_path.write_text(index.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
    console.print(
        f"Wrote [green]{output}[/green] & [cyan]{idx_path}[/cyan]: "
        f"[bold]{catalog.clip_count}[/bold] clips ({catalog.total_duration_sec:.1f}s total)."
    )


@app.command("search-catalog")
def cmd_search_catalog(
    catalog_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to full catalog.json."),
    query: str = typer.Option("", "--query", "-q", help="Space-separated keywords to match."),
    media_type: str = typer.Option(
        "", "--type", "-t", help="Optional media_type filter (video_360, video_flat, photo_360, photo_flat)."
    ),
    min_sharpness: float = typer.Option(0.0, "--min-sharpness", min=0.0, max=1.0, help="Minimum segment sharpness."),
    limit: int = typer.Option(25, "--limit", "-n", min=1, help="Max results to print."),
) -> None:
    """Search catalog.json by keyword, media type, and sharpness."""
    import json

    catalog = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    results = search_catalog_entries(
        catalog, query=query, media_type=media_type, min_sharpness=min_sharpness, limit=limit
    )
    print(json.dumps(results, indent=2))


@app.command("inspect-clips")
def cmd_inspect_clips(
    catalog_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to full catalog.json."),
    files: list[str] = typer.Argument(..., help="One or more clip filenames (or stems) to inspect."),
) -> None:
    """Print full segment details and spherical coordinates for shortlisted clips."""
    catalog = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    matched = inspect_catalog_clips(catalog, files)
    if not matched:
        console.print("[yellow]No matching clips found.[/yellow]")
        raise typer.Exit(code=1)
    import json

    print(json.dumps([m.model_dump(exclude_none=True) for m in matched], indent=2))


@app.command("plan-edit")
def cmd_plan_edit(
    media_dir: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder containing *_analysis.json files."
    ),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Creative brief for the Director Agent."),
    output: Path = typer.Option(Path("edit_plan.json"), "--output", "-o", help="Output edit_plan.json path."),
    catalog_path: Path | None = typer.Option(None, "--catalog", help="Optional pre-built catalog.json path."),
    duration: int = typer.Option(120, "--duration", "-d", min=10, help="Target total video duration in seconds."),
    aspect_ratio: str = typer.Option("16:9", "--aspect-ratio", "-a", help="Output aspect ratio (16:9, 9:16, 1:1)."),
    project_name: str = typer.Option("video_recap", "--name", help="Short project name."),
    model: str = typer.Option(DEFAULT_DIRECTOR_MODEL, "--model", help="Director model name (default: gemini-4-neon)."),
    thinking_level: str = typer.Option(
        DEFAULT_THINKING_LEVEL,
        "--thinking-level",
        help="Thinking level (minimal, low, medium, high, xhigh).",
    ),
    runner: str = typer.Option(
        "cli",
        "--runner",
        help="Agent runner: 'cli' (Antigravity CLI `agy` via subscription, default) or 'sdk' (Python SDK via GEMINI_API_KEY).",
    ),
    previews_dir: Path | None = typer.Option(None, "--previews-dir", help="Directory for visual QA previews."),
    preview_qa: bool = typer.Option(
        True,
        "--preview-qa/--no-preview-qa",
        help="Render contact_sheet.jpg and let the agent visually inspect & refine framing.",
    ),
) -> None:
    """Run the Director Agent via the official Google Antigravity Python SDK to generate edit_plan.json."""
    load_dotenv()
    if aspect_ratio not in ("16:9", "9:16", "1:1"):
        raise typer.BadParameter("aspect_ratio must be one of: 16:9, 9:16, 1:1")
    if runner not in ("sdk", "cli"):
        raise typer.BadParameter("runner must be one of: sdk, cli")

    if catalog_path is None:
        catalog_path = output.with_name("catalog.json")
        catalog = build_catalog(media_dir)
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        catalog_path.write_text(catalog.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        console.print(f"Built catalog [cyan]{catalog_path}[/cyan] ({catalog.clip_count} clips).")

    index_path = catalog_path.with_name(f"{catalog_path.stem}_index.json")
    if not index_path.exists():
        loaded_cat = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
        index_path.write_text(
            build_catalog_index(loaded_cat).model_dump_json(indent=2, exclude_none=True),
            encoding="utf-8",
        )

    from video_director.director import run_director_agent

    plan = run_director_agent(
        catalog_path=catalog_path,
        catalog_index_path=index_path,
        output_plan_path=output,
        creative_prompt=prompt,
        target_duration_sec=duration,
        aspect_ratio=aspect_ratio,  # type: ignore[arg-type]
        project_name=project_name,
        model=model,
        thinking_level=thinking_level,
        runner=runner,  # type: ignore[arg-type]
        previews_dir=previews_dir,
        enable_preview_qa=preview_qa,
    )
    console.print(
        f"\n[bold green]Edit plan ready:[/bold green] {output} "
        f"({len(plan.scenes)} scenes, {plan.total_duration:.1f}s total)."
    )


@app.command("refine-edit")
def cmd_refine_edit(
    plan_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Existing edit_plan.json to refine."),
    catalog_path: Path = typer.Option(
        ..., "--catalog", "-c", exists=True, dir_okay=False, help="Path to full catalog.json."
    ),
    feedback: str = typer.Option(..., "--feedback", "-f", help="Natural-language edit feedback."),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Optional output path (defaults to updating plan_path in place)."
    ),
    model: str = typer.Option(DEFAULT_DIRECTOR_MODEL, "--model", help="Director model name (default: gemini-4-neon)."),
    thinking_level: str = typer.Option(
        DEFAULT_THINKING_LEVEL,
        "--thinking-level",
        help="Thinking level (minimal, low, medium, high, xhigh).",
    ),
    runner: str = typer.Option(
        "cli",
        "--runner",
        help="Agent runner: 'cli' (Antigravity CLI `agy` via subscription, default) or 'sdk' (Python SDK via GEMINI_API_KEY).",
    ),
    previews_dir: Path | None = typer.Option(None, "--previews-dir", help="Directory for visual QA previews."),
    preview_qa: bool = typer.Option(
        True, "--preview-qa/--no-preview-qa", help="Re-render contact sheets and let the agent inspect changes."
    ),
) -> None:
    """Iteratively refine an existing edit_plan.json using the Antigravity Director Agent."""
    load_dotenv()
    if runner not in ("sdk", "cli"):
        raise typer.BadParameter("runner must be one of: sdk, cli")
    from video_director.director import run_refine_agent

    plan = run_refine_agent(
        plan_path=plan_path,
        catalog_path=catalog_path,
        feedback=feedback,
        output_plan_path=output,
        model=model,
        thinking_level=thinking_level,
        runner=runner,  # type: ignore[arg-type]
        previews_dir=previews_dir,
        enable_preview_qa=preview_qa,
    )
    target = output or plan_path
    console.print(
        f"\n[bold green]Refined edit plan saved:[/bold green] {target} "
        f"({len(plan.scenes)} scenes, {plan.total_duration:.1f}s total)."
    )


@app.command("validate-plan")
def cmd_validate_plan(
    plan_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to edit_plan.json."),
    check_files: bool = typer.Option(True, "--check-files/--no-check-files", help="Verify source files exist on disk."),
) -> None:
    """Validate an edit_plan.json against the EditPlan Pydantic schema."""
    plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))

    table = Table(title=f"Edit Plan: {plan.project_name} ({plan.aspect_ratio}, {plan.total_duration:.1f}s)")
    table.add_column("#", justify="right")
    table.add_column("ID", style="cyan")
    table.add_column("Source")
    table.add_column("Trim", justify="right")
    table.add_column("Dur", justify="right")
    table.add_column("Yaw/Pitch/FOV")
    table.add_column("Title")

    for i, sc in enumerate(plan.scenes, start=1):
        kf = sc.keyframes[0] if sc.keyframes else None
        angle = f"{kf.yaw:.0f}° / {kf.pitch:.0f}° / {kf.fov:.0f}°" if kf else "—"
        trim = f"{sc.start:.1f}-{sc.end:.1f}s" if sc.media_type.startswith("video") else f"still {sc.duration:.1f}s"
        table.add_row(str(i), sc.id, sc.source_file, trim, f"{sc.duration:.1f}s", angle, sc.title or "—")

    console.print(table)

    if check_files:
        missing = plan.validate_files_exist()
        if missing:
            console.print("[bold red]Missing source files:[/bold red]")
            for m in missing:
                console.print(f"  - {m}")
            raise typer.Exit(code=1)

    console.print("[bold green]Plan is valid.[/bold green]")


@app.command("preview-edit")
def cmd_preview_edit(
    plan_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to edit_plan.json."),
    output_dir: Path = typer.Option(
        Path("previews"), "--output-dir", "-o", help="Directory for preview JPEGs and rough-cut video."
    ),
    width: int = typer.Option(640, "--width", "-w", min=160, help="Preview JPEG width in pixels."),
    video: bool = typer.Option(
        False, "--video", help="Also render a fast 480p stitched rough_cut.mp4 directly from .lrv proxies."
    ),
    video_width: int = typer.Option(
        854, "--video-width", min=320, help="Rough-cut video width in pixels (default 854 = 480p 16:9)."
    ),
) -> None:
    """Render fast reframed JPEG previews + contact sheets (and optional .lrv rough-cut MP4)."""
    from video_director.preview import render_previews, render_proxy_rough_cut

    plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    files = render_previews(plan, output_dir=output_dir, width=width)
    for f in files:
        console.print(f"  -> [green]{f}[/green]")
    console.print(f"Rendered [bold]{len(files)}[/bold] preview(s) in {output_dir}.")

    if video:
        rough_path = output_dir / "rough_cut.mp4"
        render_proxy_rough_cut(plan, output_path=rough_path, width=video_width)
        console.print(f"  Rough cut: [bold green]{rough_path}[/bold green]")


@app.command("export-clips")
def cmd_export_clips(
    plan_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to edit_plan.json."),
    output_dir: Path = typer.Option(Path("exports"), "--output-dir", "-o", help="Editor export bundle directory."),
    insta360_bin: str = typer.Option("insta360-rs", "--insta360-bin", help="Path to insta360-rs binary."),
    ffmpeg_bin: str = typer.Option("ffmpeg", "--ffmpeg-bin", help="Path to ffmpeg binary."),
    backend: str = typer.Option(
        "auto",
        "--backend",
        help="insta360-rs stitch backend (auto, gpu, cpu).",
    ),
    stitching_optimization: str = typer.Option(
        "optical-flow",
        "--stitching-optimization",
        help="insta360-rs seam optimization (optical-flow = highest quality, dynamic, ai, off).",
    ),
    video_codec: str = typer.Option(
        "h264_videotoolbox",
        "--video-codec",
        help="FFmpeg H.264 encoder (h264_videotoolbox or libx264; auto-falls back to libx264 if unavailable).",
    ),
    stitch_width: int = typer.Option(
        0,
        "--stitch-width",
        min=0,
        help="Equirectangular width for insta360-rs (0 = native full resolution for highest quality; e.g. 5760 for faster exports).",
    ),
    resolution: str | None = typer.Option(
        None,
        "--resolution",
        "-r",
        help="Output resolution preset: 720p, 1080p, 1440p, or 4k (defaults to the edit plan's resolution, 1080p).",
    ),
    cache_dir: Path | None = typer.Option(None, "--cache-dir", help="Cache directory for stitched equirectangulars."),
    stitch: bool = typer.Option(False, "--stitch", help="Also concatenate all exported clips into one stitched MP4."),
    skip_existing: bool = typer.Option(
        True,
        "--skip-existing/--overwrite",
        help="Skip clips that are already exported in output_dir for fast resumable re-runs.",
    ),
    workers: int = typer.Option(
        3,
        "--workers",
        "-j",
        min=1,
        max=8,
        help="Number of concurrent clip export workers (default 3 overlaps Metal GPU + CPU/VideoToolbox).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print commands & generate manifest/storyboard without rendering."
    ),
) -> None:
    """Final export: stitch .insv with insta360-rs, reframe with FFmpeg, and build the editor export data bundle."""
    from video_director.exporter import export_editor_bundle
    from video_director.schemas import resolve_resolution
    from video_director.stitcher import Insta360RsStitcher

    plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    res_override = None
    if resolution is not None:
        try:
            res_override = resolve_resolution(plan.aspect_ratio, resolution)
        except ValueError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            raise typer.Exit(code=2) from exc

    result = export_editor_bundle(
        plan=plan,
        output_dir=output_dir,
        stitcher=Insta360RsStitcher(
            binary=insta360_bin,
            stitching_optimization=stitching_optimization,
            backend=backend,
            width=stitch_width if stitch_width > 0 else None,
        ),
        ffmpeg_bin=ffmpeg_bin,
        video_codec=video_codec,
        cache_dir=cache_dir,
        stitch_final=stitch,
        skip_existing=skip_existing,
        workers=workers,
        resolution_override=res_override,
        dry_run=dry_run,
    )

    if dry_run:
        console.print("[bold yellow]Dry run — commands that would be executed:[/bold yellow]")
        for cmd in result.commands:
            console.print(f"  $ {shlex.join(cmd)}")
    else:
        console.print(f"[bold green]Exported {len(result.clip_paths)} clip(s) to {result.output_dir}[/bold green]")
        if result.stitched_path:
            console.print(f"  Stitched:   [bold green]{result.stitched_path}[/bold green]")

    console.print(f"  Manifest:   [cyan]{result.manifest_path}[/cyan]")
    console.print(f"  Storyboard: [cyan]{result.storyboard_path}[/cyan]")


if __name__ == "__main__":
    app()
