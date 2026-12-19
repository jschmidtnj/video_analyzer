"""CLI entrypoints for the Video Director pipeline (plan, preview, validate, export)."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from video_director.catalog import (
    MEDIA_TYPES_360,
    MediaCatalog,
    build_catalog,
    build_catalog_index,
    filter_catalog_360,
    format_inspected_clips,
    inspect_catalog_clips,
    search_catalog_entries,
    serialize_catalog_index,
)
from video_director.schemas import EditPlan, OutputProjection, resolve_resolution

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
    denylist: Path | None = typer.Option(
        None,
        "--denylist",
        exists=True,
        dir_okay=False,
        help="Optional newline-delimited file of clip filenames/stems/globs to exclude (defaults to <media_dir>/denylist.txt).",
    ),
    only_360: bool = typer.Option(
        False,
        "--only-360",
        help="Include only 360° media (`video_360`, `photo_360`) and filter out flat clips.",
    ),
) -> None:
    """Compile all *_analysis.json files into catalog.json + compact catalog_index.json."""
    catalog = build_catalog(
        media_dir,
        max_objects_per_segment=max_objects,
        denylist_path=denylist,
        only_360=only_360,
    )
    index = build_catalog_index(catalog)
    idx_path = index_output or output.with_name(f"{output.stem}_index.json")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(catalog.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
    idx_path.write_text(serialize_catalog_index(index), encoding="utf-8")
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
    catalog = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    results = search_catalog_entries(
        catalog, query=query, media_type=media_type, min_sharpness=min_sharpness, limit=limit
    )
    print(json.dumps(results, indent=2))


@app.command("inspect-clips")
def cmd_inspect_clips(
    catalog_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to full catalog.json."),
    files: list[str] = typer.Argument(..., help="One or more clip filenames (or stems) to inspect."),
    all_objects: bool = typer.Option(
        False,
        "--all-objects",
        help="Include background-prominence objects (omitted by default to keep output compact).",
    ),
    min_sharpness: float = typer.Option(
        0.0, "--min-sharpness", min=0.0, max=1.0, help="Only print segments with sharpness >= this value."
    ),
    max_segments: int = typer.Option(
        6,
        "--max-segments",
        min=0,
        help="Max top segments per clip (0 = all segments; default 6 keeps output concise).",
    ),
) -> None:
    """Print compact segment details and spherical coordinates for shortlisted clips."""
    catalog = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    matched = inspect_catalog_clips(catalog, files)
    if not matched:
        console.print("[yellow]No matching clips found.[/yellow]")
        raise typer.Exit(code=1)
    print(
        format_inspected_clips(
            matched,
            include_background=all_objects,
            min_sharpness=min_sharpness,
            max_segments=max_segments if max_segments > 0 else None,
        )
    )


@app.command("plan-edit")
def cmd_plan_edit(
    media_dir: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder containing *_analysis.json files."
    ),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Creative brief for the Director Agent."),
    output: Path = typer.Option(Path("edit_plan.json"), "--output", "-o", help="Output edit_plan.json path."),
    catalog_path: Path | None = typer.Option(None, "--catalog", help="Optional pre-built catalog.json path."),
    duration: int | None = typer.Option(
        None,
        "--duration",
        "-d",
        min=10,
        help="Optional target total video duration in seconds (omit to let --prompt specify a duration or range).",
    ),
    aspect_ratio: str = typer.Option(
        "16:9",
        "--aspect-ratio",
        "-a",
        help="Output aspect ratio (16:9, 9:16, 1:1; ignored/forced to 2:1 for --projection 360).",
    ),
    projection: str = typer.Option(
        "flat",
        "--projection",
        help="Output projection: 'flat' (reframed rectilinear video, default) or '360' (2:1 equirectangular 360° video).",
    ),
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
        help="Let the agent render and visually inspect contact sheets to refine framing & speech cuts.",
    ),
) -> None:
    """Run the Director Agent via the official Google Antigravity Python SDK to generate edit_plan.json."""
    load_dotenv()
    if projection not in ("flat", "360"):
        raise typer.BadParameter("projection must be one of: flat, 360")
    if projection == "360":
        aspect_ratio = "2:1"
    elif aspect_ratio not in ("16:9", "9:16", "1:1"):
        raise typer.BadParameter("aspect_ratio must be one of: 16:9, 9:16, 1:1")
    if runner not in ("sdk", "cli"):
        raise typer.BadParameter("runner must be one of: sdk, cli")

    if catalog_path is None:
        catalog_path = output.with_name("catalog.json")
        catalog = build_catalog(media_dir, only_360=(projection == "360"))
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        catalog_path.write_text(catalog.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        console.print(f"Built catalog [cyan]{catalog_path}[/cyan] ({catalog.clip_count} clips).")
    elif projection == "360":
        loaded_cat = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
        if any(e.type not in MEDIA_TYPES_360 for e in loaded_cat.entries):
            filtered = filter_catalog_360(loaded_cat)
            filtered_path = output.with_name(f"{catalog_path.stem}_360.json")
            filtered_path.parent.mkdir(parents=True, exist_ok=True)
            filtered_path.write_text(filtered.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
            filtered_idx = filtered_path.with_name(f"{filtered_path.stem}_index.json")
            filtered_idx.write_text(serialize_catalog_index(build_catalog_index(filtered)), encoding="utf-8")
            catalog_path = filtered_path
            console.print(
                f"Filtered catalog for 360° mode -> [cyan]{catalog_path}[/cyan] "
                f"({filtered.clip_count}/{loaded_cat.clip_count} 360° clips)."
            )

    index_path = catalog_path.with_name(f"{catalog_path.stem}_index.json")
    if not index_path.exists():
        loaded_cat = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
        index_path.write_text(serialize_catalog_index(build_catalog_index(loaded_cat)), encoding="utf-8")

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
        projection=projection,  # type: ignore[arg-type]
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
        True, "--preview-qa/--no-preview-qa", help="Let the agent render and visually inspect updated contact sheets."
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


def _print_plan_table(plan: EditPlan) -> None:
    proj_tag = "360° 2:1" if plan.projection == "360" else plan.aspect_ratio
    table = Table(title=f"Edit Plan: {plan.project_name} ({proj_tag}, {plan.total_duration:.1f}s)")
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


def _parse_chat_export_options(
    raw_args: str,
    aspect_ratio: str,
    default_projection: OutputProjection = "flat",
) -> tuple[str, int | None, tuple[int, int] | None, OutputProjection | None]:
    """Parse `/export [fast|low|high|full] [flat|360] [720p|1080p|1440p|4k|5.7k|8k]`."""
    tokens = raw_args.strip().lower().split()
    fidelity = "fast"
    proj_override: OutputProjection | None = None
    res_token: str | None = None

    for tok in tokens:
        if tok in ("fast", "low"):
            fidelity = "fast"
        elif tok in ("high", "full"):
            fidelity = "high"
        elif tok in ("flat", "360"):
            proj_override = tok  # type: ignore[assignment]
        elif tok in ("720p", "1080p", "2k", "1440p", "4k", "5.7k", "8k"):
            res_token = tok
        else:
            raise ValueError(
                f"Unknown export option '{tok}'. Use: /export [fast|high] [flat|360] [720p|1080p|1440p|4k|5.7k|8k]"
            )

    eff_proj: OutputProjection = proj_override or default_projection
    res_override = (
        resolve_resolution(aspect_ratio, res_token, projection=eff_proj)  # type: ignore[arg-type]
        if res_token is not None
        else None
    )
    if fidelity == "high":
        return "ai", None, res_override, proj_override
    return "dynamic", 5760, res_override, proj_override


def _parse_chat_export_args(raw_args: str, aspect_ratio: str) -> tuple[str, int | None, tuple[int, int] | None]:
    """Parse `/export [fast|low|high|full] [720p|1080p|1440p|4k]` -> (seam_opt, stitch_width, res_override)."""
    seam_opt, stitch_w, res_override, _proj = _parse_chat_export_options(raw_args, aspect_ratio)
    return seam_opt, stitch_w, res_override


@app.command("chat")
def cmd_chat(
    media_dir: Path = typer.Argument(
        ..., exists=True, file_okay=False, help="Folder containing raw media and *_analysis.json files."
    ),
    project_name: str = typer.Option(
        "video_recap", "--name", "-n", help="Project name (outputs live under runs/<name>/ by default)."
    ),
    catalog_path: Path | None = typer.Option(
        None, "--catalog", "-c", help="Path to catalog.json (auto-built under runs/<name>/ if omitted)."
    ),
    plan_path: Path | None = typer.Option(
        None, "--plan", "-p", help="Path to edit_plan.json (defaults to runs/<name>/edit_plan.json)."
    ),
    duration: int = typer.Option(
        180, "--duration", "-d", min=5, help="Target total duration in seconds for a new plan."
    ),
    aspect_ratio: str = typer.Option(
        "16:9", "--aspect-ratio", "-a", help="Target aspect ratio: 16:9, 9:16, or 1:1 (2:1 when --projection 360)."
    ),
    projection: str = typer.Option(
        "flat",
        "--projection",
        help="Output projection: 'flat' (default) or '360' (2:1 equirectangular 360° video).",
    ),
    model: str = typer.Option(DEFAULT_DIRECTOR_MODEL, "--model", help="Director model name."),
    thinking_level: str = typer.Option(
        DEFAULT_THINKING_LEVEL, "--thinking-level", help="Thinking level (minimal, low, medium, high, xhigh)."
    ),
    runner: str = typer.Option(
        "cli", "--runner", help="Agent runner: 'cli' (Antigravity CLI via subscription, default) or 'sdk'."
    ),
    workers: int = typer.Option(3, "--workers", "-j", min=1, max=8, help="Concurrent clip export workers."),
) -> None:
    """Interactive terminal Director loop: plan/refine, preview rough cuts, and export fast or full fidelity."""
    load_dotenv()
    if projection not in ("flat", "360"):
        raise typer.BadParameter("projection must be one of: flat, 360")
    if projection == "360":
        aspect_ratio = "2:1"
    elif aspect_ratio not in ("16:9", "9:16", "1:1"):
        raise typer.BadParameter("aspect_ratio must be one of: 16:9, 9:16, 1:1")
    if runner not in ("sdk", "cli"):
        raise typer.BadParameter("runner must be one of: sdk, cli")

    run_dir = Path("runs") / project_name
    cat_file = catalog_path or (run_dir / "catalog.json")
    index_file = cat_file.with_name(f"{cat_file.stem}_index.json")
    plan_file = plan_path or (run_dir / "edit_plan.json")
    previews_dir = plan_file.parent / "previews"
    exports_flat_dir = plan_file.parent / "exports"
    exports_360_dir = exports_flat_dir / "360"
    default_exports_dir = exports_360_dir if projection == "360" else exports_flat_dir

    if not cat_file.exists():
        console.print(f"Building catalog from [cyan]{media_dir}[/cyan] -> [cyan]{cat_file}[/cyan]...")
        catalog = build_catalog(media_dir, only_360=(projection == "360"))
        cat_file.parent.mkdir(parents=True, exist_ok=True)
        cat_file.write_text(catalog.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        index_file.write_text(serialize_catalog_index(build_catalog_index(catalog)), encoding="utf-8")
        console.print(f"Indexed [bold]{catalog.clip_count}[/bold] clips ({catalog.total_duration_sec:.1f}s).")
    else:
        if projection == "360":
            loaded_cat = MediaCatalog.model_validate_json(cat_file.read_text(encoding="utf-8"))
            if any(e.type not in MEDIA_TYPES_360 for e in loaded_cat.entries):
                filtered = filter_catalog_360(loaded_cat)
                cat_file = run_dir / f"{cat_file.stem}_360.json"
                index_file = cat_file.with_name(f"{cat_file.stem}_index.json")
                cat_file.parent.mkdir(parents=True, exist_ok=True)
                cat_file.write_text(filtered.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
                index_file.write_text(serialize_catalog_index(build_catalog_index(filtered)), encoding="utf-8")
                console.print(
                    f"Filtered catalog for 360° mode -> [cyan]{cat_file}[/cyan] "
                    f"({filtered.clip_count}/{loaded_cat.clip_count} 360° clips)."
                )
        if not index_file.exists():
            loaded_cat = MediaCatalog.model_validate_json(cat_file.read_text(encoding="utf-8"))
            index_file.write_text(serialize_catalog_index(build_catalog_index(loaded_cat)), encoding="utf-8")

    from video_director.director import run_director_agent, run_refine_agent

    def _print_help() -> None:
        console.print(
            "\n[bold]Commands:[/bold]\n"
            "  [cyan]<feedback>[/cyan]                         Send natural-language edits to the Director Agent\n"
            "  [cyan]/preview[/cyan]                           Render contact sheets + fast 480p rough_cut.mp4\n"
            "  [cyan]/scenes[/cyan]                            Show the current edit plan scene table\n"
            "  [cyan]/export fast [flat|360] [res][/cyan]      Export & stitch (5760 + dynamic seam; res: 720p..4k, or 4k/5.7k/8k for 360)\n"
            "  [cyan]/export high [flat|360] [res][/cyan]      Export & stitch full fidelity (native 8K + ai seam)\n"
            "  [cyan]/help[/cyan]                              Show this command list\n"
            "  [cyan]/quit[/cyan]                              Exit interactive Director session\n"
        )

    console.print(f"\n[bold green]Interactive Video Director[/bold green] — project [bold]{project_name}[/bold]")
    console.print(f"  Plan:     [cyan]{plan_file}[/cyan]")
    console.print(f"  Previews: [cyan]{previews_dir}[/cyan]")
    console.print(f"  Exports:  [cyan]{default_exports_dir}[/cyan] (360° -> [cyan]{exports_360_dir}[/cyan])")
    _print_help()

    if plan_file.exists():
        plan = EditPlan.model_validate_json(plan_file.read_text(encoding="utf-8"))
        console.print(f"Loaded existing plan: [bold]{len(plan.scenes)}[/bold] scenes ({plan.total_duration:.1f}s).")
    else:
        try:
            brief = input("Initial brief> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nExiting.")
            return
        if not brief or brief.lower() in ("/quit", "/exit"):
            console.print("Exiting.")
            return
        plan = run_director_agent(
            catalog_path=cat_file,
            catalog_index_path=index_file,
            output_plan_path=plan_file,
            creative_prompt=brief,
            target_duration_sec=duration,
            aspect_ratio=aspect_ratio,  # type: ignore[arg-type]
            project_name=project_name,
            model=model,
            thinking_level=thinking_level,
            runner=runner,  # type: ignore[arg-type]
            previews_dir=previews_dir,
            enable_preview_qa=True,
            projection=projection,  # type: ignore[arg-type]
        )
        console.print(
            f"\n[bold green]Initial plan ready:[/bold green] {plan_file} "
            f"({len(plan.scenes)} scenes, {plan.total_duration:.1f}s). Type [cyan]/preview[/cyan] to render rough_cut.mp4."
        )

    while True:
        try:
            user_input = input("\nDirector> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nExiting interactive Director.")
            break

        if not user_input:
            continue
        low = user_input.lower()
        if low in ("/quit", "/exit", "quit", "exit"):
            console.print("Goodbye!")
            break
        if low in ("/help", "help"):
            _print_help()
            continue
        if low in ("/scenes", "/plan"):
            plan = EditPlan.model_validate_json(plan_file.read_text(encoding="utf-8"))
            _print_plan_table(plan)
            continue
        if low in ("/preview", "/rough"):
            from video_director.preview import render_previews, render_proxy_rough_cut

            plan = EditPlan.model_validate_json(plan_file.read_text(encoding="utf-8"))
            files = render_previews(plan, output_dir=previews_dir)
            rough_path = previews_dir / "rough_cut.mp4"
            render_proxy_rough_cut(plan, output_path=rough_path)
            console.print(f"[bold green]Rough cut ready:[/bold green] {rough_path}")
            console.print(f"  Contact sheets ({len(files)} files): {previews_dir}")
            continue
        if low.startswith("/export"):
            from video_director.exporter import export_editor_bundle
            from video_director.remote import DriveMediaFetcher
            from video_director.stitcher import Insta360RsStitcher

            plan = EditPlan.model_validate_json(plan_file.read_text(encoding="utf-8"))
            rest = user_input[len("/export") :].strip()
            try:
                seam_opt, stitch_w, res_override, proj_override = _parse_chat_export_options(
                    rest, plan.aspect_ratio, default_projection=plan.projection
                )
            except ValueError as exc:
                console.print(f"[bold red]{exc}[/bold red]")
                continue
            eff_proj = proj_override or plan.projection
            target_exports_dir = exports_360_dir if eff_proj == "360" else exports_flat_dir
            shared_cache = exports_flat_dir / ".stitch_cache"
            mode_desc = (
                f"{eff_proj} full fidelity (native + {seam_opt})"
                if stitch_w is None
                else f"{eff_proj} fast ({stitch_w} + {seam_opt})"
            )
            console.print(
                f"Exporting [bold]{len(plan.scenes)}[/bold] clips in {mode_desc} -> [cyan]{target_exports_dir}[/cyan]..."
            )
            try:
                res = export_editor_bundle(
                    plan=plan,
                    output_dir=target_exports_dir,
                    stitcher=Insta360RsStitcher(stitching_optimization=seam_opt, width=stitch_w),
                    cache_dir=shared_cache,
                    stitch_final=True,
                    skip_existing=False,
                    workers=workers,
                    resolution_override=res_override,
                    projection_override=proj_override,
                    remote_fetcher=DriveMediaFetcher.from_env(),
                )
            except ValueError as exc:
                console.print(f"[bold red]{exc}[/bold red]")
                continue
            console.print(f"[bold green]Export complete:[/bold green] {res.stitched_path or target_exports_dir}")
            console.print(f"  Manifest:   [cyan]{res.manifest_path}[/cyan]")
            console.print(f"  Storyboard: [cyan]{res.storyboard_path}[/cyan]")
            continue

        # Natural-language edit feedback -> refine the plan with the Director Agent
        plan = run_refine_agent(
            plan_path=plan_file,
            catalog_path=cat_file,
            feedback=user_input,
            output_plan_path=plan_file,
            model=model,
            thinking_level=thinking_level,
            runner=runner,  # type: ignore[arg-type]
            previews_dir=previews_dir,
            enable_preview_qa=True,
        )
        console.print(
            f"\n[bold green]Updated plan:[/bold green] {plan_file} "
            f"({len(plan.scenes)} scenes, {plan.total_duration:.1f}s). "
            "Type [cyan]/preview[/cyan] to update rough_cut.mp4 or [cyan]/export fast[/cyan] / [cyan]/export high[/cyan]."
        )


@app.command("validate-plan")
def cmd_validate_plan(
    plan_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to edit_plan.json."),
    catalog: Path | None = typer.Option(
        None,
        "--catalog",
        "-c",
        exists=True,
        dir_okay=False,
        help="Optional catalog.json for speech-boundary checks (falls back to *_analysis.json in source_dir).",
    ),
    check_files: bool = typer.Option(True, "--check-files/--no-check-files", help="Verify source files exist on disk."),
    check_speech: bool = typer.Option(
        True,
        "--check-speech/--no-check-speech",
        help="Warn if any scene start/end cuts inside an inline-timed spoken phrase.",
    ),
    strict_speech: bool = typer.Option(
        False,
        "--strict-speech",
        help="Exit non-zero if any speech-boundary mid-sentence cut is detected.",
    ),
    drive_folder: str | None = typer.Option(
        None,
        "--drive-folder",
        help="Optional Google Drive folder ID/URL for archived clips (defaults to GDRIVE_MEDIA_FOLDER_ID in .env).",
    ),
) -> None:
    """Validate an edit_plan.json against the EditPlan schema, files, and speech boundaries."""
    load_dotenv()
    plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    _print_plan_table(plan)

    if check_files:
        from video_director.remote import DriveMediaFetcher

        root = Path(plan.source_dir)
        fetcher = DriveMediaFetcher.from_env(folder_override=drive_folder)
        missing: list[str] = []
        archived: list[str] = []
        for scene in plan.scenes:
            for label, src in [
                (scene.id, scene.resolve_source_path(root)),
                *((f"{scene.id} (photo)", p.resolve_source_path(root)) for p in scene.photos),
            ]:
                if src.exists():
                    continue
                if fetcher is not None and fetcher.has_remote(src.name):
                    archived.append(f"{label}: {src.name}")
                else:
                    missing.append(f"{label}: missing {src}")

        if archived:
            console.print(f"[cyan]{len(archived)} clip(s) archived on Google Drive (will auto-fetch on export):[/cyan]")
            for item in archived:
                console.print(f"  - {item}")
        if missing:
            console.print("[bold red]Missing source files:[/bold red]")
            for m in missing:
                console.print(f"  - {m}")
            raise typer.Exit(code=1)

    if check_speech:
        from video_director.framing import find_speech_boundary_issues

        issues = find_speech_boundary_issues(plan, catalog_path=catalog)
        if issues:
            console.print(f"[bold yellow]Speech boundary warning(s) ({len(issues)}):[/bold yellow]")
            for it in issues:
                console.print(
                    f"  - #{it.scene_index:02d} [cyan]{it.scene_id}[/cyan] cuts {it.edge} at {it.cut_time:.1f}s "
                    f'inside [{it.phrase_start:.1f}-{it.phrase_end:.1f}s] "{it.phrase_text}"'
                )
            if strict_speech:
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
    load_dotenv()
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


@app.command("peek-clip")
def cmd_peek_clip(
    media_specs: list[str] = typer.Argument(
        ...,
        help="One or more 360 media paths, optionally with '@<sec>' (e.g. clip1.insv@12.5 clip2.insv@40).",
    ),
    timestamp: float = typer.Option(
        0.0, "--t", "-t", min=0.0, help="Default timestamp in seconds (when '@sec' is omitted)."
    ),
    output: Path = typer.Option(
        Path("peek_compass.jpg"),
        "--output",
        "-o",
        help="Output JPEG path (single clip) or output directory (multiple clips).",
    ),
    width: int = typer.Option(480, "--width", "-w", min=200, help="Width of each compass tile in pixels."),
) -> None:
    """Render fast 2x2 labeled 360-degree compass grid(s) (0 / +90 / 180 / -90 deg) for exact yaw selection."""
    load_dotenv()
    from video_director.preview import render_clip_compass

    def _parse_spec(spec: str) -> tuple[Path, float]:
        if "@" in spec:
            path_part, ts_part = spec.rsplit("@", 1)
            try:
                return Path(path_part), max(0.0, float(ts_part))
            except ValueError:
                pass
        return Path(spec), timestamp

    batch_mode = len(media_specs) > 1 or (output.exists() and output.is_dir()) or output.suffix == ""
    if batch_mode:
        output.mkdir(parents=True, exist_ok=True)
    for spec in media_specs:
        media_path, ts = _parse_spec(spec)
        out_path = (output / f"peek_{media_path.stem}_t{int(round(ts))}.jpg") if batch_mode else output
        out = render_clip_compass(media_path, timestamp_sec=ts, output_path=out_path, tile_width=width)
        console.print(f"Wrote 360° compass -> [green]{out}[/green]")


def _default_export_dir(plan_path: Path, projection: OutputProjection) -> Path:
    """Return the default export directory next to *plan_path* (`exports/360` for 360°, `exports` for flat)."""
    exports_root = plan_path.parent / "exports"
    return (exports_root / "360") if projection == "360" else exports_root


def _resolve_export_cache_dir(
    plan_path: Path,
    output_dir: Path,
    projection: OutputProjection,
    cache_dir: Path | None,
) -> Path | None:
    """Share `exports/.stitch_cache` across flat (`exports/`) and 360° (`exports/360/`) exports."""
    if cache_dir is not None or projection != "360":
        return cache_dir
    if output_dir.name == "360" and output_dir.parent.name == "exports":
        return output_dir.parent / ".stitch_cache"
    sibling_cache = plan_path.parent / "exports" / ".stitch_cache"
    if sibling_cache.exists() and sibling_cache.resolve() != (output_dir / ".stitch_cache").resolve():
        return sibling_cache
    return None


@app.command("export-clips")
def cmd_export_clips(
    plan_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to edit_plan.json."),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Editor export bundle directory (defaults to `<plan_dir>/exports/360` for 360°, or `<plan_dir>/exports` for flat).",
    ),
    insta360_bin: str = typer.Option("insta360-rs", "--insta360-bin", help="Path to insta360-rs binary."),
    ffmpeg_bin: str = typer.Option("ffmpeg", "--ffmpeg-bin", help="Path to ffmpeg binary."),
    backend: str = typer.Option(
        "auto",
        "--backend",
        help="insta360-rs stitch backend (auto, gpu, cpu).",
    ),
    stitching_optimization: str = typer.Option(
        "ai",
        "--stitching-optimization",
        help="insta360-rs seam optimization (ai = fastest & highest quality, optical-flow, dynamic, off).",
    ),
    seam_blend: str = typer.Option(
        "single-band",
        "--seam-blend",
        help="insta360-rs seam blend mode (single-band = crisper & faster default, two-band, auto).",
    ),
    video_codec: str = typer.Option(
        "h264_videotoolbox",
        "--video-codec",
        help="FFmpeg encoder (h264_videotoolbox, libx264, hevc_videotoolbox, libx265; auto-upgrades to HEVC above 4K width and falls back to software if hardware is unavailable).",
    ),
    stitch_width: int = typer.Option(
        0,
        "--stitch-width",
        min=0,
        help="Equirectangular width for insta360-rs (0 = native full resolution for highest quality; e.g. 5760 for faster exports).",
    ),
    projection: str | None = typer.Option(
        None,
        "--projection",
        help="Override output projection: 'flat' (reframed rectilinear) or '360' (2:1 equirectangular with Spatial Media V1 metadata). Defaults to the edit plan's projection.",
    ),
    lock_scene_yaw: bool = typer.Option(
        False,
        "--lock-scene-yaw",
        help="In 360° export mode, lock each scene to its initial/primary yaw angle instead of smoothly following multi-keyframe yaw pans.",
    ),
    resolution: str | None = typer.Option(
        None,
        "--resolution",
        "-r",
        help="Output resolution preset: 720p, 1080p, 1440p, 4k (flat) or 1080p, 1440p, 4k, 5.7k, 8k (360°; defaults to 4k = 3840x1920).",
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
    drive_folder: str | None = typer.Option(
        None,
        "--drive-folder",
        help="Optional Google Drive folder ID/URL to auto-fetch archived clips (defaults to GDRIVE_MEDIA_FOLDER_ID in .env).",
    ),
    keep_remote_cache: bool = typer.Option(
        False,
        "--keep-remote-cache",
        help="Keep temporarily downloaded Drive source files in .stitch_cache/.remote_cache after export.",
    ),
    audit: bool = typer.Option(
        True,
        "--audit/--no-audit",
        help="Run post-export visual QA on export_contact_sheet*.jpg to catch flow-state pitch shifts and fast re-export flagged clips from cache (default: on).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print commands & generate manifest/storyboard without rendering."
    ),
) -> None:
    """Final export: stitch .insv with insta360-rs, reframe/recenter with FFmpeg, and build the editor export data bundle."""
    load_dotenv()
    if projection is not None and projection not in ("flat", "360"):
        raise typer.BadParameter("projection must be one of: flat, 360")
    if seam_blend not in ("auto", "single-band", "two-band"):
        raise typer.BadParameter("seam_blend must be one of: auto, single-band, two-band")
    from video_director.exporter import export_editor_bundle
    from video_director.remote import DriveMediaFetcher
    from video_director.stitcher import Insta360RsStitcher

    plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    eff_proj: OutputProjection = projection or plan.projection  # type: ignore[assignment]
    resolved_out_dir = output_dir or _default_export_dir(plan_path, eff_proj)
    resolved_cache_dir = _resolve_export_cache_dir(plan_path, resolved_out_dir, eff_proj, cache_dir)
    if resolved_cache_dir is not None and cache_dir is None:
        console.print(f"Using shared stitch cache: [cyan]{resolved_cache_dir}[/cyan]")
    res_override = None
    if resolution is not None:
        try:
            res_override = resolve_resolution(plan.aspect_ratio, resolution, projection=eff_proj)
        except ValueError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            raise typer.Exit(code=2) from exc

    stitcher = Insta360RsStitcher(
        binary=insta360_bin,
        stitching_optimization=stitching_optimization,
        seam_blend=seam_blend,
        backend=backend,
        width=stitch_width if stitch_width > 0 else None,
    )
    fetcher = DriveMediaFetcher.from_env(folder_override=drive_folder)
    result = export_editor_bundle(
        plan=plan,
        output_dir=resolved_out_dir,
        stitcher=stitcher,
        ffmpeg_bin=ffmpeg_bin,
        video_codec=video_codec,
        cache_dir=resolved_cache_dir,
        stitch_final=stitch,
        skip_existing=skip_existing,
        workers=workers,
        resolution_override=res_override,
        projection_override=projection,  # type: ignore[arg-type]
        lock_scene_yaw=lock_scene_yaw,
        remote_fetcher=fetcher,
        cleanup_remote=not keep_remote_cache,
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

    if audit and not dry_run:
        _run_post_export_audit(
            plan_path=plan_path,
            exports_dir=resolved_out_dir,
            stitcher=stitcher,
            ffmpeg_bin=ffmpeg_bin,
            video_codec=video_codec,
            cache_dir=resolved_cache_dir,
            stitch_final=stitch,
            resolution_override=res_override,
            projection_override=projection,  # type: ignore[arg-type]
            lock_scene_yaw=lock_scene_yaw,
            remote_fetcher=fetcher,
            cleanup_remote=not keep_remote_cache,
            workers=workers,
        )


def _run_post_export_audit(
    plan_path: Path,
    exports_dir: Path,
    model: str = DEFAULT_DIRECTOR_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    re_export: bool = True,
    max_passes: int = 2,
    stitcher=None,
    ffmpeg_bin: str = "ffmpeg",
    video_codec: str = "h264_videotoolbox",
    cache_dir: Path | None = None,
    stitch_final: bool = True,
    resolution_override: tuple[int, int] | None = None,
    projection_override: OutputProjection | None = None,
    lock_scene_yaw: bool = False,
    only_scenes: list[str] | None = None,
    remote_fetcher=None,
    cleanup_remote: bool = True,
    workers: int = 3,
) -> None:
    from video_director.director import audit_exported_plan
    from video_director.exporter import export_editor_bundle
    from video_director.preview import safe_slug
    from video_director.stitcher import Insta360RsStitcher

    any_changes = False
    latest_plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    for pass_idx in range(1, max(1, max_passes) + 1):
        before_plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
        updated_plan, changed = audit_exported_plan(
            plan_path=plan_path,
            exports_dir=exports_dir,
            model=model,
            thinking_level=thinking_level,
            projection=projection_override,
            cache_dir=cache_dir,
            only_scenes=only_scenes,
        )
        latest_plan = updated_plan
        if not changed:
            console.print(f"[bold green]Post-export audit pass {pass_idx} passed — all tiles clean.[/bold green]")
            break

        any_changes = True
        console.print(
            f"[bold cyan][Audit pass {pass_idx}/{max_passes}] Updated {len(changed)} scene(s) in {plan_path}: {changed}[/bold cyan]"
        )
        # Remove only clips whose index/content changed or whose index no longer exists
        max_len = max(len(before_plan.scenes), len(updated_plan.scenes))
        for idx in range(1, max_len + 1):
            old_sc = before_plan.scenes[idx - 1] if idx <= len(before_plan.scenes) else None
            new_sc = updated_plan.scenes[idx - 1] if idx <= len(updated_plan.scenes) else None
            if old_sc is not None and new_sc is not None and old_sc.model_dump() == new_sc.model_dump():
                continue
            if old_sc is not None:
                (exports_dir / f"{idx:02d}_{safe_slug(old_sc.id)}.mp4").unlink(missing_ok=True)
            if new_sc is not None:
                (exports_dir / f"{idx:02d}_{safe_slug(new_sc.id)}.mp4").unlink(missing_ok=True)

        if not re_export:
            return

        # Re-export only the changed clips (stitch once at the very end once verified)
        export_editor_bundle(
            plan=updated_plan,
            output_dir=exports_dir,
            stitcher=stitcher or Insta360RsStitcher(),
            ffmpeg_bin=ffmpeg_bin,
            video_codec=video_codec,
            cache_dir=cache_dir,
            stitch_final=False,
            skip_existing=True,
            workers=workers,
            resolution_override=resolution_override,
            projection_override=projection_override,
            lock_scene_yaw=lock_scene_yaw,
            remote_fetcher=remote_fetcher,
            cleanup_remote=cleanup_remote,
        )

    if any_changes and re_export and stitch_final:
        result = export_editor_bundle(
            plan=latest_plan,
            output_dir=exports_dir,
            stitcher=stitcher or Insta360RsStitcher(),
            ffmpeg_bin=ffmpeg_bin,
            video_codec=video_codec,
            cache_dir=cache_dir,
            stitch_final=True,
            skip_existing=True,
            workers=workers,
            resolution_override=resolution_override,
            projection_override=projection_override,
            lock_scene_yaw=lock_scene_yaw,
            remote_fetcher=remote_fetcher,
            cleanup_remote=cleanup_remote,
        )
        if result.stitched_path:
            console.print(f"[bold green]Re-exported & re-stitched: {result.stitched_path}[/bold green]")


@app.command("audit-export")
def cmd_audit_export(
    plan_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to edit_plan.json."),
    exports_dir: Path | None = typer.Option(
        None,
        "--exports-dir",
        "-e",
        help="Directory containing exported clips and export_contact_sheet*.jpg (defaults to `<plan_dir>/exports/360` for 360°, or `<plan_dir>/exports` for flat).",
    ),
    model: str = typer.Option(
        DEFAULT_DIRECTOR_MODEL, "--model", "-m", help="Director model for post-export visual QA."
    ),
    thinking_level: str = typer.Option(
        DEFAULT_THINKING_LEVEL, "--thinking", help="Thinking effort (minimal, low, medium, high)."
    ),
    re_export: bool = typer.Option(
        True,
        "--re-export/--no-re-export",
        help="Automatically re-export changed clips from .stitch_cache and re-stitch the movie.",
    ),
    projection: str | None = typer.Option(
        None,
        "--projection",
        help="Override projection when auditing/re-exporting ('flat' or '360'; defaults to the edit plan's projection).",
    ),
    lock_scene_yaw: bool = typer.Option(
        False,
        "--lock-scene-yaw",
        help="In 360° export mode, lock each scene to its initial/primary yaw angle during re-export.",
    ),
    scenes: list[str] | None = typer.Option(
        None,
        "--scenes",
        "-s",
        help="Optional 1-based scene number(s) or scene ID(s) to audit exclusively (repeatable or comma-separated; leaves all other scenes untouched).",
    ),
    workers: int = typer.Option(3, "--workers", "-j", min=1, max=8, help="Concurrent export workers for re-export."),
) -> None:
    """Visually QA horizon-leveled export_contact_sheet*.jpg, fix flagged scenes, and fast re-export from cache."""
    load_dotenv()
    if projection is not None and projection not in ("flat", "360"):
        raise typer.BadParameter("projection must be one of: flat, 360")
    from video_director.remote import DriveMediaFetcher

    plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    eff_proj: OutputProjection = projection or plan.projection  # type: ignore[assignment]
    resolved_exports_dir = exports_dir or _default_export_dir(plan_path, eff_proj)
    resolved_cache_dir = _resolve_export_cache_dir(plan_path, resolved_exports_dir, eff_proj, None)

    _run_post_export_audit(
        plan_path=plan_path,
        exports_dir=resolved_exports_dir,
        model=model,
        thinking_level=thinking_level,
        re_export=re_export,
        cache_dir=resolved_cache_dir,
        projection_override=projection,  # type: ignore[arg-type]
        lock_scene_yaw=lock_scene_yaw,
        only_scenes=scenes,
        remote_fetcher=DriveMediaFetcher.from_env(),
        workers=workers,
    )


if __name__ == "__main__":
    app()
