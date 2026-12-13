"""CLI entrypoint for analyzing 360-degree and flat videos/photos into per-clip JSON."""

from __future__ import annotations

import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from video_analyzer.media import discover_media
from video_analyzer.pipeline import BatchJobState, MediaAnalyzerPipeline, PipelineConfig, PreparedBatchItem
from video_analyzer.schemas import ExportHints, MediaAnalysis
from video_analyzer.vlm import GeminiAnalyzer

app = typer.Typer(
    name="analyze-media",
    help="Analyze 360-degree (.lrv/.insv/.insp) and flat videos/photos into objective per-clip JSON.",
    add_completion=False,
)
console = Console()


def _fmt_duration(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def _eta_suffix(done: int, total: int, elapsed: float) -> str:
    remaining = total - done
    if remaining <= 0:
        return f"elapsed {_fmt_duration(elapsed)} | ETA 0s"
    if done <= 0:
        return f"elapsed {_fmt_duration(elapsed)} | ETA ?"
    return f"elapsed {_fmt_duration(elapsed)} | ETA ~{_fmt_duration((elapsed / done) * remaining)}"


def _write_analysis_preserving_hints(out_path: Path, result: MediaAnalysis) -> None:
    """Write *result* to *out_path*, preserving any existing top-level `export_hints`."""
    if result.export_hints is None and out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and prev.get("export_hints"):
                result = result.model_copy(update={"export_hints": ExportHints.model_validate(prev["export_hints"])})
        except Exception:
            pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(result.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")


def output_path_for(item_source: Path, output_dir: Path | None) -> Path:
    """Return the JSON output path for a media item.

    Defaults to the same directory as the source file, named '<stem>_analysis.json'.
    """
    target_dir = output_dir if output_dir is not None else item_source.parent
    return target_dir / f"{item_source.stem}_analysis.json"


def _finish_batch_job(
    gemini: GeminiAnalyzer,
    state: BatchJobState,
    state_file: Path,
    poll_sec: float,
) -> None:
    """Poll a submitted Gemini Batch job, write all per-clip JSONs, and clean up checkpoint."""
    last_state = ""

    def _on_poll(job_name: str, job_state: str) -> None:
        nonlocal last_state
        if job_state != last_state:
            console.print(f"  Batch job [cyan]{job_name}[/cyan] -> [bold]{job_state}[/bold]")
            last_state = job_state

    raw_responses, usage = gemini.poll_and_download_batch(
        job_name=state.job_name,
        poll_interval_sec=poll_sec,
        on_poll=_on_poll,
    )

    failed_clips: list[str] = []
    for p in state.items:
        try:
            result = MediaAnalyzerPipeline.finalize_batch_item(p, raw_responses)
        except Exception as exc:
            failed_clips.append(p.clip_id)
            console.print(f"  [yellow]Warning: failed to parse batch output for {p.clip_id}: {exc}[/yellow]")
            continue

        # If a video had requests but every chunk failed to parse, skip writing so it can be re-run cleanly
        if not p.is_photo and p.request_keys and result.summary.startswith("VLM skipped"):
            failed_clips.append(p.clip_id)
            console.print(
                f"  [yellow]Warning: malformed/missing VLM response for {p.clip_id}; skipping write so it can be re-run.[/yellow]"
            )
            continue

        out_path = Path(p.out_file)
        _write_analysis_preserving_hints(out_path, result)
        seg_part = f" ({len(result.segments)} segs)" if result.segments is not None else ""
        console.print(f"  -> Wrote [green]{out_path}[/green]{seg_part}")

    if failed_clips:
        console.print(
            f"\n[yellow]{len(failed_clips)} clip(s) skipped due to malformed batch responses: {', '.join(failed_clips)}[/yellow]"
        )

    tot_cost = usage.estimate_cost_usd(state.model, batch=True)
    cost_str = f"${tot_cost:.4f}" if tot_cost is not None else "n/a"
    console.print(
        f"\n[bold]Batch API usage ({len(state.items)} file(s), {state.model}, 50% batch discount):[/bold] "
        f"{usage.input_tokens:,} input, {usage.output_tokens:,} output, "
        f"{usage.thought_tokens:,} thought tokens ({usage.calls} requests) | "
        f"[bold green]Est. cost: {cost_str}[/bold green]"
    )
    state_file.unlink(missing_ok=True)


@app.command()
def run(
    input_path: Path | None = typer.Argument(
        None,
        exists=True,
        help="Path to a single media file or a folder of videos and photos.",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Optional directory for JSON outputs. Defaults to the same folder as each input file.",
    ),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Scan subdirectories recursively."),
    skip: int = typer.Option(0, "--skip", "-s", min=0, help="Skip the first N discovered media items."),
    limit: int | None = typer.Option(
        None, "--limit", "-n", min=1, help="Process at most N media items (after --skip)."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Re-analyze even if output JSON exists."),
    runner: str = typer.Option(
        "cli",
        "--runner",
        help="VLM runner: 'cli' (Antigravity CLI `agy` via subscription, default) or 'api' (Gemini API via GEMINI_API_KEY).",
    ),
    model: str = typer.Option("gemini-4-hydrogen", "--model", help="Gemini model ID."),
    thinking_level: str = typer.Option(
        "LOW",
        "--thinking-level",
        help="Gemini thinking level (LOW/MEDIUM/HIGH for Hydrogen; MINIMAL supported on Flash).",
    ),
    media_resolution: str = typer.Option(
        "MEDIUM", "--media-resolution", help="Gemini vision resolution (LOW/MEDIUM/HIGH). Default: MEDIUM."
    ),
    batch: bool = typer.Option(
        False, "--batch", help="Use Gemini Batch API (50% cost discount; saves resumable checkpoint to .batch_state/)."
    ),
    resume_batch: Path | None = typer.Option(
        None,
        "--resume-batch",
        exists=True,
        help="Resume polling & finalizing an interrupted --batch job from its state JSON.",
    ),
    batch_poll_sec: float = typer.Option(15.0, "--batch-poll-sec", help="Polling interval (seconds) for --batch jobs."),
    workers: int = typer.Option(
        3, "--workers", "-w", min=1, help="Parallel worker threads for local prep in --batch mode."
    ),
    sample_fps: float = typer.Option(1.0, "--sample-fps", help="Frame sampling rate (fps) for YOLO/metrics."),
    segment_sec: float = typer.Option(2.0, "--segment-sec", help="Base segment window duration in seconds."),
    max_segment_sec: float = typer.Option(24.0, "--max-segment-sec", help="Max duration of a merged steady segment."),
    merge_similarity: float = typer.Option(
        0.72,
        "--merge-similarity",
        help="Visual similarity threshold [0..1] for merging adjacent segments (1.0 disables).",
    ),
    yolo_model: str = typer.Option("yolo11n.pt", "--yolo-model", help="Ultralytics YOLO model weights."),
    whisper_model: str = typer.Option("base", "--whisper-model", help="faster-whisper model size."),
    skip_vlm: bool = typer.Option(False, "--skip-vlm", help="Skip Gemini API calls (local YOLO + Whisper only)."),
    skip_whisper: bool = typer.Option(False, "--skip-whisper", help="Skip Whisper audio transcription."),
    save_debug_sheets: Path | None = typer.Option(
        None, "--save-debug-sheets", help="Optional directory to save dewarped 2x2 contact sheets for inspection."
    ),
) -> None:
    """Analyze media files and write one objective JSON description per clip."""
    load_dotenv()

    if resume_batch is not None:
        state = BatchJobState.model_validate_json(resume_batch.read_text(encoding="utf-8"))
        console.print(
            f"Resuming Gemini Batch job [cyan]{state.job_name}[/cyan] ({len(state.items)} file(s), {state.model})..."
        )
        gemini = GeminiAnalyzer(model=state.model, thinking_level=thinking_level)
        _finish_batch_job(gemini, state, resume_batch, poll_sec=batch_poll_sec)
        return

    if input_path is None:
        console.print("[red]Error: Provide an INPUT_PATH or --resume-batch <state.json>.[/red]")
        raise typer.Exit(code=2)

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

    if runner not in ("cli", "api"):
        raise typer.BadParameter("runner must be one of: cli, api")
    effective_runner = "api" if batch else runner

    cfg = PipelineConfig(
        model=model,
        thinking_level=thinking_level,
        media_resolution=media_resolution,
        runner=effective_runner,  # type: ignore[arg-type]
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

    if batch and not skip_vlm:
        assert isinstance(pipeline.gemini, GeminiAnalyzer)
        to_process = []
        for idx, item in enumerate(items, start=1):
            out_file = output_path_for(item.source_path, output_dir)
            if out_file.exists() and not overwrite:
                console.print(
                    f"[{idx}/{len(items)}] [dim]Skipping {item.source_path.name} ({out_file.name} exists)[/dim]"
                )
                continue
            to_process.append((item, out_file))

        if not to_process:
            console.print("[dim]All selected files already have analysis JSONs.[/dim]")
            return

        prepared_items: list[PreparedBatchItem] = []
        t_prep_start = time.monotonic()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
            jsonl_path = Path(tmp.name)
            if workers <= 1 or len(to_process) == 1:
                for idx, (item, out_file) in enumerate(to_process, start=1):
                    console.print(
                        f"[{idx}/{len(to_process)}] Preparing local signals for [bold]{item.source_path.name}[/bold] ({item.media_type})..."
                    )
                    prepared_items.append(pipeline.prepare_batch_item(item, out_file, tmp))
                    eta_str = _eta_suffix(idx, len(to_process), time.monotonic() - t_prep_start)
                    console.print(
                        f"  [{idx}/{len(to_process)} | {eta_str}] Prepared [bold]{item.source_path.name}[/bold]"
                    )
            else:
                console.print(
                    f"Preparing local signals for {len(to_process)} file(s) using {workers} parallel workers..."
                )
                done_count = 0
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    future_map = {
                        pool.submit(pipeline.build_batch_item, item, out_file): item for item, out_file in to_process
                    }
                    for fut in as_completed(future_map):
                        item = future_map[fut]
                        prepared, entries = fut.result()
                        for entry in entries:
                            tmp.write(json.dumps(entry) + "\n")
                        prepared_items.append(prepared)
                        done_count += 1
                        eta_str = _eta_suffix(done_count, len(to_process), time.monotonic() - t_prep_start)
                        console.print(
                            f"  [{done_count}/{len(to_process)} | {eta_str}] Prepared [bold]{item.source_path.name}[/bold] ({len(entries)} req)"
                        )

        try:
            total_reqs = sum(len(p.request_keys) for p in prepared_items)
            if total_reqs == 0:
                for p in prepared_items:
                    result = MediaAnalyzerPipeline.finalize_batch_item(p, {})
                    out_path = Path(p.out_file)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(result.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
                    console.print(f"  -> Wrote [green]{out_path}[/green] [dim](dark/obstructed — 0 API calls)[/dim]")
                return
            console.print(
                f"\nSubmitting Gemini Batch API job ({total_reqs} request(s) for {len(prepared_items)} file(s))..."
            )
            job_name = pipeline.gemini.submit_batch_jsonl(
                jsonl_path=jsonl_path,
                display_name=f"video-analyzer-{len(prepared_items)}-files",
            )
        finally:
            jsonl_path.unlink(missing_ok=True)

        state_dir = Path(".batch_state")
        state_dir.mkdir(parents=True, exist_ok=True)
        safe_id = job_name.replace("/", "_")
        state_file = state_dir / f"{safe_id}.json"
        state = BatchJobState(job_name=job_name, model=model, items=prepared_items)
        state_file.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"  Saved resumable checkpoint -> [cyan]{state_file}[/cyan]")
        console.print(f"  [dim]If interrupted, resume with: poetry run analyze-media --resume-batch {state_file}[/dim]")

        _finish_batch_job(pipeline.gemini, state, state_file, poll_sec=batch_poll_sec)
        return

    analyzed_count = 0
    t_run_start = time.monotonic()
    for idx, item in enumerate(items, start=1):
        out_file = output_path_for(item.source_path, output_dir)
        if out_file.exists() and not overwrite:
            console.print(f"[{idx}/{len(items)}] [dim]Skipping {item.source_path.name} ({out_file.name} exists)[/dim]")
            continue

        console.print(f"[{idx}/{len(items)}] Analyzing [bold]{item.source_path.name}[/bold] ({item.media_type})...")
        result = pipeline.analyze(item)
        _write_analysis_preserving_hints(out_file, result)
        analyzed_count += 1

        seg_part = f", {len(result.segments)} segs" if result.segments is not None else ""
        usage_str = ""
        if pipeline.gemini is not None:
            u = pipeline.gemini.last_usage
            if effective_runner == "cli":
                cost_part = " | agy subscription"
            else:
                cost = u.estimate_cost_usd(model)
                cost_part = f" | est. ${cost:.4f}" if cost is not None else ""
            usage_str = (
                f" [dim]({u.input_tokens:,} in / {u.output_tokens:,} out"
                f" + {u.thought_tokens:,} thought{seg_part}{cost_part})[/dim]"
            )
        eta_str = _eta_suffix(analyzed_count, len(items) - (idx - analyzed_count), time.monotonic() - t_run_start)
        console.print(f"  -> Wrote [green]{out_file}[/green]{usage_str} [dim][{eta_str}][/dim]")

    if pipeline.gemini is not None and analyzed_count > 0:
        tot = pipeline.gemini.total_usage
        if effective_runner == "cli":
            console.print(
                f"\n[bold]Analysis usage ({analyzed_count} file(s), {model} via agy CLI):[/bold] "
                f"{tot.input_tokens:,} input, {tot.output_tokens:,} output, "
                f"{tot.thought_tokens:,} thought tokens ({tot.calls} CLI calls) | "
                f"[bold green]Included in subscription[/bold green]"
            )
        else:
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
