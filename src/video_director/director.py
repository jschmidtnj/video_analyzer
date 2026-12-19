"""Director Agent powered by the official Google Antigravity Python SDK."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from video_director.agy_runner import (
    _format_agy_stream_event as _format_agy_stream_event,
)
from video_director.agy_runner import (
    _parse_agy_stream_event as _parse_agy_stream_event,
)
from video_director.agy_runner import (
    build_agy_cli_command as build_agy_cli_command,
)
from video_director.agy_runner import (
    resolve_agy_bin,
    run_agy_subprocess,
)
from video_director.catalog import (
    MediaCatalog,
    format_inspected_clips,
    inspect_catalog_clips,
    search_catalog_entries,
)
from video_director.preview import render_previews
from video_director.remote import DriveMediaFetcher
from video_director.schemas import AspectRatio, EditPlan, OutputProjection

DirectorRunner = Literal["sdk", "cli"]

DIRECTOR_SYSTEM_INSTRUCTIONS = """\
You are an expert Video Director and Editor creating or refining an edit plan
for a video exported as editor export data or stitched with FFmpeg.

Workflow (use your fast native tools — do NOT read the full catalog.json file):
1. Read `.agents/skills/director/references/cinematography.md` for editorial
   principles and framing/export invariants.
2. Read `catalog_index.json` (compact) or call `search_catalog(...)` to shortlist
   strong candidate clips across the media library.
3. Call `inspect_clips([...])` ONLY for your shortlisted clip filenames to get
   exact segment timestamps, speech timings, and spherical `yaw`/`pitch` data.
4. Call `save_edit_plan(plan_json)` to validate (Pydantic + on-disk file check)
   and write the plan. If it returns validation errors, fix them and call
   `save_edit_plan` again until it succeeds.
5. Before each major batch of tool calls, emit a single concise sentence
   summarizing what you're doing next so progress logs stay informative.
"""


def build_director_tools(
    catalog: MediaCatalog,
    output_plan_path: Path,
    check_files: bool = True,
) -> list[Callable]:
    """Build native Python tools bound to *catalog* and *output_plan_path* for the SDK Agent."""

    def search_catalog(
        query: str = "",
        media_type: str = "",
        min_sharpness: float = 0.0,
        limit: int = 25,
    ) -> str:
        """Search the media catalog by keyword, media type, and minimum sharpness.

        Args:
            query: Space-separated keywords matched against summary, tags, activity, environment, and segment text.
            media_type: Optional filter: video_360, video_flat, photo_360, or photo_flat.
            min_sharpness: Optional minimum segment sharpness (0.0 to 1.0).
            limit: Maximum number of matching clips to return (default 25).
        """
        results = search_catalog_entries(
            catalog,
            query=query,
            media_type=media_type,
            min_sharpness=min_sharpness,
            limit=limit,
        )
        return json.dumps(results, indent=2)

    def inspect_clips(filenames: list[str]) -> str:
        """Return compact segment timestamps, quality metrics, and primary/secondary object yaw/pitch coordinates.

        Args:
            filenames: List of clip filenames (or stems) to inspect.
        """
        matched = inspect_catalog_clips(catalog, filenames)
        return format_inspected_clips(matched)

    def save_edit_plan(plan_json: str) -> str:
        """Validate a JSON string against the EditPlan schema (+ on-disk files) and write it to disk.

        Args:
            plan_json: Complete EditPlan JSON string.
        """
        try:
            plan = EditPlan.model_validate_json(plan_json)
        except (ValidationError, ValueError) as exc:
            return f"VALIDATION ERROR:\n{exc}"

        if check_files:
            missing = plan.validate_files_exist()
            if missing:
                return "MISSING SOURCE FILES:\n" + "\n".join(f"- {m}" for m in missing)

        output_plan_path.parent.mkdir(parents=True, exist_ok=True)
        output_plan_path.write_text(plan.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
        return (
            f"OK: saved valid EditPlan to `{output_plan_path}` "
            f"({len(plan.scenes)} scenes, {plan.total_duration:.1f}s total)."
        )

    return [search_catalog, inspect_clips, save_edit_plan]


DEFAULT_EDIT_PLAN_SCHEMA_PATH = Path(".agents/skills/director/references/edit_plan_schema.json")


def write_edit_plan_schema(path: Path = DEFAULT_EDIT_PLAN_SCHEMA_PATH) -> Path:
    """Write the live EditPlan JSON schema to a gitignored skill reference file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(EditPlan.model_json_schema(), indent=2) + "\n", encoding="utf-8")
    return path


def build_director_prompt(
    catalog_path: Path,
    output_plan_path: Path,
    creative_prompt: str,
    target_duration_sec: int | None = None,
    aspect_ratio: AspectRatio = "16:9",
    project_name: str = "video_recap",
    catalog_index_path: Path | None = None,
    schema_path: Path | None = None,
    projection: OutputProjection = "flat",
) -> str:
    """Build the task prompt passed to the Antigravity Director Agent."""
    resolved_schema = write_edit_plan_schema(schema_path or DEFAULT_EDIT_PLAN_SCHEMA_PATH)
    index_line = f"- **Compact catalog index:** `{catalog_index_path}`\n" if catalog_index_path is not None else ""
    duration_line = (
        f"- **Target total duration:** ~{target_duration_sec} seconds\n" if target_duration_sec is not None else ""
    )
    eff_aspect: AspectRatio = "2:1" if projection == "360" else aspect_ratio
    projection_note = (
        "- **Output projection:** `360` (2:1 equirectangular 360° video for YouTube 360° / VR / 360° editing)\n"
        '  - Set `"projection": "360"` and `"aspect_ratio": "2:1"` in the EditPlan.\n'
        "  - Only select `video_360` (and `photo_360`) clips — do not include `video_flat` or `photo_flat` scenes.\n"
        "  - Choose accurate `yaw` keyframe(s) (and optional `track_object`) so each scene opens centered on the main subject at forward center (`yaw=0°` after export) and smoothly guides yaw if the action shifts. Keep `pitch: 0.0` (horizon stays gravity-leveled in 360° output) and avoid parking the primary subject on the dual-lens seam (`yaw = ±90°`).\n"
        if projection == "360"
        else f"- **Output projection:** `flat`\n- **Aspect ratio:** {eff_aspect}\n"
    )
    return (
        f"Create an `EditPlan` JSON file at `{output_plan_path}`.\n\n"
        f"- **Project name:** {project_name}\n"
        f"{index_line}"
        f"- **Full catalog:** `{catalog_path}` (inspect shortlisted clips only — do not read end-to-end)\n"
        f"- **EditPlan JSON schema:** `{resolved_schema}` (read this file for exact field names and constraints)\n"
        f"- **Creative brief:** {creative_prompt}\n"
        f"{duration_line}"
        f"{projection_note}"
    )


def _validate_written_plan(
    output_plan_path: Path,
    check_files: bool = True,
    fetcher: DriveMediaFetcher | None = None,
) -> tuple[EditPlan | None, str | None]:
    """Validate *output_plan_path* in Python and return (EditPlan, error_message)."""
    if not output_plan_path.exists():
        return None, f"File `{output_plan_path}` was not saved. Call `save_edit_plan(plan_json)` to write it."
    try:
        plan = EditPlan.model_validate_json(output_plan_path.read_text(encoding="utf-8"))
    except (ValidationError, ValueError) as exc:
        return None, f"EditPlan schema validation failed:\n{exc}\nPlease fix and call `save_edit_plan`."

    if check_files:
        root = Path(plan.source_dir)
        active_fetcher = fetcher if fetcher is not None else DriveMediaFetcher.from_env()
        missing: list[str] = []
        drive_warned = False
        for scene in plan.scenes:
            for label, src in [
                (scene.id, scene.resolve_source_path(root)),
                *((f"{scene.id} (photo)", p.resolve_source_path(root)) for p in scene.photos),
            ]:
                if src.exists():
                    continue
                if active_fetcher is not None:
                    try:
                        if active_fetcher.has_remote(src.name):
                            continue
                    except Exception as exc:
                        if not drive_warned:
                            print(
                                f"[director] Warning: Google Drive check unavailable ({exc}); "
                                f"skipping remote existence check for missing local clip(s).",
                                flush=True,
                            )
                            drive_warned = True
                        continue
                missing.append(f"{label}: missing {src}")
        if missing:
            return None, (
                "Some source_file paths do not exist on disk (or in Google Drive archive):\n"
                + "\n".join(f"- {m}" for m in missing)
                + "\nPlease fix and call `save_edit_plan`."
            )
    return plan, None


DEFAULT_DIRECTOR_MODEL = "gemini-4-neon"
DEFAULT_THINKING_LEVEL = "medium"


async def _run_agent_session(
    catalog_path: Path,
    output_plan_path: Path,
    initial_prompt: str,
    model: str = DEFAULT_DIRECTOR_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    previews_dir: Path | None = None,
    enable_preview_qa: bool = True,
    max_validation_retries: int = 2,
    check_files: bool = True,
    stream_output: bool = True,
) -> EditPlan:
    """Core Antigravity SDK session with native tools, validation retry, and visual preview QA."""
    try:
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig
        from google.antigravity.models import (
            GeminiAPIEndpoint,
            GeminiModelOptions,
            ModelTarget,
            ModelType,
            ThinkingLevel,
        )
        from google.antigravity.types import from_file
    except ImportError as exc:
        raise RuntimeError(
            "The official Antigravity Python SDK is not installed. Install it with: `poetry add google-antigravity`."
        ) from exc

    catalog = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    tools = build_director_tools(catalog, output_plan_path, check_files=check_files)
    level = ThinkingLevel(thinking_level.lower())
    model_target = ModelTarget(
        name=model,
        types=[ModelType.TEXT],
        endpoint=GeminiAPIEndpoint(
            options=GeminiModelOptions(thinking_level=level),
        ),
    )
    config = LocalAgentConfig(
        system_instructions=DIRECTOR_SYSTEM_INSTRUCTIONS,
        capabilities=CapabilitiesConfig(),
        tools=tools,
        model=model_target,
    )

    async def _send_and_validate(agent, message) -> EditPlan:
        cur_msg = message
        for attempt in range(max_validation_retries + 1):
            response = await agent.chat(cur_msg)
            async for token in response:
                if stream_output:
                    sys.stdout.write(token)
                    sys.stdout.flush()
            if stream_output:
                print()

            plan, err = _validate_written_plan(output_plan_path, check_files=check_files)
            if plan is not None:
                return plan
            if attempt >= max_validation_retries:
                raise ValueError(f"Director Agent failed validation after {attempt + 1} attempts:\n{err}")
            cur_msg = f"Validation error on `{output_plan_path}`:\n\n{err}\n\nPlease fix and call `save_edit_plan`."
        raise RuntimeError("Unexpected exit from Director Agent validation loop.")

    async with Agent(config) as agent:
        plan = await _send_and_validate(agent, initial_prompt)

        if enable_preview_qa:
            p_dir = previews_dir or (output_plan_path.parent / "previews")
            preview_files = render_previews(plan, output_dir=p_dir)
            contact_sheets = sorted(p_dir.glob("contact_sheet*.jpg"))
            if contact_sheets:
                sheet_names = ", ".join(p.name for p in contact_sheets)
                qa_prompt = (
                    f"I rendered `.lrv` proxy previews into `{p_dir}` ({len(preview_files)} files). "
                    f"Attached are the paginated contact sheets ({sheet_names}); "
                    f"animated `[PAN]` tiles show Start (left) -> End (right).\n\n"
                    f"Visually inspect every tile for:\n"
                    f'1. Cropped heads/faces or off-center subjects (lift `pitch`, widen `fov`, or set `track_object: "person"`).\n'
                    f"2. Dark, blurry, obstructed, or visually repetitive shots (adjust trim or swap clip via `search_catalog`/`inspect_clips`).\n\n"
                    f"If any scene needs improvement, call `save_edit_plan(plan_json)` with the updated plan; "
                    f"otherwise confirm the framing looks good."
                )
                before_mtime = output_plan_path.stat().st_mtime_ns
                attachments = [from_file(str(p)) for p in contact_sheets]
                plan = await _send_and_validate(agent, [qa_prompt, *attachments])
                if output_plan_path.stat().st_mtime_ns != before_mtime:
                    render_previews(plan, output_dir=p_dir)

        return plan


async def run_director_agent_async(
    catalog_path: Path,
    output_plan_path: Path,
    creative_prompt: str,
    target_duration_sec: int | None = None,
    aspect_ratio: AspectRatio = "16:9",
    project_name: str = "video_recap",
    catalog_index_path: Path | None = None,
    model: str = DEFAULT_DIRECTOR_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    previews_dir: Path | None = None,
    enable_preview_qa: bool = True,
    max_validation_retries: int = 2,
    check_files: bool = True,
    stream_output: bool = True,
    projection: OutputProjection = "flat",
) -> EditPlan:
    """Create a new EditPlan via the Antigravity SDK Director Agent."""
    prompt = build_director_prompt(
        catalog_path=catalog_path,
        output_plan_path=output_plan_path,
        creative_prompt=creative_prompt,
        target_duration_sec=target_duration_sec,
        aspect_ratio=aspect_ratio,
        project_name=project_name,
        catalog_index_path=catalog_index_path,
        projection=projection,
    )
    return await _run_agent_session(
        catalog_path=catalog_path,
        output_plan_path=output_plan_path,
        initial_prompt=prompt,
        model=model,
        thinking_level=thinking_level,
        previews_dir=previews_dir,
        enable_preview_qa=enable_preview_qa,
        max_validation_retries=max_validation_retries,
        check_files=check_files,
        stream_output=stream_output,
    )


def _run_agy_cli_session(
    catalog_path: Path,
    output_plan_path: Path,
    initial_prompt: str,
    model: str = DEFAULT_DIRECTOR_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    previews_dir: Path | None = None,
    enable_preview_qa: bool = True,
    max_validation_retries: int = 2,
    check_files: bool = True,
    agy_bin: str = "agy",
) -> EditPlan:
    """Run the Director Agent via Antigravity CLI (`agy -p`) using subscription OAuth instead of API credits."""
    resolved_agy = resolve_agy_bin(agy_bin)

    catalog = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    source_dir = Path(catalog.source_dir).resolve()
    add_dirs = [source_dir] if source_dir.exists() else []
    p_dir = previews_dir or (output_plan_path.parent / "previews")
    has_360 = any(e.type in ("video_360", "photo_360") for e in catalog.entries)

    peek_cmd_line = (
        f"- `poetry run video-director peek-clip -o {p_dir} {source_dir}/<file1>@<sec> {source_dir}/<file2>@<sec> ...` "
        f"(batches multiple 360° compass peeks in one fast call)\n"
        if has_360
        else ""
    )
    pre_draft_peek = (
        f"Before writing `{output_plan_path}`, run fast batched `peek-clip` calls across 2-3 competing 360° "
        f"candidates for every major chapter/activity so you visually discover the strongest clips and exact "
        f"yaw angles up front. "
        if has_360
        else ""
    )

    qa_instructions = ""
    if enable_preview_qa:
        qa_instructions = (
            f"\n- `poetry run video-director preview-edit {output_plan_path} -o {p_dir}` "
            f"(renders fast preview contact sheets; omit `--video` during QA)\n\n"
            f"{pre_draft_peek}"
            f"After writing `{output_plan_path}`, run `validate-plan` and `preview-edit`, then visually inspect "
            f"`{p_dir}/contact_sheet*.jpg` (checking both Start and End of every tile). Before editing, explicitly "
            f"list every visual defect you see across the tiles (clipped faces, obstructions, dark/empty frames, "
            f"missing subjects, or dropped key activities). Drop or replace weak or off-subject scenes rather than "
            f"forcing a bad clip to work, and use `edit_file` for targeted scene fixes instead of rewriting the "
            f"whole JSON. Re-run `validate-plan` + `preview-edit` and inspect the updated contact sheets until "
            f"every tile is clean and speech warnings are resolved."
        )

    cli_prompt = (
        f"{initial_prompt}\n\n"
        f"Note: Read `.agents/skills/director/references/cinematography.md` for framing and pacing guidance, "
        f"and read `catalog_index.json` directly with your file-reading tool. "
        f"Write `{output_plan_path}` directly as JSON.\n\n"
        f"You have direct access to these `video-director` CLI commands:\n"
        f"- `poetry run video-director inspect-clips {catalog_path} <file1> <file2> ...`\n"
        f"{peek_cmd_line}"
        f"- `poetry run video-director validate-plan {output_plan_path} --catalog {catalog_path}` "
        f"(checks schema, source files, and speech-boundary cuts)"
        f"{qa_instructions}\n\n"
        f"Before each major batch of tool calls (shortlisting, inspecting clips, drafting, or QA), "
        f"output a brief 1-sentence progress note summarizing what you're doing next."
    )

    session_fetcher = DriveMediaFetcher.from_env() if check_files else None

    def _invoke_and_validate(prompt_text: str, continue_session: bool) -> EditPlan:
        cur_prompt = prompt_text
        cont = continue_session
        for attempt in range(max_validation_retries + 1):
            cmd = build_agy_cli_command(
                prompt=cur_prompt,
                model=model,
                thinking_level=thinking_level,
                add_dirs=add_dirs,
                continue_session=cont,
                stream_json=True,
                agy_bin=resolved_agy,
            )
            run_agy_subprocess(cmd, stream_output=True)
            plan, err = _validate_written_plan(output_plan_path, check_files=check_files, fetcher=session_fetcher)
            if plan is not None:
                return plan
            if attempt >= max_validation_retries:
                raise ValueError(f"Director CLI failed validation after {attempt + 1} attempts:\n{err}")
            cur_prompt = (
                f"Validation error on `{output_plan_path}`:\n\n{err}\n\nPlease fix and rewrite `{output_plan_path}`."
            )
            cont = True
        raise RuntimeError("Unexpected exit from Director CLI validation loop.")

    plan = _invoke_and_validate(cli_prompt, continue_session=False)

    if enable_preview_qa:
        plan_mtime = output_plan_path.stat().st_mtime
        existing_sheets = list(p_dir.glob("contact_sheet*.jpg")) if p_dir.exists() else []
        sheets_fresh = bool(existing_sheets) and all(s.stat().st_mtime >= plan_mtime for s in existing_sheets)
        if not sheets_fresh:
            render_previews(plan, output_dir=p_dir)

    return plan


def run_director_agent(
    catalog_path: Path,
    output_plan_path: Path,
    creative_prompt: str,
    target_duration_sec: int | None = None,
    aspect_ratio: AspectRatio = "16:9",
    project_name: str = "video_recap",
    catalog_index_path: Path | None = None,
    model: str = DEFAULT_DIRECTOR_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    runner: DirectorRunner = "cli",
    previews_dir: Path | None = None,
    enable_preview_qa: bool = True,
    max_validation_retries: int = 2,
    check_files: bool = True,
    stream_output: bool = True,
    projection: OutputProjection = "flat",
) -> EditPlan:
    """Run the Director Agent via either the Antigravity Python SDK (`sdk`) or Antigravity CLI (`cli`)."""
    if runner == "cli":
        prompt = build_director_prompt(
            catalog_path=catalog_path,
            output_plan_path=output_plan_path,
            creative_prompt=creative_prompt,
            target_duration_sec=target_duration_sec,
            aspect_ratio=aspect_ratio,
            project_name=project_name,
            catalog_index_path=catalog_index_path,
            projection=projection,
        )
        return _run_agy_cli_session(
            catalog_path=catalog_path,
            output_plan_path=output_plan_path,
            initial_prompt=prompt,
            model=model,
            thinking_level=thinking_level,
            previews_dir=previews_dir,
            enable_preview_qa=enable_preview_qa,
            max_validation_retries=max_validation_retries,
            check_files=check_files,
        )
    return asyncio.run(
        run_director_agent_async(
            catalog_path=catalog_path,
            output_plan_path=output_plan_path,
            creative_prompt=creative_prompt,
            target_duration_sec=target_duration_sec,
            aspect_ratio=aspect_ratio,
            project_name=project_name,
            catalog_index_path=catalog_index_path,
            model=model,
            thinking_level=thinking_level,
            previews_dir=previews_dir,
            enable_preview_qa=enable_preview_qa,
            max_validation_retries=max_validation_retries,
            check_files=check_files,
            stream_output=stream_output,
            projection=projection,
        )
    )


def run_refine_agent(
    plan_path: Path,
    catalog_path: Path,
    feedback: str,
    output_plan_path: Path | None = None,
    model: str = DEFAULT_DIRECTOR_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    runner: DirectorRunner = "cli",
    previews_dir: Path | None = None,
    enable_preview_qa: bool = True,
    check_files: bool = True,
    stream_output: bool = True,
) -> EditPlan:
    """Refine an existing EditPlan in place (or to *output_plan_path*) based on user feedback."""
    current_json = plan_path.read_text(encoding="utf-8")
    target_out = output_plan_path or plan_path
    refine_prompt = (
        f"Read `.agents/skills/director/references/refine.md` and refine the existing `EditPlan` below according to "
        f"this feedback, writing the updated JSON to `{target_out}`.\n\n"
        f"**Feedback:** {feedback}\n\n"
        f"Full catalog (inspect shortlisted clips only): `{catalog_path}`\n\n"
        f"Current `EditPlan`:\n```json\n{current_json}\n```\n"
    )
    if runner == "cli":
        return _run_agy_cli_session(
            catalog_path=catalog_path,
            output_plan_path=target_out,
            initial_prompt=refine_prompt,
            model=model,
            thinking_level=thinking_level,
            previews_dir=previews_dir,
            enable_preview_qa=enable_preview_qa,
            check_files=check_files,
        )
    return asyncio.run(
        _run_agent_session(
            catalog_path=catalog_path,
            output_plan_path=target_out,
            initial_prompt=refine_prompt,
            model=model,
            thinking_level=thinking_level,
            previews_dir=previews_dir,
            enable_preview_qa=enable_preview_qa,
            check_files=check_files,
            stream_output=stream_output,
        )
    )


def audit_exported_plan(
    plan_path: Path,
    exports_dir: Path,
    model: str = DEFAULT_DIRECTOR_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    check_files: bool = True,
    agy_bin: str = "agy",
    projection: OutputProjection | None = None,
    cache_dir: Path | None = None,
    only_scenes: list[str] | None = None,
) -> tuple[EditPlan, list[int]]:
    """Visually QA post-export horizon-leveled contact sheets via `agy` and return (updated_plan, changed_1based_indices)."""
    from video_director.exporter import render_export_contact_sheets
    from video_director.preview import safe_slug

    resolved_agy = resolve_agy_bin(agy_bin, hint="Install the Antigravity CLI (`agy`) to run audit-export.")

    before_plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    eff_proj = projection or before_plan.projection
    audit_plan = (
        before_plan.model_copy(
            update={"scenes": [sc for sc in before_plan.scenes if sc.media_type in ("video_360", "photo_360")]}
        )
        if eff_proj == "360"
        else before_plan
    )
    sheets = sorted(exports_dir.glob("export_contact_sheet*.jpg"))
    if not sheets:
        clips = [exports_dir / f"{i:02d}_{safe_slug(sc.id)}.mp4" for i, sc in enumerate(audit_plan.scenes, start=1)]
        sheets = render_export_contact_sheets(audit_plan, clips, output_dir=exports_dir, projection=eff_proj)
    if not sheets:
        raise FileNotFoundError(
            f"No exported clips or export_contact_sheet*.jpg found in {exports_dir}. Run `export-clips` first."
        )

    sheet_paths = ", ".join(str(p) for p in sheets)
    source_dir = Path(before_plan.source_dir).resolve()
    add_dirs = [source_dir] if source_dir.exists() else []
    proj_note = (
        "- **Export projection:** `360` (tiles show the forward `yaw=0°` center view of each recentered 360° clip; "
        "fix off-subject framing by adjusting `yaw` keyframes or `start`/`end` trims — leave `pitch` at `0.0` so the "
        "360° horizon stays level).\n"
        if eff_proj == "360"
        else ""
    )
    scope_note = ""
    if only_scenes:
        wanted = {tok.strip().lower() for item in only_scenes for tok in item.split(",") if tok.strip()}
        matched_labels = [
            f"#{i:02d} `{sc.id}`"
            for i, sc in enumerate(before_plan.scenes, start=1)
            if str(i) in wanted or f"{i:02d}" in wanted or sc.id.lower() in wanted
        ]
        if not matched_labels:
            raise ValueError(f"No scenes in {plan_path} matched --scenes filter: {only_scenes}")
        scope_note = (
            f"- **Scope restriction:** ONLY audit and edit {', '.join(matched_labels)}. "
            "Leave every other scene in `edit_plan.json` completely untouched.\n"
        )
    if cache_dir is not None:
        stitch_cache_dir = cache_dir
    elif (exports_dir / ".stitch_cache").exists():
        stitch_cache_dir = exports_dir / ".stitch_cache"
    elif (exports_dir.parent / ".stitch_cache").exists():
        stitch_cache_dir = exports_dir.parent / ".stitch_cache"
    else:
        stitch_cache_dir = exports_dir / ".stitch_cache"

    audit_prompt = (
        f"Read `.agents/skills/director/references/export_audit.md` and audit the actual horizon-leveled "
        f"(`flow-state`) post-export contact sheet(s): {sheet_paths}.\n\n"
        f"- **EditPlan to update with `edit_file`:** `{plan_path}`\n"
        f"{scope_note}"
        f"{proj_note}"
        f"- **Cached `flow-state` equirectangulars (use these, NOT raw `.insv`/`.lrv`, if you need `peek-clip`):** "
        f"`{stitch_cache_dir}`\n\n"
        f"Apply targeted fixes with `edit_file` for any defective Start/End tiles, or confirm all scenes look good."
    )

    cmd = build_agy_cli_command(
        prompt=audit_prompt,
        model=model,
        thinking_level=thinking_level,
        add_dirs=add_dirs,
        continue_session=False,
        stream_json=True,
        agy_bin=resolved_agy,
    )
    run_agy_subprocess(cmd, stream_output=True)
    updated_plan, err = _validate_written_plan(plan_path, check_files=check_files)
    if updated_plan is None:
        raise ValueError(f"Post-export audit wrote invalid EditPlan:\n{err}")

    changed: list[int] = []
    if len(updated_plan.scenes) != len(before_plan.scenes):
        changed = list(range(1, len(updated_plan.scenes) + 1))
    else:
        for idx, (old_sc, new_sc) in enumerate(zip(before_plan.scenes, updated_plan.scenes), start=1):
            if old_sc.model_dump() != new_sc.model_dump():
                changed.append(idx)
    return updated_plan, changed
