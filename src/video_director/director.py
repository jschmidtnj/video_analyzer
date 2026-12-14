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
from video_director.schemas import AspectRatio, EditPlan

DirectorRunner = Literal["sdk", "cli"]

DIRECTOR_SYSTEM_INSTRUCTIONS = """\
You are an expert Video Director and 360-degree Editor creating or refining an
edit plan for a video exported as editor export data or stitched with FFmpeg.

Workflow (use your fast native tools — do NOT read the full catalog.json file):
1. Read `catalog_index.json` (compact) or call `search_catalog(...)` to find
   high-sharpness, high-stability candidate clips across the media library.
2. Call `inspect_clips([...])` ONLY for your shortlisted clip filenames to get
   exact segment timestamps and spherical `yaw`/`pitch`/`w`/`h` coordinates.
3. For 360-degree clips (`video_360`, `photo_360`), set `keyframes` using the
   object `yaw` and `pitch` coordinates (`fov` around 80-100 degrees; avoid
   `fov > 104°` to prevent wide-angle edge stretching on faces). Adding 2+
   keyframes produces smooth cosine ease-in-out pans and zooms (`fov` changes)
   on both 360° videos and 360° photos. Avoid parking close subjects right on
   the dual-lens stitch boundary (`yaw = ±90°`) when a cleaner angle near `0°`
   or `±180°` is available. For `photo_flat`, set `ken_burns` (`"zoom_in"`,
   `"zoom_out"`, `"pan_left"`, or `"pan_right"`) for gentle motion. For
   close-up people (`h >= 45°`), lift `pitch` by +6° to +10° and widen `fov`
   to 98-104° so heads are not cropped — or set `track_object: "person"` to
   auto-generate smooth, headroom-biased tracking keyframes.
4. Call `save_edit_plan(plan_json)` to validate (Pydantic + on-disk file check)
   and write the plan. If it returns validation errors, fix them and call
   `save_edit_plan` again until it succeeds.
5. Before each major batch of tool calls (e.g., shortlisting chapters, inspecting
   clips, writing the plan, or reviewing contact sheets), emit a single concise
   sentence explaining your current editorial decision so progress logs stay
   informative.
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


def build_director_prompt(
    catalog_path: Path,
    output_plan_path: Path,
    creative_prompt: str,
    target_duration_sec: int,
    aspect_ratio: AspectRatio,
    project_name: str,
    catalog_index_path: Path | None = None,
) -> str:
    """Build the task prompt passed to the Antigravity Director Agent."""
    schema_json = json.dumps(EditPlan.model_json_schema(), indent=2)
    index_line = f"- **Compact catalog index:** `{catalog_index_path}`\n" if catalog_index_path is not None else ""
    return (
        f"Create an EditPlan for `{output_plan_path}` using your `search_catalog`, "
        f"`inspect_clips`, and `save_edit_plan` tools.\n\n"
        f"- **Project name:** {project_name}\n"
        f"{index_line}"
        f"- **Full catalog (queried via tools):** `{catalog_path}`\n"
        f"- **Creative brief:** {creative_prompt}\n"
        f"- **Target total duration:** ~{target_duration_sec} seconds\n"
        f"- **Aspect ratio:** {aspect_ratio}\n\n"
        f"Call `save_edit_plan(plan_json)` with JSON matching this `EditPlan` schema:\n"
        f"```json\n{schema_json}\n```\n"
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
    target_duration_sec: int = 120,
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
    max_qa_rounds: int = 2,
    max_validation_retries: int = 2,
    check_files: bool = True,
    agy_bin: str = "agy",
) -> EditPlan:
    """Run the Director Agent via Antigravity CLI (`agy -p`) using subscription OAuth instead of API credits."""
    resolved_agy = resolve_agy_bin(agy_bin)

    catalog = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    source_dir = Path(catalog.source_dir).resolve()
    add_dirs = [source_dir] if source_dir.exists() else []

    cli_prompt = (
        f"{initial_prompt}\n\n"
        f"Note: Read `.agents/skills/director/references/cinematography.md` for framing and pacing guidance. "
        f"Write `{output_plan_path}` directly as JSON. To inspect shortlisted clips, ONLY run "
        f"`poetry run video-director inspect-clips {catalog_path} <file1> <file2> ...` or "
        f"`poetry run video-director peek-clip {source_dir}/<file> --t <sec> -o <out.jpg>` "
        f"(do not run other shell commands) and read `catalog_index.json` directly with your file-reading tool. "
        f"Before each major batch of tool calls (shortlisting, inspecting clips, drafting the plan, or QA), "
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

    if enable_preview_qa and max_qa_rounds > 0:
        from video_director.framing import find_speech_boundary_issues

        p_dir = previews_dir or (output_plan_path.parent / "previews")
        for qa_round in range(1, max_qa_rounds + 1):
            for stale_sheet in p_dir.glob("contact_sheet*.jpg"):
                stale_sheet.unlink(missing_ok=True)
            preview_files = render_previews(plan, output_dir=p_dir)
            contact_sheets = sorted(p for p in preview_files if p.name.startswith("contact_sheet"))
            speech_issues = find_speech_boundary_issues(plan, catalog_path=catalog_path)
            if not contact_sheets and not speech_issues:
                break
            print(
                f"[director] Visual QA round {qa_round}/{max_qa_rounds} "
                f"({len(contact_sheets)} contact sheet(s), {len(speech_issues)} speech warning(s))...",
                flush=True,
            )

            sheet_paths = ", ".join(str(p) for p in contact_sheets)
            speech_block = ""
            if speech_issues:
                lines = [
                    f"  - #{it.scene_index:02d} `{it.scene_id}` cuts {it.edge} at {it.cut_time:.1f}s "
                    f'inside [{it.phrase_start:.1f}-{it.phrase_end:.1f}s] "{it.phrase_text}"'
                    for it in speech_issues
                ]
                speech_block = (
                    "\n\n**Speech-boundary warnings (fix these trim points to natural pauses with ~0.15s margin):**\n"
                    + "\n".join(lines)
                )

            if qa_round == 1:
                round_guidance = (
                    "Critique this edit like a senior editor across four checks:\n"
                    "1. **Match the image to the moment:** Compare every tile against what the scene is about "
                    "(its `id`, `title`, `notes`, or spoken reaction). If people are looking at, reacting to, or "
                    "filming something off-screen, the viewer should actually see it — reframe or reveal it from "
                    "the 360° sphere, pair it with a shot that shows it, or drop the clip.\n"
                    "2. **Clip quality & story arc:** Drop mundane, weak, or redundant shots (plain walls, "
                    "feet/pavement, parking lots, awkward indoor angles, dark/empty lead-ins, or near-duplicate "
                    "back-to-back shots) and replace them with stronger moments from the catalog. Weight standout "
                    "highlights with more screen time and make sure the opening and closing shots feel memorable.\n"
                    "3. **Framing, obstructions & motion (inspect BOTH Start left and End right of every tile):** "
                    "Fix off-subject drift, cropped faces, cramped extreme close-ups, straps/shirts/hands/railings, "
                    "or panning onto bystanders. When clearing an obstruction on a 360° shot, run `peek-clip` at "
                    "BOTH start and end timestamps to read exact clean angles instead of guessing. Prefer locked-off "
                    "or subtle push-in framing on close-up dialogue, and account for `flow-state` horizon leveling "
                    '(neutral-to-positive pitch on handheld human shots; negative pitch and `"color_grade": '
                    '"underwater"` on underwater shots).\n'
                    "4. **Timing & speech:** Trim past dead/dark lead-ins, fix any speech-boundary warnings below so "
                    "no clip cuts mid-sentence, and keep total duration within ±5% of the target."
                )
            else:
                round_guidance = (
                    "Verify every change from the previous round on these newly rendered contact sheets:\n"
                    "- Confirm that previously flagged obstructions, dark edges, cropped faces, and speech cuts are "
                    "fully resolved and no new defects were introduced.\n"
                    "- **Only edit scenes with a genuine remaining defect** — do not churn scenes that already look "
                    "strong. If the cut is clean and well-paced, leave the file untouched and confirm it is ready."
                )
            qa_prompt = (
                f"[Visual QA Round {qa_round}/{max_qa_rounds}] Rendered `.lrv` proxy previews into `{p_dir}` "
                f"({len(preview_files)} files). Inspect the contact sheet image(s): {sheet_paths} "
                f"(animated `[PAN]` tiles show Start left -> End right).\n\n"
                f"{round_guidance}\n"
                f"For any 360° tile that needs a better angle, run "
                f"`poetry run video-director peek-clip {source_dir}/<source_file> --t <sec> -o {p_dir}/peek_<scene_id>.jpg` "
                f"and read the 2x2 compass image (0°/+90°/180°/-90°) instead of guessing."
                f"{speech_block}\n\n"
                f"If any scene needs fixing, update `{output_plan_path}` directly; otherwise leave it untouched and confirm."
            )
            before_json = output_plan_path.read_text(encoding="utf-8")
            plan = _invoke_and_validate(qa_prompt, continue_session=True)
            after_json = output_plan_path.read_text(encoding="utf-8")
            if after_json == before_json and not find_speech_boundary_issues(plan, catalog_path=catalog_path):
                print(f"[director] Visual QA converged after round {qa_round} (no further edits).", flush=True)
                break
            if qa_round == max_qa_rounds:
                for stale_sheet in p_dir.glob("contact_sheet*.jpg"):
                    stale_sheet.unlink(missing_ok=True)
                render_previews(plan, output_dir=p_dir)

    return plan


def run_director_agent(
    catalog_path: Path,
    output_plan_path: Path,
    creative_prompt: str,
    target_duration_sec: int = 120,
    aspect_ratio: AspectRatio = "16:9",
    project_name: str = "video_recap",
    catalog_index_path: Path | None = None,
    model: str = DEFAULT_DIRECTOR_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    runner: DirectorRunner = "cli",
    previews_dir: Path | None = None,
    enable_preview_qa: bool = True,
    max_qa_rounds: int = 2,
    max_validation_retries: int = 2,
    check_files: bool = True,
    stream_output: bool = True,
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
        )
        return _run_agy_cli_session(
            catalog_path=catalog_path,
            output_plan_path=output_plan_path,
            initial_prompt=prompt,
            model=model,
            thinking_level=thinking_level,
            previews_dir=previews_dir,
            enable_preview_qa=enable_preview_qa,
            max_qa_rounds=max_qa_rounds,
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
    max_qa_rounds: int = 2,
    check_files: bool = True,
    stream_output: bool = True,
) -> EditPlan:
    """Refine an existing EditPlan in place (or to *output_plan_path*) based on user feedback."""
    current_json = plan_path.read_text(encoding="utf-8")
    target_out = output_plan_path or plan_path
    refine_prompt = (
        f"Refine the existing EditPlan below according to this feedback:\n\n"
        f"**Feedback:** {feedback}\n\n"
        f"Keep scenes that already work well unchanged (so `--skip-existing` avoids re-exporting them), "
        f"use `search_catalog` / `inspect_clips` if you need replacement clips, and call "
        f"`save_edit_plan(plan_json)` to save the updated plan to `{target_out}`.\n\n"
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
            max_qa_rounds=max_qa_rounds,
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
) -> tuple[EditPlan, list[int]]:
    """Visually QA post-export horizon-leveled contact sheets via `agy` and return (updated_plan, changed_1based_indices)."""
    from video_director.exporter import render_export_contact_sheets
    from video_director.preview import safe_slug

    resolved_agy = resolve_agy_bin(agy_bin, hint="Install the Antigravity CLI (`agy`) to run audit-export.")

    before_plan = EditPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
    sheets = sorted(exports_dir.glob("export_contact_sheet*.jpg"))
    if not sheets:
        clips = [exports_dir / f"{i:02d}_{safe_slug(sc.id)}.mp4" for i, sc in enumerate(before_plan.scenes, start=1)]
        sheets = render_export_contact_sheets(before_plan, clips, output_dir=exports_dir)
    if not sheets:
        raise FileNotFoundError(
            f"No exported clips or export_contact_sheet*.jpg found in {exports_dir}. Run `export-clips` first."
        )

    sheet_paths = ", ".join(str(p) for p in sheets)
    source_dir = Path(before_plan.source_dir).resolve()
    add_dirs = [source_dir] if source_dir.exists() else []

    audit_prompt = (
        f"Audit the actual horizon-leveled (`flow-state`) post-export contact sheet(s): {sheet_paths}.\n\n"
        f"Every tile shows Start (left) -> End (right) of the real exported MP4 clip. "
        f"Because `flow-state` levels pitch to true gravity, check EVERY tile for:\n"
        f"1. **Chest-level or cropped faces** on handheld/selfie-stick human shots -> lift `pitch` (often to `+8°`..`+24°`) and widen `fov` up to `98°-100°` so full faces and headroom are comfortably in frame.\n"
        f'2. **Underwater / overlook pitch inversion** (e.g. aimed up at water surface or sky instead of reef/fish below) -> lower `pitch` to `-15°`..`-35°` and set `"color_grade": "underwater"` on cyan/blue underwater shots.\n'
        f"3. **Foreground obstructions or off-subject drift** -> adjust `yaw`/`pitch` keyframes.\n\n"
        f"IMPORTANT: Keep `start` and `end` unchanged on flagged scenes whenever possible so `.stitch_cache` is reused "
        f"(making re-export take ~5s/clip instead of re-stitching). Leave well-framed scenes completely untouched. "
        f"Update `{plan_path}` directly with your fixes, or confirm all scenes look good."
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
