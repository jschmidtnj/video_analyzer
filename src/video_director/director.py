"""Director Agent powered by the official Google Antigravity Python SDK."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Callable, Optional

from pydantic import ValidationError

from video_director.catalog import MediaCatalog, inspect_catalog_clips
from video_director.exporter import render_previews
from video_director.schemas import AspectRatio, EditPlan

DIRECTOR_SYSTEM_INSTRUCTIONS = """\
You are an expert Video Director and 360-degree Editor creating or refining an
edit plan for a travel/documentary video exported to Google Vids or stitched
with FFmpeg.

Workflow (use your fast native tools — do NOT read the full catalog.json file):
1. Read `catalog_index.json` (compact) or call `search_catalog(...)` to find
   high-sharpness, high-stability candidate clips across the trip.
2. Call `inspect_clips([...])` ONLY for your shortlisted clip filenames to get
   exact segment timestamps and spherical `yaw`/`pitch`/`w`/`h` coordinates.
3. For 360-degree clips (`video_360`, `photo_360`), set `keyframes` using the
   object `yaw` and `pitch` coordinates (`fov` around 80-100 degrees). For
   close-up people (`h >= 45°`), lift `pitch` by +6° to +10° and widen `fov` to
   105-115° so heads are not cropped — or set `track_object: "person"` to
   auto-generate smooth, headroom-biased tracking keyframes.
4. Call `save_edit_plan(plan_json)` to validate (Pydantic + on-disk file check)
   and write the plan. If it returns validation errors, fix them and call
   `save_edit_plan` again until it succeeds.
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
        terms = [t.lower() for t in query.split() if t.strip()]
        results: list[dict] = []
        for e in catalog.entries:
            if media_type and e.type != media_type:
                continue
            max_sharp = max((s.sharpness for s in e.segments if s.sharpness is not None), default=1.0)
            if min_sharpness > 0.0 and max_sharp < min_sharpness:
                continue
            if terms:
                haystack = " ".join(
                    [
                        e.file,
                        e.summary,
                        e.activity or "",
                        e.environment or "",
                        " ".join(e.tags),
                        " ".join(s.description for s in e.segments),
                    ]
                ).lower()
                if not all(t in haystack for t in terms):
                    continue
            results.append(
                {
                    "file": e.file,
                    "proxy_file": e.proxy_file,
                    "type": e.type,
                    "captured_at": e.captured_at,
                    "duration": e.duration,
                    "summary": e.summary,
                    "tags": e.tags,
                    "max_sharpness": round(max_sharp, 3) if e.segments else None,
                }
            )
            if len(results) >= max(1, limit):
                break
        return json.dumps(results, indent=2)

    def inspect_clips(filenames: list[str]) -> str:
        """Return full segment timestamps, quality metrics, and object yaw/pitch coordinates for shortlisted clips.

        Args:
            filenames: List of clip filenames (or stems) to inspect.
        """
        matched = inspect_catalog_clips(catalog, filenames)
        return json.dumps([m.model_dump(exclude_none=True) for m in matched], indent=2)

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
    catalog_index_path: Optional[Path] = None,
) -> str:
    """Build the task prompt passed to the Antigravity Director Agent."""
    schema_json = json.dumps(EditPlan.model_json_schema(), indent=2)
    index_line = (
        f"- **Compact catalog index:** `{catalog_index_path}`\n"
        if catalog_index_path is not None
        else ""
    )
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


def _validate_written_plan(output_plan_path: Path, check_files: bool = True) -> tuple[Optional[EditPlan], Optional[str]]:
    """Validate *output_plan_path* in Python and return (EditPlan, error_message)."""
    if not output_plan_path.exists():
        return None, f"File `{output_plan_path}` was not saved. Call `save_edit_plan(plan_json)` to write it."
    try:
        plan = EditPlan.model_validate_json(output_plan_path.read_text(encoding="utf-8"))
    except (ValidationError, ValueError) as exc:
        return None, f"EditPlan schema validation failed:\n{exc}\nPlease fix and call `save_edit_plan`."

    if check_files:
        missing = plan.validate_files_exist()
        if missing:
            return None, (
                "Some source_file paths do not exist on disk:\n"
                + "\n".join(f"- {m}" for m in missing)
                + "\nPlease fix and call `save_edit_plan`."
            )
    return plan, None


async def _run_agent_session(
    catalog_path: Path,
    output_plan_path: Path,
    initial_prompt: str,
    previews_dir: Optional[Path] = None,
    enable_preview_qa: bool = True,
    max_validation_retries: int = 2,
    check_files: bool = True,
    stream_output: bool = True,
) -> EditPlan:
    """Core Antigravity SDK session with native tools, validation retry, and visual preview QA."""
    try:
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig
        from google.antigravity.types import from_file
    except ImportError as exc:
        raise RuntimeError(
            "The official Antigravity Python SDK is not installed. "
            "Install it with: `poetry add google-antigravity`."
        ) from exc

    catalog = MediaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    tools = build_director_tools(catalog, output_plan_path, check_files=check_files)
    config = LocalAgentConfig(
        system_instructions=DIRECTOR_SYSTEM_INSTRUCTIONS,
        capabilities=CapabilitiesConfig(),
        tools=tools,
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
                    f"1. Cropped heads/faces or off-center subjects (lift `pitch`, widen `fov`, or set `track_object: \"person\"`).\n"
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
    catalog_index_path: Optional[Path] = None,
    previews_dir: Optional[Path] = None,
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
        previews_dir=previews_dir,
        enable_preview_qa=enable_preview_qa,
        max_validation_retries=max_validation_retries,
        check_files=check_files,
        stream_output=stream_output,
    )


def run_director_agent(
    catalog_path: Path,
    output_plan_path: Path,
    creative_prompt: str,
    target_duration_sec: int = 120,
    aspect_ratio: AspectRatio = "16:9",
    project_name: str = "video_recap",
    catalog_index_path: Optional[Path] = None,
    previews_dir: Optional[Path] = None,
    enable_preview_qa: bool = True,
    max_validation_retries: int = 2,
    check_files: bool = True,
    stream_output: bool = True,
) -> EditPlan:
    """Synchronous wrapper around `run_director_agent_async`."""
    return asyncio.run(
        run_director_agent_async(
            catalog_path=catalog_path,
            output_plan_path=output_plan_path,
            creative_prompt=creative_prompt,
            target_duration_sec=target_duration_sec,
            aspect_ratio=aspect_ratio,
            project_name=project_name,
            catalog_index_path=catalog_index_path,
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
    output_plan_path: Optional[Path] = None,
    previews_dir: Optional[Path] = None,
    enable_preview_qa: bool = True,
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
    return asyncio.run(
        _run_agent_session(
            catalog_path=catalog_path,
            output_plan_path=target_out,
            initial_prompt=refine_prompt,
            previews_dir=previews_dir,
            enable_preview_qa=enable_preview_qa,
            check_files=check_files,
            stream_output=stream_output,
        )
    )
