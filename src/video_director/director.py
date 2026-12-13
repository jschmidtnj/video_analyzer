"""Director Agent powered by the official Google Antigravity Python SDK."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from video_director.catalog import (
    MediaCatalog,
    format_inspected_clips,
    inspect_catalog_clips,
    search_catalog_entries,
)
from video_director.preview import render_previews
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


def _validate_written_plan(output_plan_path: Path, check_files: bool = True) -> tuple[EditPlan | None, str | None]:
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


def build_agy_cli_command(
    prompt: str,
    model: str = DEFAULT_DIRECTOR_MODEL,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    add_dirs: list[Path] | None = None,
    continue_session: bool = False,
    stream_json: bool = True,
    agy_bin: str = "agy",
) -> list[str]:
    """Build a headless `agy -p` command that uses the user's Antigravity/Google AI subscription."""
    cmd = [agy_bin]
    if continue_session:
        cmd.append("-c")
    cmd.extend(
        [
            "-p",
            prompt,
            "--model",
            model,
            "--effort",
            thinking_level.lower(),
            "--mode",
            "accept-edits",
            "--settings",
            json.dumps({"permissions": {"allow": ["command(poetry run video-director *)"]}}),
        ]
    )
    if stream_json:
        cmd.extend(["--output-format", "stream-json"])
    for d in add_dirs or []:
        cmd.extend(["--add-dir", str(d)])
    return cmd


def _short_log_path(raw_path: object) -> str:
    text = str(raw_path or "")
    try:
        cwd_prefix = str(Path.cwd()) + "/"
        if text.startswith(cwd_prefix):
            return text[len(cwd_prefix) :]
    except Exception:
        pass
    return text


def _format_agy_tool_detail(tool_name: str, tool_info: dict, state: str) -> str:
    params = tool_info.get("parameters")
    if not isinstance(params, dict):
        params = {}

    detail = tool_name
    path_val = params.get("Path") or params.get("TargetFile") or params.get("AbsolutePath") or params.get("path")
    cmd_val = params.get("CommandLine") or params.get("command")
    query_val = params.get("Query") or params.get("Pattern") or params.get("query")
    dir_val = params.get("SearchPath") or params.get("DirectoryPath") or params.get("SearchDirectory")

    if cmd_val:
        cmd_clean = " ".join(str(cmd_val).split())
        if len(cmd_clean) > 180:
            cmd_clean = cmd_clean[:177] + "..."
        detail = f"{tool_name}: {cmd_clean}"
    elif path_val:
        short_p = _short_log_path(path_val)
        start_l = params.get("StartLine")
        end_l = params.get("EndLine")
        if start_l is not None and end_l is not None:
            line_info = f" (L{start_l}-{end_l})"
        elif start_l is not None:
            line_info = f" (L{start_l}+)"
        else:
            line_info = ""
        detail = f"{tool_name} {short_p}{line_info}"
    elif query_val or dir_val:
        parts = []
        if query_val:
            parts.append(f'"{str(query_val)[:80]}"')
        if dir_val:
            parts.append(f"in {_short_log_path(dir_val)}")
        detail = f"{tool_name} {' '.join(parts)}"
    elif params:
        kv_parts = []
        for k, v in params.items():
            s = " ".join(str(v).split())
            if len(s) > 60:
                s = f"<{len(s)} chars>"
            kv_parts.append(f"{k}={s}")
        joined = ", ".join(kv_parts)
        if len(joined) > 160:
            joined = joined[:157] + "..."
        detail = f"{tool_name}({joined})"

    if state in ("DONE", "ERROR"):
        out = tool_info.get("error") or tool_info.get("output")
        if isinstance(out, str) and out.strip():
            out_clean = " ".join(out.split())
            if len(out_clean) > 140:
                out_clean = out_clean[:137] + "..."
            detail = f"{detail} -> {out_clean}"
    return detail


def _parse_agy_stream_event(line: str, include_result_body: bool = True) -> tuple[str | None, bool]:
    """Parse one `agy --output-format stream-json` NDJSON line into `(text, is_inline_delta)`."""
    stripped = line.strip()
    if not stripped:
        return None, False
    try:
        ev = json.loads(stripped)
    except json.JSONDecodeError:
        return stripped, False
    if not isinstance(ev, dict):
        return stripped, False

    ev_type = str(ev.get("event") or ev.get("type") or "")

    # agy 1.5+ native stream-json schema: init / step_update / result
    if ev_type == "init":
        cid = ev.get("conversation_id", "")
        init_info = ev.get("init") if isinstance(ev.get("init"), dict) else {}
        model_name = init_info.get("model", "")
        model_str = f" model={model_name}" if model_name else ""
        return f"[agy init] conversation={cid}{model_str}", False

    if ev_type == "step_update":
        su = ev.get("step_update")
        if isinstance(su, dict):
            delta = su.get("text_delta")
            if isinstance(delta, str) and delta:
                return delta, True
            step_type = str(su.get("step_type") or "")
            state = str(su.get("state") or "")
            idx = su.get("step_index", "?")
            dur = su.get("duration_seconds")
            dur_str = f" ({dur:.1f}s)" if isinstance(dur, (int, float)) else ""

            if step_type == "agent_response" and state == "DONE":
                usage = su.get("usage") if isinstance(su.get("usage"), dict) else {}
                think_tok = usage.get("thinking_tokens")
                out_tok = usage.get("output_tokens")
                if think_tok or out_tok:
                    tok_parts = []
                    if think_tok:
                        tok_parts.append(f"{think_tok} think")
                    if out_tok:
                        tok_parts.append(f"{out_tok} out")
                    return f"[agy #{idx}] model [DONE]{dur_str} — {', '.join(tok_parts)} tok", False
                return None, False

            if step_type and step_type not in ("user_input", "agent_response") and state in ("ACTIVE", "DONE", "ERROR"):
                tool_info = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                tool_name = str(su.get("tool_name") or tool_info.get("name") or "")
                if tool_name and tool_info:
                    extra_str = f" — {_format_agy_tool_detail(tool_name, tool_info, state)}"
                else:
                    extra = tool_name or su.get("summary") or su.get("command") or su.get("path") or ""
                    extra_str = f" — {str(extra)[:140]}" if extra else ""
                return f"[agy #{idx}] {step_type} [{state}]{dur_str}{extra_str}", False
        return None, False

    if ev_type == "result":
        res = ev.get("result")
        if isinstance(res, dict):
            status = res.get("status", "DONE")
            turns = res.get("num_turns", "?")
            dur = res.get("duration_seconds")
            dur_str = f"{dur:.1f}s" if isinstance(dur, (int, float)) else "?"
            usage = res.get("usage") if isinstance(res.get("usage"), dict) else {}
            tok_str = ""
            if usage.get("total_tokens"):
                tok_str = (
                    f" tokens(in={usage.get('input_tokens', 0)}, "
                    f"out={usage.get('output_tokens', 0)}, "
                    f"think={usage.get('thinking_tokens', 0)})"
                )
            header = f"[agy result] status={status} turns={turns} duration={dur_str}{tok_str}"
            resp = res.get("response")
            if include_result_body and isinstance(resp, str) and resp.strip():
                return f"{header}\n{resp.strip()}", False
            return header, False

    if ev_type in ("error",):
        return f"[agy error] {ev.get('message') or ev.get('error') or stripped}", False

    return None, False


def _format_agy_stream_event(line: str) -> str | None:
    """Format a single `agy --output-format stream-json` NDJSON line into concise live progress text."""
    text, _ = _parse_agy_stream_event(line)
    return text


def _run_agy_subprocess(cmd: list[str], stream_output: bool = True) -> None:
    """Run `agy` streaming formatted NDJSON progress lines live to stdout."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    in_text_stream = False
    saw_text_delta = False
    for line in proc.stdout:
        if stream_output:
            text, is_delta = _parse_agy_stream_event(line, include_result_body=not saw_text_delta)
            if text:
                if is_delta:
                    sys.stdout.write(text)
                    in_text_stream = not text.endswith("\n")
                    saw_text_delta = True
                else:
                    if in_text_stream:
                        sys.stdout.write("\n")
                        in_text_stream = False
                    sys.stdout.write(text + "\n")
                sys.stdout.flush()
    if stream_output and in_text_stream:
        sys.stdout.write("\n")
        sys.stdout.flush()
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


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
    resolved_agy = shutil.which(agy_bin)
    if resolved_agy is None:
        for d in (Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
            cand = d / agy_bin
            if cand.exists():
                resolved_agy = str(cand)
                break
    if resolved_agy is None:
        raise RuntimeError(f"`{agy_bin}` not found on PATH. Install the Antigravity CLI (`agy`) or use `--runner sdk`.")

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
            _run_agy_subprocess(cmd, stream_output=True)
            plan, err = _validate_written_plan(output_plan_path, check_files=check_files)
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
        p_dir = previews_dir or (output_plan_path.parent / "previews")
        preview_files = render_previews(plan, output_dir=p_dir)
        contact_sheets = sorted(p_dir.glob("contact_sheet*.jpg"))
        if contact_sheets:
            sheet_paths = ", ".join(str(p) for p in contact_sheets)
            qa_prompt = (
                f"I rendered `.lrv` proxy previews into `{p_dir}` ({len(preview_files)} files). "
                f"Please inspect the contact sheet image(s): {sheet_paths} "
                f"(animated `[PAN]` tiles show Start left -> End right).\n\n"
                f"Check every tile for off-subject angles, cropped faces, awkward horizons, or dark/obstructed shots. "
                f"If any 360° tile points off-subject or hits a shoulder/harness, run "
                f"`poetry run video-director peek-clip {source_dir}/<source_file> --t <sec> -o {p_dir}/peek_<scene_id>.jpg` "
                f"and read that 2x2 compass image (labeled 0°/+90°/180°/-90°) to pick the exact yaw instead of guessing. "
                f"If any scene needs fixing, update `{output_plan_path}` directly; otherwise confirm it looks good."
            )
            before_mtime = output_plan_path.stat().st_mtime_ns
            plan = _invoke_and_validate(qa_prompt, continue_session=True)
            if output_plan_path.stat().st_mtime_ns != before_mtime:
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
