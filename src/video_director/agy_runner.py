"""Headless Antigravity CLI (`agy`) command builder, binary resolver, and NDJSON stream formatter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from video_director.stitcher import resolve_binary

__all__ = [
    "build_agy_cli_command",
    "resolve_agy_bin",
    "run_agy_subprocess",
    "_format_agy_stream_event",
    "_parse_agy_stream_event",
]


def resolve_agy_bin(
    agy_bin: str = "agy", hint: str = "Install the Antigravity CLI (`agy`) or use `--runner sdk`."
) -> str:
    """Resolve the `agy` CLI binary on PATH or standard Homebrew/local directories."""
    resolved = resolve_binary(agy_bin, fallback_dirs=(Path("/opt/homebrew/bin"), Path("/usr/local/bin")))
    if resolved is None:
        raise RuntimeError(f"`{agy_bin}` not found on PATH. {hint}")
    return resolved


def build_agy_cli_command(
    prompt: str,
    model: str = "gemini-4-neon",
    thinking_level: str = "medium",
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


def run_agy_subprocess(cmd: list[str], stream_output: bool = True) -> None:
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
