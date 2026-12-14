"""Antigravity CLI (`agy`) VLM runner for subscription-backed media analysis."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel

if TYPE_CHECKING:
    from video_analyzer.schemas import DetectedObject
    from video_analyzer.vlm import VlmPhoto360, VlmPhotoFlat, VlmVideoBatch360, VlmVideoBatchFlat

_AGY_EFFORT_MAP = {
    "NONE": "none",
    "MINIMAL": "none",
    "LOW": "low",
    "MEDIUM": "medium",
    "HIGH": "high",
    "XHIGH": "xhigh",
}
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _extract_agy_json_payload(stdout: str) -> tuple[str, dict | None]:
    """Extract the model's JSON text and optional token stats from `agy --output-format json` stdout."""
    raw = stdout.strip()
    if not raw:
        raise ValueError("Empty stdout from agy CLI.")

    # agy may emit non-JSON diagnostic lines before the final JSON object; try full parse first, then last JSON line.
    envelope: dict | None = None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            envelope = parsed
    except json.JSONDecodeError:
        for line in reversed(raw.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    if isinstance(parsed, dict):
                        envelope = parsed
                        break
                except json.JSONDecodeError:
                    continue

    stats: dict | None = None
    text = raw
    if envelope is not None:
        if isinstance(envelope.get("stats"), dict):
            stats = envelope["stats"]
        elif isinstance(envelope.get("usage"), dict):
            stats = envelope["usage"]

        if isinstance(envelope.get("structured_output"), (dict, list)):
            return json.dumps(envelope["structured_output"]), stats

        for key in ("response", "result", "text", "output"):
            val = envelope.get(key)
            if isinstance(val, str) and val.strip():
                text = val.strip()
                break
            if isinstance(val, (dict, list)):
                return json.dumps(val), stats

    fenced = _FENCED_JSON_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    return text, stats


class AgyCliAnalyzer:
    """Drop-in VLM analyzer backed by the Antigravity CLI (`agy`) on the user's subscription."""

    def __init__(
        self,
        model: str = "gemini-4-hydrogen",
        thinking_level: str = "LOW",
        agy_bin: str = "agy",
    ) -> None:
        from video_analyzer.vlm import TokenUsage

        resolved = shutil.which(agy_bin)
        if not resolved:
            raise RuntimeError(
                f"`{agy_bin}` CLI not found on PATH. Install/sign in to Antigravity CLI or run with `--runner api`."
            )
        self.agy_bin = resolved
        self.model = model
        self.thinking_level = thinking_level
        self.effort = _AGY_EFFORT_MAP.get((thinking_level or "LOW").strip().upper(), "low")
        self.last_usage = TokenUsage()
        self.total_usage = TokenUsage()

    def reset_last_usage(self) -> None:
        from video_analyzer.vlm import TokenUsage

        self.last_usage = TokenUsage()

    def _record_stats(self, stats: dict | None) -> None:
        from video_analyzer.vlm import TokenUsage

        usage = TokenUsage(calls=1)
        if isinstance(stats, dict):
            usage.input_tokens = int(stats.get("input_tokens") or stats.get("promptTokenCount") or 0)
            usage.output_tokens = int(stats.get("output_tokens") or stats.get("candidatesTokenCount") or 0)
            usage.thought_tokens = int(
                stats.get("thinking_tokens") or stats.get("thought_tokens") or stats.get("thoughtsTokenCount") or 0
            )
        self.last_usage.add(usage)
        self.total_usage.add(usage)

    def _call_with_retry[T: BaseModel](
        self,
        parts: list[tuple[str, object]],
        schema: type[T],
        max_retries: int = 2,
    ) -> T:
        from video_analyzer.vlm import _SYSTEM_INSTRUCTION

        with tempfile.TemporaryDirectory(prefix="agy_vlm_") as tmp:
            tmp_dir = Path(tmp)
            schema_path = tmp_dir / "schema.json"
            schema_path.write_text(json.dumps(schema.model_json_schema()), encoding="utf-8")

            prompt_lines = [
                _SYSTEM_INSTRUCTION,
                "",
                "Use `read_file` to inspect EVERY image file path listed below, then output ONLY valid JSON "
                "matching the required JSON schema. Do not include any commentary or markdown fences.",
                "",
            ]
            img_idx = 0
            for kind, val in parts:
                if kind == "text":
                    prompt_lines.append(str(val))
                else:
                    assert isinstance(val, bytes)
                    img_path = tmp_dir / f"sheet_{img_idx:02d}.jpg"
                    img_path.write_bytes(val)
                    prompt_lines.append(f"[Image {img_idx:02d} — inspect with read_file: {img_path}]")
                    img_idx += 1

            prompt = "\n".join(prompt_lines)
            cmd = [
                self.agy_bin,
                "--print",
                "--output-format",
                "json",
                "--json-schema",
                str(schema_path),
                "--model",
                self.model,
                "--effort",
                self.effort,
                "--disable-slash-commands",
                "--dangerously-skip-permissions",
                "--add-dir",
                str(tmp_dir),
                prompt,
            ]

            last_err: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                    if proc.returncode != 0:
                        err = (proc.stderr or proc.stdout).strip()
                        raise RuntimeError(f"agy CLI failed (exit {proc.returncode}): {err[:400]}")
                    json_text, stats = _extract_agy_json_payload(proc.stdout)
                    parsed = schema.model_validate_json(json_text)
                    self._record_stats(stats)
                    return parsed
                except Exception as exc:
                    last_err = exc
                    if attempt >= max_retries:
                        raise
                    time.sleep(2.0 * (2**attempt))

            assert last_err is not None
            raise last_err

    def describe_video_360(
        self,
        segment_payloads: list[dict],
        contact_sheets: list[np.ndarray],
    ) -> VlmVideoBatch360:
        from video_analyzer.vlm import VlmVideoBatch360, _build_video_360_parts

        return self._call_with_retry(_build_video_360_parts(segment_payloads, contact_sheets), VlmVideoBatch360)

    def describe_video_flat(
        self,
        segment_payloads: list[dict],
        keyframes: list[np.ndarray],
    ) -> VlmVideoBatchFlat:
        from video_analyzer.vlm import VlmVideoBatchFlat, _build_video_flat_parts

        return self._call_with_retry(_build_video_flat_parts(segment_payloads, keyframes), VlmVideoBatchFlat)

    def describe_photo_360(
        self,
        contact_sheet: np.ndarray,
        yolo_objects: list[DetectedObject],
    ) -> VlmPhoto360:
        from video_analyzer.vlm import VlmPhoto360, _build_photo_360_parts

        return self._call_with_retry(_build_photo_360_parts(contact_sheet, yolo_objects), VlmPhoto360)

    def describe_photo_flat(
        self,
        rgb_image: np.ndarray,
        yolo_objects: list[DetectedObject],
    ) -> VlmPhotoFlat:
        from video_analyzer.vlm import VlmPhotoFlat, _build_photo_flat_parts

        return self._call_with_retry(_build_photo_flat_parts(rgb_image, yolo_objects), VlmPhotoFlat)
