"""Gemini 4 Hydrogen VLM client (interactive & Batch API) for objective media descriptions."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from google import genai
from google.genai import _transformers as genai_transformers
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from video_analyzer.projection import angular_distance_deg
from video_analyzer.schemas import DetectedObject, ObjectPosition

# --- Compact internal Pydantic schemas to minimize Gemini output tokens ---


class VlmObject360(BaseModel):
    yid: int | None = Field(
        default=None,
        description="0-based YOLO anchor index (#0, #1...) if matching a YOLO detection; omit yaw/pitch/w/h when set.",
    )
    lbl: str = Field(..., description="Short object/subject label, e.g. 'person', 'waterfall'.")
    desc: str = Field(..., description="Telegraphic visual phrase of appearance/action (5-12 words).")
    prom: Literal["primary", "secondary", "background"] | None = Field(
        default=None,
        description="Objective subject role in the scene: 'primary' (main subject/landmark), 'secondary' (supporting), or 'background'.",
    )
    face: bool | None = Field(
        default=None, description="People only: true if facing camera, false if looking away. Omit for non-people."
    )
    yaw: float | None = Field(default=None, description="Only for non-YOLO items: horizontal angle [-180, 180].")
    pitch: float | None = Field(default=None, description="Only for non-YOLO items: vertical angle [-90, 90].")
    w: float | None = Field(default=None, description="Only for non-YOLO items: angular width in degrees.")
    h: float | None = Field(default=None, description="Only for non-YOLO items: angular height in degrees.")


class VlmObjectFlat(BaseModel):
    yid: int | None = Field(
        default=None,
        description="0-based YOLO anchor index (#0, #1...) if matching a YOLO detection; omit box when set.",
    )
    lbl: str = Field(..., description="Short object/subject label.")
    desc: str = Field(..., description="Telegraphic visual phrase of appearance/action (5-12 words).")
    prom: Literal["primary", "secondary", "background"] | None = Field(
        default=None,
        description="Objective subject role in the scene: 'primary' (main subject/landmark), 'secondary' (supporting), or 'background'.",
    )
    face: bool | None = Field(
        default=None, description="People only: true if facing camera, false if looking away. Omit for non-people."
    )
    box: list[float] | None = Field(
        default=None, description="Only for non-YOLO items: [x_min, y_min, x_max, y_max] normalized [0, 1]."
    )


class VlmSegment360(BaseModel):
    idx: int = Field(..., description="Segment index from metadata.")
    desc: str = Field(..., description="Telegraphic objective description of what happens (1 short sentence/phrase).")
    light: str = Field(..., description="1-3 words, e.g. 'daylight', 'dusk', 'overcast', 'indoor dim'.")
    sounds: list[str] = Field(default_factory=list, description="Short ambient sound cues (empty if none).")
    objs: list[VlmObject360] = Field(default_factory=list, description="Up to 6 prominent subjects/landmarks.")


class VlmSegmentFlat(BaseModel):
    idx: int = Field(..., description="Segment index from metadata.")
    desc: str = Field(..., description="Telegraphic objective description of what happens (1 short sentence/phrase).")
    light: str = Field(..., description="1-3 words lighting condition.")
    sounds: list[str] = Field(default_factory=list)
    objs: list[VlmObjectFlat] = Field(default_factory=list, description="Up to 6 prominent subjects/landmarks.")


class VlmVideoBatch360(BaseModel):
    summary: str = Field(..., description="Concise 1-sentence objective summary of the clip.")
    activity: str = Field(..., description="2-4 words primary activity, e.g. 'riding bus', 'coastal walk'.")
    mount: str = Field(..., description="Camera setup: 'handheld', 'selfie_stick', 'vehicle', 'static', 'underwater'.")
    env: str = Field(..., description="Concise setting/location phrase.")
    tags: list[str] = Field(default_factory=list, description="3-6 short lowercase tags.")
    segs: list[VlmSegment360]


class VlmVideoBatchFlat(BaseModel):
    summary: str = Field(..., description="Concise 1-sentence objective summary of the clip.")
    activity: str = Field(..., description="2-4 words primary activity.")
    mount: str = Field(..., description="Camera setup: 'handheld', 'selfie_stick', 'vehicle', 'static', 'underwater'.")
    env: str = Field(..., description="Concise setting/location phrase.")
    tags: list[str] = Field(default_factory=list, description="3-6 short lowercase tags.")
    segs: list[VlmSegmentFlat]


class VlmPhoto360(BaseModel):
    summary: str = Field(..., description="Concise 1-sentence objective summary.")
    activity: str = Field(..., description="2-4 words primary activity.")
    mount: str = Field(..., description="Camera setup: 'handheld', 'selfie_stick', 'static'.")
    env: str = Field(..., description="Concise setting/location phrase.")
    light: str = Field(..., description="1-3 words lighting.")
    tags: list[str] = Field(default_factory=list, description="3-6 short lowercase tags.")
    objs: list[VlmObject360] = Field(default_factory=list, description="Up to 6 prominent subjects/landmarks.")


class VlmPhotoFlat(BaseModel):
    summary: str = Field(..., description="Concise 1-sentence objective summary.")
    activity: str = Field(..., description="2-4 words primary activity.")
    mount: str = Field(..., description="Camera setup: 'handheld', 'static'.")
    env: str = Field(..., description="Concise setting/location phrase.")
    light: str = Field(..., description="1-3 words lighting.")
    tags: list[str] = Field(default_factory=list, description="3-6 short lowercase tags.")
    objs: list[VlmObjectFlat] = Field(default_factory=list, description="Up to 6 prominent subjects/landmarks.")


def _rgb_to_jpeg_bytes(rgb: np.ndarray, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def format_yolo_anchors(objs: list[DetectedObject], is_360: bool) -> str:
    """Format indexed YOLO detections (#0, #1...) concisely with zero coordinate loss."""
    if not objs:
        return "none"
    parts: list[str] = []
    for idx, o in enumerate(objs):
        if is_360:
            if o.positions:
                pos_strs = [f"({p.yaw},{p.pitch} {p.w}x{p.h} [{p.start}-{p.end}s])" for p in o.positions]
                parts.append(f"#{idx} {o.label}@{'->'.join(pos_strs)}")
            elif o.yaw is not None and o.pitch is not None:
                parts.append(f"#{idx} {o.label}@({o.yaw},{o.pitch} {o.w}x{o.h})")
        else:
            if o.positions:
                pos_strs = [f"({p.bbox} [{p.start}-{p.end}s])" for p in o.positions if p.bbox is not None]
                if pos_strs:
                    parts.append(f"#{idx} {o.label}@{'->'.join(pos_strs)}")
            elif o.bbox is not None:
                parts.append(f"#{idx} {o.label}@{o.bbox}")
    return "; ".join(parts) if parts else "none"


def format_segment_meta(payload: dict, is_360: bool) -> str:
    """Format per-segment local metadata concisely for the VLM prompt."""
    yolo_objs: list[DetectedObject] = payload.get("yolo_objects", [])
    anchors = format_yolo_anchors(yolo_objs, is_360=is_360)
    transcript = payload.get("transcript", "")
    speech_part = f' speech="{transcript}"' if transcript else ""
    return (
        f"seg={payload['segment_index']} t={payload['start_sec']}-{payload['end_sec']}s "
        f"motion={payload['motion_score']} sharp={payload['sharpness_score']} "
        f"audio={payload['audio_rms_energy']}{speech_part} | yolo: {anchors}"
    )


_SYSTEM_INSTRUCTION = (
    "You are an objective visual scene observer producing ultra-concise factual metadata for a video library. "
    "Use telegraphic factual phrases (no filler prose). "
    "Include at most 6 prominent subjects/landmarks per segment (omit minor clutter). "
    "When enriching a numbered YOLO anchor (#0, #1...), set yid to its index and OMIT coordinates. "
    "Only output coordinates for notable non-YOLO landmarks. "
    "Never recommend shots, camera angles, framing, zoom levels, or edits."
)

# Standard per-1M token pricing (input_usd, output_usd). Batch API is 50% off.
MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}

_BATCH_TERMINAL_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
}


@dataclass
class TokenUsage:
    """Tracks Gemini API token consumption and estimates cost."""

    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    calls: int = 0

    def add(self, other: TokenUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.thought_tokens += other.thought_tokens
        self.calls += other.calls

    def record_response(self, resp) -> None:
        meta = getattr(resp, "usage_metadata", None)
        self.calls += 1
        if meta is None:
            return
        self.input_tokens += int(getattr(meta, "prompt_token_count", 0) or 0)
        self.output_tokens += int(getattr(meta, "candidates_token_count", 0) or 0)
        self.thought_tokens += int(getattr(meta, "thoughts_token_count", 0) or 0)

    def record_usage_dict(self, usage_meta: dict | None) -> None:
        self.calls += 1
        if not usage_meta:
            return
        self.input_tokens += int(usage_meta.get("promptTokenCount", 0) or 0)
        self.output_tokens += int(usage_meta.get("candidatesTokenCount", 0) or 0)
        self.thought_tokens += int(usage_meta.get("thoughtsTokenCount", 0) or 0)

    def estimate_cost_usd(self, model: str, batch: bool = False) -> float | None:
        pricing = MODEL_PRICING_PER_M.get(model)
        if pricing is None:
            return None
        in_rate, out_rate = pricing
        if batch:
            in_rate *= 0.5
            out_rate *= 0.5
        billed_out = self.output_tokens + self.thought_tokens
        return (self.input_tokens / 1_000_000.0) * in_rate + (billed_out / 1_000_000.0) * out_rate


def _build_video_360_parts(segment_payloads: list[dict], contact_sheets: list[np.ndarray]) -> list[tuple[str, object]]:
    """Build ordered ('text'|'jpeg', value) parts for a 360-degree video batch."""
    parts: list[tuple[str, object]] = [
        (
            "text",
            "Sequential 360-deg video segments. Each image is a 2x2 contact sheet: "
            "FRONT (yaw=0), RIGHT (yaw=+90), BACK (yaw=180), LEFT (yaw=-90). "
            "YOLO anchors: #id label@(yaw,pitch wxh [start-ends]). "
            "For YOLO anchors, set yid and omit yaw/pitch/w/h. For new landmarks, set yaw/pitch/w/h.",
        )
    ]
    for payload, sheet in zip(segment_payloads, contact_sheets):
        parts.append(("text", format_segment_meta(payload, is_360=True)))
        parts.append(("jpeg", _rgb_to_jpeg_bytes(sheet)))
    return parts


def _build_video_flat_parts(segment_payloads: list[dict], keyframes: list[np.ndarray]) -> list[tuple[str, object]]:
    parts: list[tuple[str, object]] = [
        (
            "text",
            "Sequential flat 2D video segments. YOLO anchors: #id label@([x1,y1,x2,y2] [start-ends]). "
            "For YOLO anchors, set yid and omit box. For new landmarks, set box [x1,y1,x2,y2] in [0,1].",
        )
    ]
    for payload, frame in zip(segment_payloads, keyframes):
        parts.append(("text", format_segment_meta(payload, is_360=False)))
        parts.append(("jpeg", _rgb_to_jpeg_bytes(frame)))
    return parts


def _build_photo_360_parts(contact_sheet: np.ndarray, yolo_objects: list[DetectedObject]) -> list[tuple[str, object]]:
    anchors = format_yolo_anchors(yolo_objects, is_360=True)
    return [
        (
            "text",
            "360-deg photo 2x2 contact sheet: FRONT (0), RIGHT (+90), BACK (180), LEFT (-90). "
            "For YOLO anchors set yid and omit yaw/pitch/w/h; for new landmarks set yaw/pitch/w/h.\n"
            f"YOLO: {anchors}",
        ),
        ("jpeg", _rgb_to_jpeg_bytes(contact_sheet)),
    ]


def _build_photo_flat_parts(rgb_image: np.ndarray, yolo_objects: list[DetectedObject]) -> list[tuple[str, object]]:
    anchors = format_yolo_anchors(yolo_objects, is_360=False)
    return [
        (
            "text",
            "Flat 2D photo. For YOLO anchors set yid and omit box; for new landmarks set box [x1,y1,x2,y2] in [0,1].\n"
            f"YOLO: {anchors}",
        ),
        ("jpeg", _rgb_to_jpeg_bytes(rgb_image)),
    ]


def _parts_to_sdk_contents(parts: list[tuple[str, object]]) -> list:
    contents: list = []
    for kind, val in parts:
        if kind == "text":
            contents.append(val)
        else:
            contents.append(types.Part.from_bytes(data=val, mime_type="image/jpeg"))  # type: ignore[arg-type]
    return contents


def _normalize_media_resolution(val: str | None) -> str | None:
    if not val:
        return None
    v = val.strip().upper()
    if v in ("LOW", "MEDIUM", "HIGH"):
        return f"MEDIA_RESOLUTION_{v}"
    return v


def _parts_to_batch_request(
    key: str,
    parts: list[tuple[str, object]],
    schema: type[BaseModel],
    thinking_level: str | None,
    media_resolution: str | None = None,
) -> dict:
    """Serialize a request into a Gemini Batch API JSONL entry."""
    rest_parts: list[dict] = []
    for kind, val in parts:
        if kind == "text":
            rest_parts.append({"text": val})
        else:
            b64 = base64.b64encode(val).decode("ascii")  # type: ignore[arg-type]
            rest_parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})

    schema_dict = genai_transformers.t_schema(None, schema).model_dump(exclude_none=True, mode="json")
    gen_cfg: dict = {
        "temperature": 0.2,
        "response_mime_type": "application/json",
        "response_schema": schema_dict,
    }
    if thinking_level:
        gen_cfg["thinking_config"] = {"thinking_level": thinking_level}
    norm_res = _normalize_media_resolution(media_resolution)
    if norm_res:
        gen_cfg["media_resolution"] = norm_res

    return {
        "key": key,
        "request": {
            "system_instruction": {"parts": [{"text": _SYSTEM_INSTRUCTION}]},
            "contents": [{"role": "user", "parts": rest_parts}],
            "generation_config": gen_cfg,
        },
    }


def parse_batch_output_jsonl(raw_bytes: bytes) -> tuple[dict[str, str], TokenUsage]:
    """Parse Gemini Batch API output JSONL bytes into ({key: response_text}, TokenUsage)."""
    results: dict[str, str] = {}
    usage = TokenUsage()
    for line in raw_bytes.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entry = json.loads(line)
        key = entry.get("key")
        resp = entry.get("response")
        if not key or not resp:
            continue
        usage.record_usage_dict(resp.get("usageMetadata"))
        candidates = resp.get("candidates") or []
        if not candidates:
            continue
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if text:
            results[key] = text
    return results, usage


class GeminiAnalyzer:
    """Client wrapper for Gemini 4 Hydrogen structured multimodal analysis."""

    def __init__(
        self,
        model: str = "gemini-4-hydrogen",
        thinking_level: str = "LOW",
        media_resolution: str | None = "MEDIA_RESOLUTION_MEDIUM",
        api_key: str | None = None,
    ) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env or your environment.")
        self.client = genai.Client(api_key=key)
        self.model = model
        self.thinking_level = thinking_level
        self.media_resolution = _normalize_media_resolution(media_resolution)
        self.last_usage = TokenUsage()
        self.total_usage = TokenUsage()

    def reset_last_usage(self) -> None:
        self.last_usage = TokenUsage()

    def _track(self, resp) -> None:
        self.last_usage.record_response(resp)
        self.total_usage.record_response(resp)

    def _call_with_retry(
        self,
        contents: list,
        schema: type[BaseModel],
        max_retries: int = 3,
        base_delay_sec: float = 2.0,
    ):
        """Call Gemini generate_content with exponential backoff on transient API errors."""
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=self._config(schema),
                )
                self._track(resp)
                return resp
            except (genai_errors.APIError, ConnectionError, TimeoutError) as exc:
                last_err = exc
                status = getattr(exc, "code", None)
                if isinstance(status, int) and 400 <= status < 500 and status != 429:
                    raise
                if attempt >= max_retries:
                    raise
                time.sleep(base_delay_sec * (2**attempt))
        assert last_err is not None
        raise last_err

    def _config(self, schema: type[BaseModel]) -> types.GenerateContentConfig:
        cfg_kwargs: dict = {
            "system_instruction": _SYSTEM_INSTRUCTION,
            "response_mime_type": "application/json",
            "response_schema": schema,
            "temperature": 0.2,
        }
        if self.thinking_level:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
        if self.media_resolution:
            cfg_kwargs["media_resolution"] = self.media_resolution
        return types.GenerateContentConfig(**cfg_kwargs)

    # --- Interactive single-call helpers ---

    def describe_video_360(
        self,
        segment_payloads: list[dict],
        contact_sheets: list[np.ndarray],
    ) -> VlmVideoBatch360:
        parts = _build_video_360_parts(segment_payloads, contact_sheets)
        resp = self._call_with_retry(_parts_to_sdk_contents(parts), VlmVideoBatch360)
        return VlmVideoBatch360.model_validate_json(resp.text)

    def describe_video_flat(
        self,
        segment_payloads: list[dict],
        keyframes: list[np.ndarray],
    ) -> VlmVideoBatchFlat:
        parts = _build_video_flat_parts(segment_payloads, keyframes)
        resp = self._call_with_retry(_parts_to_sdk_contents(parts), VlmVideoBatchFlat)
        return VlmVideoBatchFlat.model_validate_json(resp.text)

    def describe_photo_360(
        self,
        contact_sheet: np.ndarray,
        yolo_objects: list[DetectedObject],
    ) -> VlmPhoto360:
        parts = _build_photo_360_parts(contact_sheet, yolo_objects)
        resp = self._call_with_retry(_parts_to_sdk_contents(parts), VlmPhoto360)
        return VlmPhoto360.model_validate_json(resp.text)

    def describe_photo_flat(
        self,
        rgb_image: np.ndarray,
        yolo_objects: list[DetectedObject],
    ) -> VlmPhotoFlat:
        parts = _build_photo_flat_parts(rgb_image, yolo_objects)
        resp = self._call_with_retry(_parts_to_sdk_contents(parts), VlmPhotoFlat)
        return VlmPhotoFlat.model_validate_json(resp.text)

    # --- Batch API helpers (50% cost discount) ---

    def build_batch_entry_video_360(
        self, key: str, segment_payloads: list[dict], contact_sheets: list[np.ndarray]
    ) -> dict:
        parts = _build_video_360_parts(segment_payloads, contact_sheets)
        return _parts_to_batch_request(key, parts, VlmVideoBatch360, self.thinking_level, self.media_resolution)

    def build_batch_entry_video_flat(self, key: str, segment_payloads: list[dict], keyframes: list[np.ndarray]) -> dict:
        parts = _build_video_flat_parts(segment_payloads, keyframes)
        return _parts_to_batch_request(key, parts, VlmVideoBatchFlat, self.thinking_level, self.media_resolution)

    def build_batch_entry_photo_360(
        self, key: str, contact_sheet: np.ndarray, yolo_objects: list[DetectedObject]
    ) -> dict:
        parts = _build_photo_360_parts(contact_sheet, yolo_objects)
        return _parts_to_batch_request(key, parts, VlmPhoto360, self.thinking_level, self.media_resolution)

    def build_batch_entry_photo_flat(self, key: str, rgb_image: np.ndarray, yolo_objects: list[DetectedObject]) -> dict:
        parts = _build_photo_flat_parts(rgb_image, yolo_objects)
        return _parts_to_batch_request(key, parts, VlmPhotoFlat, self.thinking_level, self.media_resolution)

    def submit_batch_jsonl(
        self,
        jsonl_path: Path,
        display_name: str = "video-analyzer-batch",
        max_retries: int = 4,
    ) -> str:
        """Upload a JSONL batch file, submit a Gemini Batch job, and return its job_name."""
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                uploaded = self.client.files.upload(
                    file=str(jsonl_path),
                    config=types.UploadFileConfig(display_name=display_name, mime_type="jsonl"),
                )
                job = self.client.batches.create(
                    model=self.model,
                    src=uploaded.name,
                    config=types.CreateBatchJobConfig(display_name=display_name),
                )
                if not job.name:
                    raise RuntimeError("Gemini batch job creation returned no job name.")
                return job.name
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= max_retries:
                    raise
                time.sleep(min(30.0, 3.0 * (2**attempt)))
        raise RuntimeError(f"Failed to submit batch job: {last_exc}")

    def poll_and_download_batch(
        self,
        job_name: str,
        poll_interval_sec: float = 15.0,
        on_poll: Callable[[str, str], None] | None = None,
    ) -> tuple[dict[str, str], TokenUsage]:
        """Poll an existing Gemini Batch job until completion and download parsed JSONL results."""
        consecutive_errors = 0
        while True:
            try:
                job = self.client.batches.get(name=job_name)
                consecutive_errors = 0
            except Exception:
                consecutive_errors += 1
                if consecutive_errors >= 5:
                    raise
                time.sleep(min(30.0, poll_interval_sec))
                continue
            state_str = str(getattr(job.state, "name", job.state))
            if on_poll is not None:
                on_poll(job_name, state_str)
            if state_str in _BATCH_TERMINAL_STATES:
                break
            time.sleep(poll_interval_sec)

        if state_str not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
            raise RuntimeError(f"Gemini batch job {job_name} ended with state {state_str}: {job.error}")

        dest = job.dest
        if dest is None or not dest.file_name:
            raise RuntimeError(f"Gemini batch job {job_name} succeeded but returned no output file.")

        raw = self.client.files.download(file=dest.file_name)
        results, usage = parse_batch_output_jsonl(raw)
        self.total_usage.add(usage)
        return results, usage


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
        self.last_usage = TokenUsage()

    def _record_stats(self, stats: dict | None) -> None:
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
        return self._call_with_retry(_build_video_360_parts(segment_payloads, contact_sheets), VlmVideoBatch360)

    def describe_video_flat(
        self,
        segment_payloads: list[dict],
        keyframes: list[np.ndarray],
    ) -> VlmVideoBatchFlat:
        return self._call_with_retry(_build_video_flat_parts(segment_payloads, keyframes), VlmVideoBatchFlat)

    def describe_photo_360(
        self,
        contact_sheet: np.ndarray,
        yolo_objects: list[DetectedObject],
    ) -> VlmPhoto360:
        return self._call_with_retry(_build_photo_360_parts(contact_sheet, yolo_objects), VlmPhoto360)

    def describe_photo_flat(
        self,
        rgb_image: np.ndarray,
        yolo_objects: list[DetectedObject],
    ) -> VlmPhotoFlat:
        return self._call_with_retry(_build_photo_flat_parts(rgb_image, yolo_objects), VlmPhotoFlat)


def _obj_ref_360(o: DetectedObject) -> tuple[float, float] | None:
    if o.yaw is not None and o.pitch is not None:
        return (o.yaw, o.pitch)
    if o.positions and o.positions[0].yaw is not None and o.positions[0].pitch is not None:
        return (o.positions[0].yaw, o.positions[0].pitch)
    return None


def _obj_ref_flat(o: DetectedObject) -> list[float] | None:
    if o.bbox is not None:
        return o.bbox
    if o.positions and o.positions[0].bbox is not None:
        return o.positions[0].bbox
    return None


def _match_yolo_360(v: VlmObject360, yolo_objs: list[DetectedObject], used: set[int]) -> int | None:
    if v.yid is not None and 0 <= v.yid < len(yolo_objs) and v.yid not in used:
        return v.yid
    if v.yaw is None or v.pitch is None:
        return None

    best_idx, best_dist = None, 25.0
    for i, y in enumerate(yolo_objs):
        if i in used:
            continue
        ref = _obj_ref_360(y)
        if ref is None:
            continue
        d = angular_distance_deg(ref[0], ref[1], v.yaw, v.pitch)
        label_match = y.label.lower() in v.lbl.lower() or v.lbl.lower() in y.label.lower()
        if (d < best_dist and label_match) or d < 8.0:
            best_dist, best_idx = d, i
    return best_idx


def _build_360_object(
    label: str,
    description: str,
    facing_camera: bool | None,
    seg_window: tuple[float, float] | None,
    *,
    prominence: Literal["primary", "secondary", "background"] | None = None,
    yolo_match: DetectedObject | None = None,
    yaw: float | None = None,
    pitch: float | None = None,
    w: float | None = None,
    h: float | None = None,
) -> DetectedObject:
    if yolo_match is not None:
        if seg_window is None:
            return DetectedObject(
                label=label,
                description=description,
                prominence=prominence,
                facing_camera=facing_camera,
                yaw=yolo_match.yaw,
                pitch=yolo_match.pitch,
                w=yolo_match.w,
                h=yolo_match.h,
            )
        positions = yolo_match.positions or [
            ObjectPosition(
                start=seg_window[0],
                end=seg_window[1],
                yaw=yolo_match.yaw,
                pitch=yolo_match.pitch,
                w=yolo_match.w,
                h=yolo_match.h,
            )
        ]
        return DetectedObject(
            label=label,
            description=description,
            prominence=prominence,
            facing_camera=facing_camera,
            positions=positions,
        )

    assert yaw is not None and pitch is not None
    c_yaw = round(max(-180.0, min(180.0, yaw)), 1)
    c_pitch = round(max(-90.0, min(90.0, pitch)), 1)
    c_w = round(max(1.0, min(360.0, w if w is not None else 30.0)), 1)
    c_h = round(max(1.0, min(180.0, h if h is not None else 20.0)), 1)
    if seg_window is None:
        return DetectedObject(
            label=label,
            description=description,
            prominence=prominence,
            facing_camera=facing_camera,
            yaw=c_yaw,
            pitch=c_pitch,
            w=c_w,
            h=c_h,
        )
    return DetectedObject(
        label=label,
        description=description,
        prominence=prominence,
        facing_camera=facing_camera,
        positions=[ObjectPosition(start=seg_window[0], end=seg_window[1], yaw=c_yaw, pitch=c_pitch, w=c_w, h=c_h)],
    )


def merge_360_objects(
    yolo_objs: list[DetectedObject],
    vlm_objs: list[VlmObject360],
    seg_window: tuple[float, float] | None = None,
) -> list[DetectedObject]:
    """Combine YOLO spherical detections with VLM-enriched/additional 360-degree objects."""
    merged: list[DetectedObject] = []
    used_yolo: set[int] = set()

    for v in vlm_objs:
        match_idx = _match_yolo_360(v, yolo_objs, used_yolo)
        if match_idx is not None:
            used_yolo.add(match_idx)
            merged.append(
                _build_360_object(v.lbl, v.desc, v.face, seg_window, prominence=v.prom, yolo_match=yolo_objs[match_idx])
            )
        elif v.yaw is not None and v.pitch is not None:
            merged.append(
                _build_360_object(
                    v.lbl, v.desc, v.face, seg_window, prominence=v.prom, yaw=v.yaw, pitch=v.pitch, w=v.w, h=v.h
                )
            )

    merged.extend(y for i, y in enumerate(yolo_objs) if i not in used_yolo)
    return merged


def _match_yolo_flat(v: VlmObjectFlat, yolo_objs: list[DetectedObject], used: set[int]) -> int | None:
    if v.yid is not None and 0 <= v.yid < len(yolo_objs) and v.yid not in used:
        return v.yid
    if v.box is None or len(v.box) != 4:
        return None

    best_idx, best_dist = None, 0.2
    vcx, vcy = 0.5 * (v.box[0] + v.box[2]), 0.5 * (v.box[1] + v.box[3])
    for i, y in enumerate(yolo_objs):
        if i in used:
            continue
        y_box = _obj_ref_flat(y)
        if y_box is None:
            continue
        ycx, ycy = 0.5 * (y_box[0] + y_box[2]), 0.5 * (y_box[1] + y_box[3])
        dist = float(np.hypot(vcx - ycx, vcy - ycy))
        label_match = y.label.lower() in v.lbl.lower() or v.lbl.lower() in y.label.lower()
        if (dist < best_dist and label_match) or dist < 0.06:
            best_dist, best_idx = dist, i
    return best_idx


def _build_flat_object(
    label: str,
    description: str,
    facing_camera: bool | None,
    seg_window: tuple[float, float] | None,
    *,
    prominence: Literal["primary", "secondary", "background"] | None = None,
    yolo_match: DetectedObject | None = None,
    box: list[float] | None = None,
) -> DetectedObject:
    if yolo_match is not None:
        if seg_window is None:
            return DetectedObject(
                label=label,
                description=description,
                prominence=prominence,
                facing_camera=facing_camera,
                bbox=yolo_match.bbox,
            )
        positions = yolo_match.positions or [
            ObjectPosition(start=seg_window[0], end=seg_window[1], bbox=yolo_match.bbox)
        ]
        return DetectedObject(
            label=label,
            description=description,
            prominence=prominence,
            facing_camera=facing_camera,
            positions=positions,
        )

    assert box is not None
    c_box = [round(max(0.0, min(1.0, float(c))), 4) for c in box]
    if seg_window is None:
        return DetectedObject(
            label=label, description=description, prominence=prominence, facing_camera=facing_camera, bbox=c_box
        )
    return DetectedObject(
        label=label,
        description=description,
        prominence=prominence,
        facing_camera=facing_camera,
        positions=[ObjectPosition(start=seg_window[0], end=seg_window[1], bbox=c_box)],
    )


def merge_flat_objects(
    yolo_objs: list[DetectedObject],
    vlm_objs: list[VlmObjectFlat],
    seg_window: tuple[float, float] | None = None,
) -> list[DetectedObject]:
    """Combine YOLO 2D boxes with VLM-enriched/additional flat objects."""
    merged: list[DetectedObject] = []
    used_yolo: set[int] = set()

    for v in vlm_objs:
        match_idx = _match_yolo_flat(v, yolo_objs, used_yolo)
        if match_idx is not None:
            used_yolo.add(match_idx)
            merged.append(
                _build_flat_object(
                    v.lbl, v.desc, v.face, seg_window, prominence=v.prom, yolo_match=yolo_objs[match_idx]
                )
            )
        elif v.box is not None and len(v.box) == 4:
            merged.append(_build_flat_object(v.lbl, v.desc, v.face, seg_window, prominence=v.prom, box=v.box))

    merged.extend(y for i, y in enumerate(yolo_objs) if i not in used_yolo)
    return merged
