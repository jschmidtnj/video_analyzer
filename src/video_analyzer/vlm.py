"""Gemini 4 Hydrogen VLM client (interactive & Batch API) for objective media descriptions."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import time
from typing import Callable, Optional

import numpy as np
from google import genai
from google.genai import _transformers as genai_transformers
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from video_analyzer.schemas import DetectedObject, ObjectPosition


# --- Internal Pydantic schemas for Gemini structured JSON output ---


class VlmObject360(BaseModel):
    label: str = Field(..., description="Short object/subject label, e.g. 'person', 'waterfall', 'surfboard'.")
    description: str = Field(..., description="Objective visual description of appearance and action/state.")
    facing_camera: Optional[bool] = Field(
        default=None, description="For people only: true if facing/looking toward the camera, false if looking away. Omit for non-people."
    )
    yaw_deg: float = Field(..., description="Horizontal angle [-180, 180]: 0=FRONT, +90=RIGHT, 180=BACK, -90=LEFT.")
    pitch_deg: float = Field(..., description="Vertical angle [-90, 90]: 0=horizon, +90=up, -90=down.")
    angular_width_deg: float = Field(..., description="Estimated horizontal angular width in degrees.")
    angular_height_deg: float = Field(..., description="Estimated vertical angular height in degrees.")


class VlmObjectFlat(BaseModel):
    label: str = Field(..., description="Short object/subject label.")
    description: str = Field(..., description="Objective visual description of appearance and action/state.")
    facing_camera: Optional[bool] = Field(
        default=None, description="For people only: true if facing/looking toward the camera, false if looking away. Omit for non-people."
    )
    x_min: float = Field(..., description="Normalized left edge [0.0, 1.0].")
    y_min: float = Field(..., description="Normalized top edge [0.0, 1.0].")
    x_max: float = Field(..., description="Normalized right edge [0.0, 1.0].")
    y_max: float = Field(..., description="Normalized bottom edge [0.0, 1.0].")


class VlmSegment360(BaseModel):
    segment_index: int
    scene_description: str = Field(..., description="Objective description of what is happening in this segment.")
    environment: str = Field(..., description="Setting/location details visible across the 360-degree scene.")
    lighting: str = Field(..., description="Objective lighting conditions, e.g. 'bright sunlight', 'overcast', 'sunset'.")
    sound_events: list[str] = Field(
        default_factory=list,
        description="Inferred ambient/contextual sound cues consistent with transcript and scene (empty if none).",
    )
    objects: list[VlmObject360] = Field(
        default_factory=list,
        description="Enriched descriptions for YOLO detections plus any notable landmarks/objects YOLO missed.",
    )


class VlmSegmentFlat(BaseModel):
    segment_index: int
    scene_description: str = Field(..., description="Objective description of what is happening in this segment.")
    environment: str = Field(..., description="Setting/location details visible in the frame.")
    lighting: str = Field(..., description="Objective lighting conditions.")
    sound_events: list[str] = Field(default_factory=list)
    objects: list[VlmObjectFlat] = Field(
        default_factory=list,
        description="Enriched descriptions for YOLO detections plus any notable landmarks/objects YOLO missed.",
    )


class VlmVideoBatch360(BaseModel):
    overall_description: str
    activity: str = Field(..., description="Short objective primary activity, e.g. 'riding bus', 'hiking', 'driving', 'coastal walk'.")
    camera_mount: str = Field(
        ..., description="Observed camera setup, e.g. 'handheld', 'selfie_stick', 'vehicle', 'static', 'underwater'."
    )
    environment: str
    tags: list[str] = Field(default_factory=list)
    segments: list[VlmSegment360]


class VlmVideoBatchFlat(BaseModel):
    overall_description: str
    activity: str = Field(..., description="Short objective primary activity.")
    camera_mount: str = Field(
        ..., description="Observed camera setup, e.g. 'handheld', 'selfie_stick', 'vehicle', 'static', 'underwater'."
    )
    environment: str
    tags: list[str] = Field(default_factory=list)
    segments: list[VlmSegmentFlat]


class VlmPhoto360(BaseModel):
    overall_description: str
    activity: str = Field(..., description="Short objective primary activity.")
    camera_mount: str = Field(..., description="Observed camera setup, e.g. 'handheld', 'selfie_stick', 'static'.")
    environment: str
    lighting: str
    tags: list[str] = Field(default_factory=list)
    objects: list[VlmObject360] = Field(default_factory=list)


class VlmPhotoFlat(BaseModel):
    overall_description: str
    activity: str = Field(..., description="Short objective primary activity.")
    camera_mount: str = Field(..., description="Observed camera setup, e.g. 'handheld', 'static'.")
    environment: str
    lighting: str
    tags: list[str] = Field(default_factory=list)
    objects: list[VlmObjectFlat] = Field(default_factory=list)


def _rgb_to_jpeg_bytes(rgb: np.ndarray, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def format_yolo_anchors(objs: list[DetectedObject], is_360: bool) -> str:
    """Format YOLO detections into a concise, readable anchor string with zero coordinate loss."""
    if not objs:
        return "none"
    parts: list[str] = []
    for o in objs:
        if is_360:
            if o.positions:
                pos_strs = [
                    f"({p.yaw},{p.pitch} {p.w}x{p.h} [{p.start}-{p.end}s])"
                    for p in o.positions
                ]
                parts.append(f"{o.label}@{'->'.join(pos_strs)}")
            elif o.yaw is not None and o.pitch is not None:
                parts.append(f"{o.label}@({o.yaw},{o.pitch} {o.w}x{o.h})")
        else:
            if o.positions:
                pos_strs = [
                    f"({p.bbox} [{p.start}-{p.end}s])"
                    for p in o.positions
                    if p.bbox is not None
                ]
                if pos_strs:
                    parts.append(f"{o.label}@{'->'.join(pos_strs)}")
            elif o.bbox is not None:
                parts.append(f"{o.label}@{o.bbox}")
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
    "You are an objective visual scene observer producing concise, structured factual metadata for a video library. "
    "Describe ONLY what is visibly present and happening in 1-2 short sentences per segment. "
    "Include at most the 6 most prominent people, objects, or landmarks per segment (omit minor background clutter). "
    "Do NOT recommend shots, camera angles, framing, zoom levels, cuts, or editing decisions."
)


# Standard per-1M token pricing (input_usd, output_usd)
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

    def add(self, other: "TokenUsage") -> None:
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

    def record_usage_dict(self, usage_meta: Optional[dict]) -> None:
        self.calls += 1
        if not usage_meta:
            return
        self.input_tokens += int(usage_meta.get("promptTokenCount", 0) or 0)
        self.output_tokens += int(usage_meta.get("candidatesTokenCount", 0) or 0)
        self.thought_tokens += int(usage_meta.get("thoughtsTokenCount", 0) or 0)

    def estimate_cost_usd(self, model: str, batch: bool = False) -> Optional[float]:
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
            "Below are sequential segments from a 360-degree video. "
            "Each image is a labeled 2x2 contact sheet of 4 flat 100-deg FOV views: "
            "FRONT (yaw=0), RIGHT (yaw=+90), BACK (yaw=180), LEFT (yaw=-90). "
            "YOLO anchors are given as label@(yaw,pitch wxh [start-ends]). "
            "For each segment, describe the scene, environment, lighting, and prominent people/objects/landmarks "
            "with spherical coordinates (yaw_deg [-180,180], pitch_deg [-90,90], angular_width_deg, angular_height_deg). "
            "Enrich YOLO anchors with appearance/action descriptions and add notable non-YOLO landmarks. "
            "Never suggest camera angles, edits, or framing.",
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
            "Below are sequential segments from a flat 2D video. "
            "YOLO anchors are given as label@([x_min,y_min,x_max,y_max] [start-ends]). "
            "For each segment, describe the scene, environment, lighting, and prominent people/objects/landmarks "
            "with normalized 2D bounding boxes (x_min, y_min, x_max, y_max in [0.0, 1.0]). "
            "Enrich YOLO anchors with appearance/action descriptions and add notable non-YOLO elements. "
            "Never suggest camera angles, edits, or framing.",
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
            "This is a labeled 2x2 contact sheet from a 360-degree photo: "
            "FRONT (yaw=0), RIGHT (yaw=+90), BACK (yaw=180), LEFT (yaw=-90). "
            "Describe the scene, environment, lighting, tags, and prominent people/objects/landmarks "
            "with spherical coordinates (yaw_deg, pitch_deg, angular_width_deg, angular_height_deg). "
            f"Enrich YOLO anchors and add notable landmarks. Never suggest framing or edits.\nYOLO: {anchors}",
        ),
        ("jpeg", _rgb_to_jpeg_bytes(contact_sheet)),
    ]


def _build_photo_flat_parts(rgb_image: np.ndarray, yolo_objects: list[DetectedObject]) -> list[tuple[str, object]]:
    anchors = format_yolo_anchors(yolo_objects, is_360=False)
    return [
        (
            "text",
            "Describe this photo objectively: environment, lighting, tags, and prominent people/objects/landmarks "
            "with normalized 2D bounding boxes (x_min, y_min, x_max, y_max in [0.0, 1.0]). "
            f"Enrich YOLO anchors and add notable elements. Never suggest framing or edits.\nYOLO: {anchors}",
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


def _parts_to_batch_request(
    key: str,
    parts: list[tuple[str, object]],
    schema: type[BaseModel],
    thinking_level: Optional[str],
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
        api_key: Optional[str] = None,
    ) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env or your environment.")
        self.client = genai.Client(api_key=key)
        self.model = model
        self.thinking_level = thinking_level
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
        last_err: Optional[Exception] = None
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
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=self.thinking_level
            )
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

    # --- Batch API helpers ---

    def build_batch_entry_video_360(
        self, key: str, segment_payloads: list[dict], contact_sheets: list[np.ndarray]
    ) -> dict:
        parts = _build_video_360_parts(segment_payloads, contact_sheets)
        return _parts_to_batch_request(key, parts, VlmVideoBatch360, self.thinking_level)

    def build_batch_entry_video_flat(
        self, key: str, segment_payloads: list[dict], keyframes: list[np.ndarray]
    ) -> dict:
        parts = _build_video_flat_parts(segment_payloads, keyframes)
        return _parts_to_batch_request(key, parts, VlmVideoBatchFlat, self.thinking_level)

    def build_batch_entry_photo_360(
        self, key: str, contact_sheet: np.ndarray, yolo_objects: list[DetectedObject]
    ) -> dict:
        parts = _build_photo_360_parts(contact_sheet, yolo_objects)
        return _parts_to_batch_request(key, parts, VlmPhoto360, self.thinking_level)

    def build_batch_entry_photo_flat(
        self, key: str, rgb_image: np.ndarray, yolo_objects: list[DetectedObject]
    ) -> dict:
        parts = _build_photo_flat_parts(rgb_image, yolo_objects)
        return _parts_to_batch_request(key, parts, VlmPhotoFlat, self.thinking_level)

    def submit_batch_jsonl(
        self,
        jsonl_path: Path,
        display_name: str = "video-analyzer-batch",
    ) -> str:
        """Upload a JSONL batch file, submit a Gemini Batch job, and return its job_name."""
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

    def poll_and_download_batch(
        self,
        job_name: str,
        poll_interval_sec: float = 15.0,
        on_poll: Optional[Callable[[str, str], None]] = None,
    ) -> tuple[dict[str, str], TokenUsage]:
        """Poll an existing Gemini Batch job until completion and download parsed JSONL results."""
        while True:
            job = self.client.batches.get(name=job_name)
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

    def run_batch_jsonl(
        self,
        jsonl_path: Path,
        display_name: str = "video-analyzer-batch",
        poll_interval_sec: float = 15.0,
        on_poll: Optional[Callable[[str, str], None]] = None,
    ) -> tuple[dict[str, str], TokenUsage]:
        """Upload a JSONL batch file, submit a Gemini Batch job, poll until done, and return results."""
        job_name = self.submit_batch_jsonl(jsonl_path, display_name=display_name)
        return self.poll_and_download_batch(
            job_name, poll_interval_sec=poll_interval_sec, on_poll=on_poll
        )


def _obj_ref_360(o: DetectedObject) -> Optional[tuple[float, float]]:
    if o.yaw is not None and o.pitch is not None:
        return (o.yaw, o.pitch)
    if o.positions:
        p = o.positions[0]
        if p.yaw is not None and p.pitch is not None:
            return (p.yaw, p.pitch)
    return None


def _obj_ref_flat(o: DetectedObject) -> Optional[list[float]]:
    if o.bbox is not None:
        return o.bbox
    if o.positions and o.positions[0].bbox is not None:
        return o.positions[0].bbox
    return None


def merge_360_objects(
    yolo_objs: list[DetectedObject],
    vlm_objs: list[VlmObject360],
    seg_window: Optional[tuple[float, float]] = None,
) -> list[DetectedObject]:
    """Combine YOLO spherical detections with VLM-enriched/additional 360-degree objects."""
    from video_analyzer.projection import angular_distance_deg

    merged: list[DetectedObject] = []
    used_yolo: set[int] = set()

    for v in vlm_objs:
        v_yaw = round(max(-180.0, min(180.0, v.yaw_deg)), 1)
        v_pitch = round(max(-90.0, min(90.0, v.pitch_deg)), 1)
        v_w = round(max(1.0, min(360.0, v.angular_width_deg)), 1)
        v_h = round(max(1.0, min(180.0, v.angular_height_deg)), 1)

        best_idx = None
        best_dist = 25.0
        for i, y in enumerate(yolo_objs):
            if i in used_yolo:
                continue
            ref = _obj_ref_360(y)
            if ref is None:
                continue
            d = angular_distance_deg(ref[0], ref[1], v_yaw, v_pitch)
            label_match = y.label.lower() in v.label.lower() or v.label.lower() in y.label.lower()
            if (d < best_dist and label_match) or d < 8.0:
                best_dist = d
                best_idx = i

        if best_idx is not None:
            used_yolo.add(best_idx)
            y = yolo_objs[best_idx]
            if seg_window is not None:
                positions = y.positions or [
                    ObjectPosition(
                        start=seg_window[0],
                        end=seg_window[1],
                        yaw=y.yaw,
                        pitch=y.pitch,
                        w=y.w,
                        h=y.h,
                    )
                ]
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
                        facing_camera=v.facing_camera,
                        positions=positions,
                    )
                )
            else:
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
                        facing_camera=v.facing_camera,
                        yaw=y.yaw,
                        pitch=y.pitch,
                        w=y.w,
                        h=y.h,
                    )
                )
        else:
            if seg_window is not None:
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
                        facing_camera=v.facing_camera,
                        positions=[
                            ObjectPosition(
                                start=seg_window[0],
                                end=seg_window[1],
                                yaw=v_yaw,
                                pitch=v_pitch,
                                w=v_w,
                                h=v_h,
                            )
                        ],
                    )
                )
            else:
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
                        facing_camera=v.facing_camera,
                        yaw=v_yaw,
                        pitch=v_pitch,
                        w=v_w,
                        h=v_h,
                    )
                )

    for i, y in enumerate(yolo_objs):
        if i not in used_yolo:
            merged.append(y)

    return merged


def merge_flat_objects(
    yolo_objs: list[DetectedObject],
    vlm_objs: list[VlmObjectFlat],
    seg_window: Optional[tuple[float, float]] = None,
) -> list[DetectedObject]:
    """Combine YOLO 2D boxes with VLM-enriched/additional flat objects."""
    merged: list[DetectedObject] = []
    used_yolo: set[int] = set()

    for v in vlm_objs:
        v_box = [
            round(max(0.0, min(1.0, v.x_min)), 4),
            round(max(0.0, min(1.0, v.y_min)), 4),
            round(max(0.0, min(1.0, v.x_max)), 4),
            round(max(0.0, min(1.0, v.y_max)), 4),
        ]
        best_idx = None
        best_dist = 0.2
        vcx = 0.5 * (v_box[0] + v_box[2])
        vcy = 0.5 * (v_box[1] + v_box[3])

        for i, y in enumerate(yolo_objs):
            if i in used_yolo:
                continue
            y_box = _obj_ref_flat(y)
            if y_box is None:
                continue
            ycx = 0.5 * (y_box[0] + y_box[2])
            ycy = 0.5 * (y_box[1] + y_box[3])
            dist = float(np.hypot(vcx - ycx, vcy - ycy))
            label_match = y.label.lower() in v.label.lower() or v.label.lower() in y.label.lower()
            if (dist < best_dist and label_match) or dist < 0.06:
                best_dist = dist
                best_idx = i

        if best_idx is not None:
            used_yolo.add(best_idx)
            y = yolo_objs[best_idx]
            if seg_window is not None:
                positions = y.positions or [
                    ObjectPosition(start=seg_window[0], end=seg_window[1], bbox=y.bbox)
                ]
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
                        facing_camera=v.facing_camera,
                        positions=positions,
                    )
                )
            else:
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
                        facing_camera=v.facing_camera,
                        bbox=y.bbox,
                    )
                )
        else:
            if seg_window is not None:
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
                        facing_camera=v.facing_camera,
                        positions=[
                            ObjectPosition(start=seg_window[0], end=seg_window[1], bbox=v_box)
                        ],
                    )
                )
            else:
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
                        facing_camera=v.facing_camera,
                        bbox=v_box,
                    )
                )

    for i, y in enumerate(yolo_objs):
        if i not in used_yolo:
            merged.append(y)

    return merged
