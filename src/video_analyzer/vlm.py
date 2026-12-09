"""Gemini 4 Hydrogen VLM client for objective 360-degree and flat scene descriptions."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import os
import time
from typing import Optional

import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from video_analyzer.schemas import DetectedObject, ObjectPosition


# --- Internal Pydantic schemas for Gemini structured JSON output ---


class VlmObject360(BaseModel):
    label: str = Field(..., description="Short object/subject label, e.g. 'person', 'waterfall', 'surfboard'.")
    description: str = Field(..., description="Objective visual description of appearance and action/state.")
    yaw_deg: float = Field(..., description="Horizontal angle [-180, 180]: 0=FRONT, +90=RIGHT, 180=BACK, -90=LEFT.")
    pitch_deg: float = Field(..., description="Vertical angle [-90, 90]: 0=horizon, +90=up, -90=down.")
    angular_width_deg: float = Field(..., description="Estimated horizontal angular width in degrees.")
    angular_height_deg: float = Field(..., description="Estimated vertical angular height in degrees.")


class VlmObjectFlat(BaseModel):
    label: str = Field(..., description="Short object/subject label.")
    description: str = Field(..., description="Objective visual description of appearance and action/state.")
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
    environment: str
    tags: list[str] = Field(default_factory=list)
    segments: list[VlmSegment360]


class VlmVideoBatchFlat(BaseModel):
    overall_description: str
    environment: str
    tags: list[str] = Field(default_factory=list)
    segments: list[VlmSegmentFlat]


class VlmPhoto360(BaseModel):
    overall_description: str
    environment: str
    lighting: str
    tags: list[str] = Field(default_factory=list)
    objects: list[VlmObject360] = Field(default_factory=list)


class VlmPhotoFlat(BaseModel):
    overall_description: str
    environment: str
    lighting: str
    tags: list[str] = Field(default_factory=list)
    objects: list[VlmObjectFlat] = Field(default_factory=list)


def _rgb_to_jpeg_bytes(rgb: np.ndarray, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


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

    def estimate_cost_usd(self, model: str) -> Optional[float]:
        pricing = MODEL_PRICING_PER_M.get(model)
        if pricing is None:
            return None
        in_rate, out_rate = pricing
        billed_out = self.output_tokens + self.thought_tokens
        return (self.input_tokens / 1_000_000.0) * in_rate + (billed_out / 1_000_000.0) * out_rate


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
                # Do not retry non-transient 4xx client errors (except 429 rate limit)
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

    def describe_video_360(
        self,
        segment_payloads: list[dict],
        contact_sheets: list[np.ndarray],
    ) -> VlmVideoBatch360:
        """Analyze a batch of 360-degree video segments using labeled 2x2 contact sheets."""
        contents: list = [
            (
                "Below are sequential time segments from a 360-degree video. "
                "Each image is a labeled 2x2 contact sheet showing 4 flat 100-degree FOV views: "
                "FRONT (yaw=0), RIGHT (yaw=+90), BACK (yaw=180), LEFT (yaw=-90). "
                "For each segment, provide an objective factual description of the scene, environment, lighting, "
                "and list the visible people, objects, and notable landmarks with their spherical coordinates "
                "(yaw_deg in [-180, 180], pitch_deg in [-90, 90], angular_width_deg, angular_height_deg). "
                "Use the provided YOLO detections as accurate spatial anchors and enrich them with appearance/action descriptions, "
                "and include important non-YOLO visual elements (e.g. ocean, waterfall, road, signs, buildings). "
                "Never suggest camera angles, edits, or framing."
            )
        ]

        for payload, sheet in zip(segment_payloads, contact_sheets):
            contents.append(f"Segment metadata:\n{json.dumps(payload, indent=None)}")
            contents.append(
                types.Part.from_bytes(
                    data=_rgb_to_jpeg_bytes(sheet),
                    mime_type="image/jpeg",
                )
            )

        resp = self._call_with_retry(contents, VlmVideoBatch360)
        return VlmVideoBatch360.model_validate_json(resp.text)

    def describe_video_flat(
        self,
        segment_payloads: list[dict],
        keyframes: list[np.ndarray],
    ) -> VlmVideoBatchFlat:
        """Analyze a batch of flat 2D video segments."""
        contents: list = [
            (
                "Below are sequential time segments from a standard flat 2D video. "
                "For each segment, provide an objective factual description of the scene, environment, lighting, "
                "and list visible people, objects, and notable landmarks with normalized 2D bounding boxes "
                "(x_min, y_min, x_max, y_max in [0.0, 1.0]). "
                "Use the provided YOLO detections as accurate spatial anchors and enrich them with appearance/action descriptions, "
                "and include important non-YOLO visual elements. "
                "Never suggest camera angles, edits, or framing."
            )
        ]

        for payload, frame in zip(segment_payloads, keyframes):
            contents.append(f"Segment metadata:\n{json.dumps(payload, indent=None)}")
            contents.append(
                types.Part.from_bytes(
                    data=_rgb_to_jpeg_bytes(frame),
                    mime_type="image/jpeg",
                )
            )

        resp = self._call_with_retry(contents, VlmVideoBatchFlat)
        return VlmVideoBatchFlat.model_validate_json(resp.text)

    def describe_photo_360(
        self,
        contact_sheet: np.ndarray,
        yolo_objects: list[DetectedObject],
    ) -> VlmPhoto360:
        """Analyze a 360-degree still photo (.insp) using its labeled 2x2 contact sheet."""
        yolo_summary = [o.model_dump(exclude_none=True) for o in yolo_objects]
        contents = [
            (
                "This is a labeled 2x2 contact sheet from a 360-degree photo showing 4 flat 100-degree FOV views: "
                "FRONT (yaw=0), RIGHT (yaw=+90), BACK (yaw=180), LEFT (yaw=-90). "
                "Provide an objective factual description of the scene, environment, lighting, tags, "
                "and list visible people, objects, and notable landmarks with spherical coordinates "
                "(yaw_deg, pitch_deg, angular_width_deg, angular_height_deg). "
                "Use the provided YOLO detections as spatial anchors and enrich them with descriptions. "
                "Never suggest framing or edits.\n"
                f"YOLO detections: {json.dumps(yolo_summary)}"
            ),
            types.Part.from_bytes(
                data=_rgb_to_jpeg_bytes(contact_sheet),
                mime_type="image/jpeg",
            ),
        ]
        resp = self._call_with_retry(contents, VlmPhoto360)
        return VlmPhoto360.model_validate_json(resp.text)

    def describe_photo_flat(
        self,
        rgb_image: np.ndarray,
        yolo_objects: list[DetectedObject],
    ) -> VlmPhotoFlat:
        """Analyze a flat 2D still photo."""
        yolo_summary = [o.model_dump(exclude_none=True) for o in yolo_objects]
        contents = [
            (
                "Provide an objective factual description of this photo, including environment, lighting, tags, "
                "and visible people, objects, and notable landmarks with normalized 2D bounding boxes "
                "(x_min, y_min, x_max, y_max in [0.0, 1.0]). "
                "Use the provided YOLO detections as spatial anchors and enrich them with descriptions. "
                "Never suggest framing or edits.\n"
                f"YOLO detections: {json.dumps(yolo_summary)}"
            ),
            types.Part.from_bytes(
                data=_rgb_to_jpeg_bytes(rgb_image),
                mime_type="image/jpeg",
            ),
        ]
        resp = self._call_with_retry(contents, VlmPhotoFlat)
        return VlmPhotoFlat.model_validate_json(resp.text)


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
    """Combine YOLO spherical detections with VLM-enriched/additional 360-degree objects.

    When `seg_window=(start, end)` is provided (video segments), outputs time-grouped
    `positions` on each object. When `seg_window is None` (photos), outputs direct
    `yaw/pitch/w/h` fields.
    """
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
                        positions=positions,
                    )
                )
            else:
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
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
                        positions=positions,
                    )
                )
            else:
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
                        bbox=y.bbox,
                    )
                )
        else:
            if seg_window is not None:
                merged.append(
                    DetectedObject(
                        label=v.label,
                        description=v.description,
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
                        bbox=v_box,
                    )
                )

    for i, y in enumerate(yolo_objs):
        if i not in used_yolo:
            merged.append(y)

    return merged
