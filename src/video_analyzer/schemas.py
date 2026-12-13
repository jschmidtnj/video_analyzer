"""Simplified Pydantic data models for per-clip objective media analysis JSON."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MediaType = Literal["video_360", "video_flat", "photo_360", "photo_flat"]
Prominence = Literal["primary", "secondary", "background"]


class ObjectPosition(BaseModel):
    """An object's location over a time span within a video segment.

    360-degree media populates (yaw, pitch, w, h) in degrees.
    Flat 2D media populates bbox: [x_min, y_min, x_max, y_max] normalized to [0, 1].
    """

    start: float
    end: float
    yaw: float | None = None
    pitch: float | None = None
    w: float | None = None
    h: float | None = None
    bbox: list[float] | None = None


class DetectedObject(BaseModel):
    """An observed person, object, or notable landmark in a shot.

    Photos populate direct location fields (yaw/pitch/w/h or bbox).
    Video segments populate `positions` grouping each time span with its location.
    """

    label: str
    description: str | None = None
    prominence: Prominence | None = None
    facing_camera: bool | None = None
    # Direct location (used for still photos and intermediate per-frame YOLO detections)
    yaw: float | None = None
    pitch: float | None = None
    w: float | None = None
    h: float | None = None
    bbox: list[float] | None = None
    # Time-grouped locations (used for video segments)
    positions: list[ObjectPosition] | None = None
    # Internal confidence used during YOLO dedup/merging (excluded from final JSON)
    confidence: float | None = Field(default=None, exclude=True)


class AudioInfo(BaseModel):
    """Objective audio properties for a video segment."""

    energy: float = Field(..., ge=0.0, le=1.0)
    has_speech: bool = False
    transcript: str | None = None
    sounds: list[str] | None = None


class ExportHints(BaseModel):
    """Optional orientation/stabilization overrides stored in *_analysis.json for downstream renderers."""

    stabilization: Literal["flow-state", "direction-lock", "off"] | None = None
    roll_deg: float = Field(0.0, ge=-180.0, le=180.0)
    rotate_180: bool = False
    reason: str | None = None


class VideoSegment(BaseModel):
    """Objective description of a time segment within a video."""

    start: float
    end: float
    description: str
    lighting: str | None = None
    motion: float = Field(..., ge=0.0, le=1.0)
    stability: float = Field(..., ge=0.0, le=1.0)
    sharpness: float = Field(..., ge=0.0, le=1.0)
    brightness: float = Field(..., ge=0.0, le=1.0)
    clean_range: list[float] | None = None
    audio: AudioInfo | None = None
    objects: list[DetectedObject] = Field(default_factory=list)
    export_hints: ExportHints | None = None


class MediaAnalysis(BaseModel):
    """Compact per-clip JSON output for a Director Agent."""

    file: str
    proxy_file: str | None = None
    type: MediaType
    captured_at: str | None = None
    gps: list[float] | None = None
    resolution: list[int]
    duration: float | None = None
    fps: float | None = None
    summary: str
    activity: str | None = None
    camera_mount: str | None = None
    environment: str | None = None
    tags: list[str] = Field(default_factory=list)
    sharpness: float | None = None
    brightness: float | None = None
    objects: list[DetectedObject] | None = None
    segments: list[VideoSegment] | None = None
    export_hints: ExportHints | None = None
