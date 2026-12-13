"""Simplified Pydantic data models for per-clip objective media analysis JSON."""

from __future__ import annotations

from typing import Literal, Optional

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
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    w: Optional[float] = None
    h: Optional[float] = None
    bbox: Optional[list[float]] = None


class DetectedObject(BaseModel):
    """An observed person, object, or notable landmark in a shot.

    Photos populate direct location fields (yaw/pitch/w/h or bbox).
    Video segments populate `positions` grouping each time span with its location.
    """

    label: str
    description: Optional[str] = None
    prominence: Optional[Prominence] = None
    facing_camera: Optional[bool] = None
    # Direct location (used for still photos and intermediate per-frame YOLO detections)
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    w: Optional[float] = None
    h: Optional[float] = None
    bbox: Optional[list[float]] = None
    # Time-grouped locations (used for video segments)
    positions: Optional[list[ObjectPosition]] = None
    # Internal confidence used during YOLO dedup/merging (excluded from final JSON)
    confidence: Optional[float] = Field(default=None, exclude=True)


class AudioInfo(BaseModel):
    """Objective audio properties for a video segment."""

    energy: float = Field(..., ge=0.0, le=1.0)
    has_speech: bool = False
    transcript: Optional[str] = None
    sounds: Optional[list[str]] = None


class ExportHints(BaseModel):
    """Optional orientation/stabilization overrides stored in *_analysis.json for downstream renderers."""

    stabilization: Optional[Literal["flow-state", "direction-lock", "off"]] = None
    roll_deg: float = Field(0.0, ge=-180.0, le=180.0)
    rotate_180: bool = False
    reason: Optional[str] = None


class VideoSegment(BaseModel):
    """Objective description of a time segment within a video."""

    start: float
    end: float
    description: str
    lighting: Optional[str] = None
    motion: float = Field(..., ge=0.0, le=1.0)
    stability: float = Field(..., ge=0.0, le=1.0)
    sharpness: float = Field(..., ge=0.0, le=1.0)
    brightness: float = Field(..., ge=0.0, le=1.0)
    clean_range: Optional[list[float]] = None
    audio: Optional[AudioInfo] = None
    objects: list[DetectedObject] = Field(default_factory=list)
    export_hints: Optional[ExportHints] = None


class MediaAnalysis(BaseModel):
    """Compact per-clip JSON output for a Director Agent."""

    file: str
    proxy_file: Optional[str] = None
    type: MediaType
    captured_at: Optional[str] = None
    gps: Optional[list[float]] = None
    resolution: list[int]
    duration: Optional[float] = None
    fps: Optional[float] = None
    summary: str
    activity: Optional[str] = None
    camera_mount: Optional[str] = None
    environment: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    sharpness: Optional[float] = None
    brightness: Optional[float] = None
    objects: Optional[list[DetectedObject]] = None
    segments: Optional[list[VideoSegment]] = None
    export_hints: Optional[ExportHints] = None
