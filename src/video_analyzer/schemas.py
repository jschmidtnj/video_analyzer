"""Simplified Pydantic data models for per-clip objective media analysis JSON."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


MediaType = Literal["video_360", "video_flat", "photo_360", "photo_flat"]


class DetectedObject(BaseModel):
    """An observed person, object, or notable landmark in a shot.

    360-degree media populates (yaw, pitch, w, h) in degrees:
      yaw: [-180, 180] (0=front, +90=right, -90=left, +-180=back)
      pitch: [-90, 90] (0=horizon, +90=up, -90=down)
      w, h: angular width and height in degrees
    Flat 2D media populates bbox: [x_min, y_min, x_max, y_max] normalized to [0, 1].
    """

    label: str
    description: Optional[str] = None
    # 360-degree spherical coordinates (degrees)
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    w: Optional[float] = None
    h: Optional[float] = None
    # Flat 2D normalized bounding box [x_min, y_min, x_max, y_max]
    bbox: Optional[list[float]] = None
    # Timestamps (sec) when observed within a video segment
    times: Optional[list[float]] = None
    # Internal confidence used during YOLO dedup/merging (excluded from final JSON)
    confidence: Optional[float] = Field(default=None, exclude=True)


class AudioInfo(BaseModel):
    """Objective audio properties for a video segment."""

    energy: float = Field(..., ge=0.0, le=1.0)
    transcript: Optional[str] = None
    sounds: Optional[list[str]] = None


class VideoSegment(BaseModel):
    """Objective description of a time segment within a video."""

    start: float
    end: float
    description: str
    environment: Optional[str] = None
    lighting: Optional[str] = None
    motion: float = Field(..., ge=0.0, le=1.0)
    sharpness: float = Field(..., ge=0.0, le=1.0)
    audio: Optional[AudioInfo] = None
    objects: list[DetectedObject] = Field(default_factory=list)


class MediaAnalysis(BaseModel):
    """Compact per-clip JSON output for a Director Agent."""

    file: str
    proxy_file: Optional[str] = None
    type: MediaType
    resolution: list[int]
    duration: Optional[float] = None
    fps: Optional[float] = None
    summary: str
    environment: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    sharpness: Optional[float] = None
    objects: Optional[list[DetectedObject]] = None
    segments: Optional[list[VideoSegment]] = None
