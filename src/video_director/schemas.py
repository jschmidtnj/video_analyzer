"""Pydantic V2 data models for the Director Agent's edit plan and Google Vids export."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from video_analyzer.schemas import MediaType

AspectRatio = Literal["16:9", "9:16", "1:1"]

DEFAULT_RESOLUTIONS: dict[AspectRatio, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
}


class CameraKeyframe(BaseModel):
    """Virtual camera orientation at a timestamp (seconds relative to clip start)."""

    t: float = Field(..., ge=0.0, description="Timestamp in seconds relative to scene start (0.0 = start of cut).")
    yaw: float = Field(0.0, ge=-180.0, le=180.0, description="Horizontal pan in degrees (-180..180, 0 = front).")
    pitch: float = Field(0.0, ge=-90.0, le=90.0, description="Vertical tilt in degrees (-90..90, 0 = horizon).")
    fov: float = Field(90.0, ge=30.0, le=130.0, description="Horizontal field of view in degrees.")


class PlannedScene(BaseModel):
    """A single ordered clip/scene in the final edit."""

    id: str = Field(..., min_length=1, description="Short slug identifier (e.g., 'waikiki_sunset').")
    source_file: str = Field(..., description="Filename (relative to source_dir) or absolute path to source media.")
    proxy_file: Optional[str] = Field(None, description="Optional .lrv proxy filename for fast preview rendering.")
    media_type: MediaType = "video_360"
    start: float = Field(0.0, ge=0.0, description="Trim start time in seconds (for videos).")
    end: float = Field(..., gt=0.0, description="Trim end time in seconds (or display duration for photos).")
    keyframes: list[CameraKeyframe] = Field(
        default_factory=lambda: [CameraKeyframe(t=0.0, yaw=0.0, pitch=0.0, fov=90.0)],
        description="Reframing keyframes for 360 media (sorted by t).",
    )
    track_object: Optional[str] = Field(
        None,
        description="Optional object label to auto-track from *_analysis.json (e.g., 'person') with headroom bias.",
    )
    ken_burns: Optional[Literal["zoom_in", "zoom_out", "pan_left", "pan_right"]] = Field(
        None,
        description="Optional smooth Ken Burns motion for flat photos (photo_flat).",
    )
    title: Optional[str] = Field(None, description="Optional on-screen title for Google Vids.")
    caption: Optional[str] = Field(None, description="Optional subtitle/caption text.")
    narration: Optional[str] = Field(None, description="Optional voiceover script for this scene in Google Vids.")
    transition: Literal["cut", "crossfade", "fade_black"] = "cut"
    notes: Optional[str] = Field(None, description="Director rationale for why this shot was chosen.")

    @model_validator(mode="after")
    def _validate_timing_and_keyframes(self) -> "PlannedScene":
        if self.media_type in ("video_360", "video_flat") and self.end <= self.start:
            raise ValueError(f"Scene '{self.id}': end ({self.end}) must be greater than start ({self.start}).")
        if self.keyframes:
            self.keyframes = sorted(self.keyframes, key=lambda k: k.t)
        return self

    @property
    def duration(self) -> float:
        if self.media_type in ("photo_360", "photo_flat"):
            return self.end
        return max(0.0, self.end - self.start)

    def resolve_source_path(self, source_dir: Path) -> Path:
        p = Path(self.source_file)
        return p if p.is_absolute() else source_dir / p

    def resolve_proxy_path(self, source_dir: Path) -> Optional[Path]:
        if not self.proxy_file:
            return None
        p = Path(self.proxy_file)
        return p if p.is_absolute() else source_dir / p


class EditPlan(BaseModel):
    """Complete, human-editable edit plan produced by the Director Agent."""

    project_name: str = Field(..., min_length=1, description="Short project name (e.g., 'trip_recap').")
    prompt: Optional[str] = Field(None, description="Creative brief / user prompt used to generate this plan.")
    source_dir: str = Field(..., description="Directory containing the raw media and *_analysis.json files.")
    aspect_ratio: AspectRatio = "16:9"
    resolution: Optional[tuple[int, int]] = Field(
        None,
        description="Output [width, height] in pixels. Defaults to 1080p for the chosen aspect_ratio.",
    )
    fps: float = Field(30.0, gt=0.0, le=120.0)
    music_mood: Optional[str] = Field(None, description="Suggested background music vibe for Google Vids.")
    scenes: list[PlannedScene] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _default_resolution(self) -> "EditPlan":
        if self.resolution is None:
            self.resolution = DEFAULT_RESOLUTIONS[self.aspect_ratio]
        return self

    @property
    def total_duration(self) -> float:
        return round(sum(scene.duration for scene in self.scenes), 2)

    def validate_files_exist(self) -> list[str]:
        """Return a list of missing source files (empty list means all sources exist)."""
        root = Path(self.source_dir)
        missing: list[str] = []
        for scene in self.scenes:
            src = scene.resolve_source_path(root)
            if not src.exists():
                missing.append(f"{scene.id}: missing {src}")
        return missing
