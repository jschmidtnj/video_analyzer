"""Pydantic V2 data models for the Director Agent's edit plan and editor export data."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from video_analyzer.schemas import MediaType

AspectRatio = Literal["16:9", "9:16", "1:1", "2:1"]
OutputProjection = Literal["flat", "360"]
ResolutionPreset = Literal["720p", "1080p", "1440p", "4k", "5.7k", "8k"]

RESOLUTION_PRESETS: dict[str, dict[str, tuple[int, int]]] = {
    "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (720, 720), "2:1": (1440, 720)},
    "1080p": {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "2:1": (1920, 960)},
    "1440p": {"16:9": (2560, 1440), "9:16": (1440, 2560), "1:1": (1440, 1440), "2:1": (2880, 1440)},
    "4k": {"16:9": (3840, 2160), "9:16": (2160, 3840), "1:1": (2160, 2160), "2:1": (3840, 1920)},
}

RESOLUTION_PRESETS_360: dict[str, tuple[int, int]] = {
    "720p": (1440, 720),
    "1080p": (1920, 960),
    "2k": (1920, 960),
    "1440p": (2880, 1440),
    "4k": (3840, 1920),
    "5.7k": (5760, 2880),
    "8k": (7680, 3840),
}

DEFAULT_RESOLUTIONS: dict[str, tuple[int, int]] = RESOLUTION_PRESETS["1080p"]
DEFAULT_360_RESOLUTION: tuple[int, int] = RESOLUTION_PRESETS_360["4k"]


def resolve_resolution(
    aspect_ratio: AspectRatio,
    preset: str = "1080p",
    projection: OutputProjection = "flat",
) -> tuple[int, int]:
    """Return (width, height) for *aspect_ratio*, *preset*, and output *projection* ('flat' or '360')."""
    key = preset.strip().lower()
    if projection == "360" or aspect_ratio == "2:1":
        if key not in RESOLUTION_PRESETS_360:
            raise ValueError(f"Unsupported 360° resolution preset '{preset}'. Choose from: 1080p, 1440p, 4k, 5.7k, 8k.")
        return RESOLUTION_PRESETS_360[key]
    if key not in RESOLUTION_PRESETS:
        raise ValueError(f"Unsupported resolution preset '{preset}'. Choose from: 720p, 1080p, 1440p, 4k.")
    return RESOLUTION_PRESETS[key][aspect_ratio]


class CameraKeyframe(BaseModel):
    """Virtual camera orientation at a timestamp (seconds relative to clip start)."""

    t: float = Field(..., ge=0.0, description="Timestamp in seconds relative to scene start (0.0 = start of cut).")
    yaw: float = Field(0.0, ge=-180.0, le=180.0, description="Horizontal pan in degrees (-180..180, 0 = front).")
    pitch: float = Field(0.0, ge=-90.0, le=90.0, description="Vertical tilt in degrees (-90..90, 0 = horizon).")
    fov: float = Field(90.0, ge=30.0, le=130.0, description="Horizontal field of view in degrees.")


class ScenePhoto(BaseModel):
    """A still photo asset attached to a scene for canvas placement/overlays in a video editor."""

    source_file: str = Field(..., description="Filename (relative to source_dir) or absolute path to photo.")
    media_type: Literal["photo_flat", "photo_360"] = "photo_flat"
    yaw: float = Field(0.0, ge=-180.0, le=180.0, description="Reframing yaw in degrees (for photo_360).")
    pitch: float = Field(0.0, ge=-90.0, le=90.0, description="Reframing pitch in degrees (for photo_360).")
    fov: float = Field(95.0, ge=30.0, le=130.0, description="Horizontal FOV in degrees (for photo_360).")
    caption: str | None = Field(None, description="Optional caption or placement note for the editor.")

    def resolve_source_path(self, source_dir: Path) -> Path:
        p = Path(self.source_file)
        return p if p.is_absolute() else source_dir / p


class PlannedScene(BaseModel):
    """A single ordered clip/scene in the final edit."""

    id: str = Field(..., min_length=1, description="Short slug identifier (e.g., 'sunset_overlook').")
    source_file: str = Field(..., description="Filename (relative to source_dir) or absolute path to source media.")
    proxy_file: str | None = Field(None, description="Optional .lrv proxy filename for fast preview rendering.")
    media_type: MediaType = "video_360"
    start: float = Field(0.0, ge=0.0, description="Trim start time in seconds (for videos).")
    end: float = Field(..., gt=0.0, description="Trim end time in seconds (or display duration for photos).")
    keyframes: list[CameraKeyframe] = Field(
        default_factory=lambda: [CameraKeyframe(t=0.0, yaw=0.0, pitch=0.0, fov=90.0)],
        description="Reframing keyframes for 360 media (sorted by t).",
    )
    track_object: str | None = Field(
        None,
        description="Optional object label to auto-track from *_analysis.json (e.g., 'person') with headroom bias.",
    )
    ken_burns: Literal["zoom_in", "zoom_out", "pan_left", "pan_right"] | None = Field(
        None,
        description="Optional smooth Ken Burns motion for flat photos (photo_flat).",
    )
    title: str | None = Field(None, description="Optional on-screen title for the editor storyboard.")
    caption: str | None = Field(None, description="Optional subtitle/caption text.")
    narration: str | None = Field(None, description="Optional voiceover script for this scene.")
    transition: Literal["cut", "crossfade", "fade_black"] = "cut"
    color_grade: Literal["none", "underwater", "bright_outdoor", "backlit"] | None = Field(
        None,
        description=(
            "Optional subtle color grade preset ('underwater' restores warm reef tones on cyan/blue "
            "underwater footage; 'bright_outdoor' gently rolls off harsh highlights on overexposed sunny skies; "
            "'backlit' applies stronger highlight recovery, shadow lift, and vibrance for extreme backlit or "
            "direct-sun high-contrast scenes)."
        ),
    )
    photos: list[ScenePhoto] = Field(
        default_factory=list,
        description="Optional companion still photos to export as JPEGs alongside this scene for editor canvas layouts.",
    )
    notes: str | None = Field(None, description="Director rationale for why this shot was chosen.")

    @model_validator(mode="after")
    def _validate_timing_and_keyframes(self) -> PlannedScene:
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

    def resolve_proxy_path(self, source_dir: Path) -> Path | None:
        if not self.proxy_file:
            return None
        p = Path(self.proxy_file)
        return p if p.is_absolute() else source_dir / p


class EditPlan(BaseModel):
    """Complete, human-editable edit plan produced by the Director Agent."""

    project_name: str = Field(..., min_length=1, description="Short project name (e.g., 'trip_recap').")
    prompt: str | None = Field(None, description="Creative brief / user prompt used to generate this plan.")
    source_dir: str = Field(..., description="Directory containing the raw media and *_analysis.json files.")
    projection: OutputProjection = Field(
        "flat",
        description=(
            "Output projection: 'flat' (reframed rectilinear video) or '360' "
            "(2:1 equirectangular 360-degree video recentered to each scene's planned yaw)."
        ),
    )
    aspect_ratio: AspectRatio = "16:9"
    resolution: tuple[int, int] | None = Field(
        None,
        description=(
            "Output [width, height] in pixels. Defaults to 1080p for flat aspect ratios, "
            "or 3840x1920 (4K 2:1) when projection='360'."
        ),
    )
    fps: float = Field(30.0, gt=0.0, le=120.0)
    music_mood: str | None = Field(None, description="Suggested background music vibe for the edit.")
    scenes: list[PlannedScene] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _default_resolution(self) -> EditPlan:
        if self.projection == "360":
            flat_scenes = [sc.id for sc in self.scenes if sc.media_type in ("video_flat", "photo_flat")]
            if flat_scenes:
                raise ValueError(
                    "360° edit plans only support 360° media (`video_360`, `photo_360`); "
                    f"remove or replace flat scene(s): {', '.join(flat_scenes)}."
                )
            self.aspect_ratio = "2:1"
            if self.resolution is None:
                self.resolution = DEFAULT_360_RESOLUTION
        elif self.resolution is None:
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
            for photo in scene.photos:
                p_src = photo.resolve_source_path(root)
                if not p_src.exists():
                    missing.append(f"{scene.id} (photo): missing {p_src}")
        return missing
