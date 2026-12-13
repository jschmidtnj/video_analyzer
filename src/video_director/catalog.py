"""Build a compact media catalog from per-clip *_analysis.json files for the Director Agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from video_analyzer.schemas import MediaType


class CatalogObjectHint(BaseModel):
    """Compact object location hint to guide 360 reframing."""

    label: str
    description: Optional[str] = None
    prominence: Optional[str] = None
    facing_camera: Optional[bool] = None
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    w: Optional[float] = None
    h: Optional[float] = None


class CatalogSegment(BaseModel):
    """Condensed video segment entry for Director planning."""

    start: float
    end: float
    description: str
    lighting: Optional[str] = None
    motion: Optional[float] = None
    stability: Optional[float] = None
    sharpness: Optional[float] = None
    clean_range: Optional[list[float]] = None
    has_speech: bool = False
    transcript: Optional[str] = None
    key_objects: list[CatalogObjectHint] = Field(default_factory=list)


class CatalogEntry(BaseModel):
    """Condensed per-clip entry in the Director catalog."""

    file: str
    proxy_file: Optional[str] = None
    type: MediaType
    captured_at: Optional[str] = None
    duration: Optional[float] = None
    fps: Optional[float] = None
    summary: str
    activity: Optional[str] = None
    environment: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    segments: list[CatalogSegment] = Field(default_factory=list)
    photo_objects: list[CatalogObjectHint] = Field(default_factory=list)


class MediaCatalog(BaseModel):
    """Complete media catalog sorted chronologically."""

    source_dir: str
    clip_count: int
    total_duration_sec: float
    entries: list[CatalogEntry]


class CatalogIndexEntry(BaseModel):
    """Ultra-compact 1-clip summary for fast Director shortlisting."""

    file: str
    proxy_file: Optional[str] = None
    type: MediaType
    captured_at: Optional[str] = None
    duration: Optional[float] = None
    summary: str
    activity: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    segment_count: int = 0
    max_sharpness: Optional[float] = None
    avg_stability: Optional[float] = None


class MediaCatalogIndex(BaseModel):
    """Compact index of all clips so a Director Agent can shortlist in a single read."""

    source_dir: str
    clip_count: int
    total_duration_sec: float
    entries: list[CatalogIndexEntry]


def build_catalog_index(catalog: MediaCatalog) -> MediaCatalogIndex:
    """Create a compact MediaCatalogIndex from a full MediaCatalog."""
    index_entries: list[CatalogIndexEntry] = []
    for e in catalog.entries:
        sharpness_vals = [s.sharpness for s in e.segments if s.sharpness is not None]
        stability_vals = [s.stability for s in e.segments if s.stability is not None]
        index_entries.append(
            CatalogIndexEntry(
                file=e.file,
                proxy_file=e.proxy_file,
                type=e.type,
                captured_at=e.captured_at,
                duration=e.duration,
                summary=e.summary,
                activity=e.activity,
                tags=e.tags,
                segment_count=len(e.segments),
                max_sharpness=round(max(sharpness_vals), 3) if sharpness_vals else None,
                avg_stability=round(sum(stability_vals) / len(stability_vals), 3) if stability_vals else None,
            )
        )
    return MediaCatalogIndex(
        source_dir=catalog.source_dir,
        clip_count=catalog.clip_count,
        total_duration_sec=catalog.total_duration_sec,
        entries=index_entries,
    )


def inspect_catalog_clips(catalog: MediaCatalog, filenames: list[str]) -> list[CatalogEntry]:
    """Return full CatalogEntry details for the requested clip filenames (exact or stem match)."""
    wanted = {f.strip() for f in filenames if f.strip()}
    wanted_stems = {Path(f).stem for f in wanted}
    return [
        e for e in catalog.entries
        if e.file in wanted or Path(e.file).stem in wanted_stems
    ]


def search_catalog_entries(
    catalog: MediaCatalog,
    query: str = "",
    media_type: str = "",
    min_sharpness: float = 0.0,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Search *catalog* by keyword, media_type, and minimum sharpness."""
    terms = [t.lower() for t in query.split() if t.strip()]
    results: list[dict[str, Any]] = []
    for e in catalog.entries:
        if media_type and e.type != media_type:
            continue
        max_sharp = max((s.sharpness for s in e.segments if s.sharpness is not None), default=1.0)
        if min_sharpness > 0.0 and max_sharp < min_sharpness:
            continue
        if terms:
            haystack = " ".join(
                [
                    e.file,
                    e.summary,
                    e.activity or "",
                    e.environment or "",
                    " ".join(e.tags),
                    " ".join(s.description for s in e.segments),
                ]
            ).lower()
            if not all(t in haystack for t in terms):
                continue
        results.append(
            {
                "file": e.file,
                "proxy_file": e.proxy_file,
                "type": e.type,
                "captured_at": e.captured_at,
                "duration": e.duration,
                "summary": e.summary,
                "tags": e.tags,
                "max_sharpness": round(max_sharp, 3) if e.segments else None,
            }
        )
        if len(results) >= max(1, limit):
            break
    return results


def _summarize_object(obj: dict[str, Any]) -> CatalogObjectHint:
    yaw = obj.get("yaw")
    pitch = obj.get("pitch")
    w = obj.get("w")
    h = obj.get("h")
    positions = obj.get("positions") or []
    if positions:
        # Use the median position sample as the representative framing anchor.
        mid = positions[len(positions) // 2]
        yaw = mid.get("yaw")
        pitch = mid.get("pitch")
        w = mid.get("w")
        h = mid.get("h")
    return CatalogObjectHint(
        label=obj.get("label", "unknown"),
        description=obj.get("description"),
        prominence=obj.get("prominence"),
        facing_camera=obj.get("facing_camera"),
        yaw=yaw,
        pitch=pitch,
        w=w,
        h=h,
    )


def build_catalog(media_dir: Path, max_objects_per_segment: int = 4) -> MediaCatalog:
    """Scan *media_dir* for *_analysis.json files and compile a compact MediaCatalog."""
    json_files = sorted(media_dir.glob("*_analysis.json"))
    entries: list[CatalogEntry] = []

    for jf in json_files:
        raw: dict[str, Any] = json.loads(jf.read_text(encoding="utf-8"))

        segments: list[CatalogSegment] = []
        for seg in raw.get("segments") or []:
            # Prioritize primary subjects, then people facing camera.
            prom_rank = {"primary": 0, "secondary": 1, "background": 2}
            sorted_objs = sorted(
                seg.get("objects") or [],
                key=lambda o: (
                    prom_rank.get(o.get("prominence") or "", 1),
                    0 if o.get("label") == "person" else 1,
                    0 if o.get("facing_camera") else 1,
                ),
            )[:max_objects_per_segment]
            audio = seg.get("audio") or {}
            segments.append(
                CatalogSegment(
                    start=seg["start"],
                    end=seg["end"],
                    description=seg.get("description", ""),
                    lighting=seg.get("lighting"),
                    motion=seg.get("motion"),
                    stability=seg.get("stability"),
                    sharpness=seg.get("sharpness"),
                    clean_range=seg.get("clean_range"),
                    has_speech=bool(audio.get("has_speech", False)),
                    transcript=audio.get("transcript"),
                    key_objects=[_summarize_object(o) for o in sorted_objs],
                )
            )

        photo_objects = [
            _summarize_object(o) for o in (raw.get("objects") or [])[:max_objects_per_segment]
        ]

        entries.append(
            CatalogEntry(
                file=raw["file"],
                proxy_file=raw.get("proxy_file"),
                type=raw["type"],
                captured_at=raw.get("captured_at"),
                duration=raw.get("duration"),
                fps=raw.get("fps"),
                summary=raw.get("summary", ""),
                activity=raw.get("activity"),
                environment=raw.get("environment"),
                tags=raw.get("tags") or [],
                segments=segments,
                photo_objects=photo_objects,
            )
        )

    entries.sort(key=lambda e: (e.captured_at or "", e.file))
    total_dur = round(sum(e.duration or 0.0 for e in entries), 2)

    return MediaCatalog(
        source_dir=str(media_dir),
        clip_count=len(entries),
        total_duration_sec=total_dur,
        entries=entries,
    )
