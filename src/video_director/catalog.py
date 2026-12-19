"""Build a compact media catalog from per-clip *_analysis.json files for the Director Agent."""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from video_analyzer.schemas import MediaType

MEDIA_TYPES_360: frozenset[str] = frozenset({"video_360", "photo_360"})


class CatalogObjectHint(BaseModel):
    """Compact object location hint to guide 360 reframing."""

    label: str
    description: str | None = None
    prominence: str | None = None
    facing_camera: bool | None = None
    yaw: float | None = None
    pitch: float | None = None
    start_yaw: float | None = None
    start_pitch: float | None = None
    end_yaw: float | None = None
    end_pitch: float | None = None
    w: float | None = None
    h: float | None = None


class CatalogSegment(BaseModel):
    """Condensed video segment entry for Director planning."""

    start: float
    end: float
    description: str
    lighting: str | None = None
    motion: float | None = None
    stability: float | None = None
    sharpness: float | None = None
    clean_range: list[float] | None = None
    has_speech: bool = False
    transcript: str | None = None
    key_objects: list[CatalogObjectHint] = Field(default_factory=list)


class CatalogEntry(BaseModel):
    """Condensed per-clip entry in the Director catalog."""

    file: str
    proxy_file: str | None = None
    type: MediaType
    captured_at: str | None = None
    duration: float | None = None
    fps: float | None = None
    summary: str
    activity: str | None = None
    environment: str | None = None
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
    proxy_file: str | None = None
    type: MediaType
    captured_at: str | None = None
    duration: float | None = None
    summary: str
    activity: str | None = None
    tags: list[str] = Field(default_factory=list)
    segment_count: int = 0
    max_sharpness: float | None = None
    avg_stability: float | None = None


class MediaCatalogIndex(BaseModel):
    """Compact index of all clips so a Director Agent can shortlist in a single read."""

    source_dir: str
    clip_count: int
    total_duration_sec: float
    entries: list[CatalogIndexEntry]


def _truncate_text(text: str, max_chars: int) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def build_catalog_index(catalog: MediaCatalog, max_summary_chars: int = 85, max_tags: int = 3) -> MediaCatalogIndex:
    """Create a compact MediaCatalogIndex from a full MediaCatalog (fits in one read)."""
    index_entries: list[CatalogIndexEntry] = []
    for e in catalog.entries:
        sharpness_vals = [s.sharpness for s in e.segments if s.sharpness is not None]
        stability_vals = [s.stability for s in e.segments if s.stability is not None]
        index_entries.append(
            CatalogIndexEntry(
                file=e.file,
                type=e.type,
                captured_at=e.captured_at,
                duration=e.duration,
                summary=_truncate_text(e.summary, max_summary_chars),
                activity=e.activity,
                tags=e.tags[:max_tags],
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
    return [e for e in catalog.entries if e.file in wanted or Path(e.file).stem in wanted_stems]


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
    start_yaw = start_pitch = end_yaw = end_pitch = None
    positions = obj.get("positions") or []
    if positions:
        # Use the median position sample as the representative framing anchor.
        mid = positions[len(positions) // 2]
        yaw = mid.get("yaw")
        pitch = mid.get("pitch")
        w = mid.get("w")
        h = mid.get("h")
        if len(positions) >= 2:
            first, last = positions[0], positions[-1]
            fy, ly = first.get("yaw"), last.get("yaw")
            fp, lp = first.get("pitch"), last.get("pitch")
            if fy is not None and ly is not None:
                dy = abs(((float(ly) - float(fy) + 180.0) % 360.0) - 180.0)
                dp = abs(float(lp) - float(fp)) if (fp is not None and lp is not None) else 0.0
                if dy >= 6.0 or dp >= 4.0:
                    start_yaw = round(float(fy), 1)
                    end_yaw = round(float(ly), 1)
                    if fp is not None and lp is not None:
                        start_pitch = round(float(fp), 1)
                        end_pitch = round(float(lp), 1)
    return CatalogObjectHint(
        label=obj.get("label", "unknown"),
        description=obj.get("description"),
        prominence=obj.get("prominence"),
        facing_camera=obj.get("facing_camera"),
        yaw=yaw,
        pitch=pitch,
        start_yaw=start_yaw,
        start_pitch=start_pitch,
        end_yaw=end_yaw,
        end_pitch=end_pitch,
        w=w,
        h=h,
    )


DEFAULT_DENYLIST_NAMES: tuple[str, ...] = ("denylist.txt", ".directorignore")


def load_denylist(media_dir: Path, denylist_path: Path | None = None) -> list[str]:
    """Load clip filename/stem/glob exclusion patterns from *denylist_path* or *media_dir*/denylist.txt."""
    candidates = [denylist_path] if denylist_path is not None else [media_dir / n for n in DEFAULT_DENYLIST_NAMES]
    patterns: list[str] = []
    for path in candidates:
        if path is None or not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            clean = line.split("#", 1)[0].strip()
            if clean:
                patterns.append(clean)
    return patterns


def is_denylisted(filename: str, patterns: list[str]) -> bool:
    """Return True if *filename* (or its stem) matches any pattern in *patterns*."""
    stem = Path(filename).stem
    for pat in patterns:
        if filename == pat or stem == pat or fnmatch.fnmatch(filename, pat) or fnmatch.fnmatch(stem, pat):
            return True
    return False


def filter_catalog_360(catalog: MediaCatalog) -> MediaCatalog:
    """Return a copy of *catalog* containing only 360° entries (`video_360`, `photo_360`)."""
    entries = [e for e in catalog.entries if e.type in MEDIA_TYPES_360]
    total_dur = round(sum(e.duration or 0.0 for e in entries), 2)
    return MediaCatalog(
        source_dir=catalog.source_dir,
        clip_count=len(entries),
        total_duration_sec=total_dur,
        entries=entries,
    )


def build_catalog(
    media_dir: Path,
    max_objects_per_segment: int = 4,
    denylist_path: Path | None = None,
    only_360: bool = False,
) -> MediaCatalog:
    """Scan *media_dir* for *_analysis.json files and compile a compact MediaCatalog."""
    json_files = sorted(media_dir.glob("*_analysis.json"))
    deny_patterns = load_denylist(media_dir, denylist_path=denylist_path)
    entries: list[CatalogEntry] = []

    for jf in json_files:
        raw: dict[str, Any] = json.loads(jf.read_text(encoding="utf-8"))
        if deny_patterns and is_denylisted(raw["file"], deny_patterns):
            continue
        if only_360 and raw.get("type") not in MEDIA_TYPES_360:
            continue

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

        photo_objects = [_summarize_object(o) for o in (raw.get("objects") or [])[:max_objects_per_segment]]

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


def serialize_catalog_index(index: MediaCatalogIndex) -> str:
    """Serialize *index* as valid JSON with one compact line per clip (fits in a single read)."""
    header = {
        "source_dir": index.source_dir,
        "clip_count": index.clip_count,
        "total_duration_sec": index.total_duration_sec,
    }
    lines = ["{"]
    for k, v in header.items():
        lines.append(f'  "{k}": {json.dumps(v)},')
    lines.append('  "entries": [')
    n = len(index.entries)
    for i, entry in enumerate(index.entries):
        comma = "," if i + 1 < n else ""
        row = json.dumps(entry.model_dump(exclude_none=True), separators=(",", ":"))
        lines.append(f"    {row}{comma}")
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def format_inspected_clips(
    clips: list[CatalogEntry],
    include_background: bool = False,
    min_sharpness: float = 0.0,
    max_segments: int | None = 6,
) -> str:
    """Format inspected clips as compact valid JSON (one line per segment) to avoid tool truncation."""
    effective_max_segments = max_segments
    if effective_max_segments is not None and effective_max_segments > 0 and len(clips) > 3:
        effective_max_segments = min(effective_max_segments, max(2, 18 // len(clips)))

    lines = ["["]
    for ci, clip in enumerate(clips):
        clip_comma = "," if ci + 1 < len(clips) else ""
        meta = clip.model_dump(
            include={"file", "type", "captured_at", "duration"},
            exclude_none=True,
        )
        lines.append("  {")
        for k, v in meta.items():
            lines.append(f'    "{k}": {json.dumps(v, separators=(",", ":"))},')

        if clip.photo_objects:
            objs = [
                o.model_dump(exclude_none=True)
                for o in clip.photo_objects
                if include_background or o.prominence != "background"
            ]
            lines.append(f'    "photo_objects": {json.dumps(objs, separators=(",", ":"))},')

        filtered = [
            seg for seg in clip.segments if not (min_sharpness > 0.0 and (seg.sharpness or 0.0) < min_sharpness)
        ]
        omitted = 0
        if effective_max_segments is not None and effective_max_segments > 0 and len(filtered) > effective_max_segments:
            omitted = len(filtered) - effective_max_segments
            ranked = sorted(
                filtered,
                key=lambda s: (s.sharpness or 0.0) + (s.stability or 0.0) + (0.2 if s.clean_range else 0.0),
                reverse=True,
            )[:effective_max_segments]
            filtered = sorted(ranked, key=lambda s: s.start)

        segs = []
        for seg in filtered:
            seg_d = seg.model_dump(exclude={"key_objects", "has_speech"}, exclude_none=True)
            for metric in ("motion", "stability", "sharpness"):
                if isinstance(seg_d.get(metric), float):
                    seg_d[metric] = round(seg_d[metric], 2)
            if isinstance(seg_d.get("description"), str):
                seg_d["description"] = _truncate_text(seg_d["description"], 120)
            if isinstance(seg_d.get("transcript"), str):
                seg_d["transcript"] = _truncate_text(seg_d["transcript"], 160)
            elif seg.has_speech:
                seg_d["has_speech"] = True

            raw_objs = [o for o in seg.key_objects if include_background or o.prominence != "background"]
            if not include_background:
                described = [o for o in raw_objs if o.prominence in ("primary", "secondary") or o.description]
                if described:
                    raw_objs = described
                raw_objs = raw_objs[:2]

            objs = []
            for o in raw_objs:
                od = o.model_dump(exclude={"start_pitch", "end_pitch"}, exclude_none=True)
                if od.get("facing_camera") is False:
                    od.pop("facing_camera", None)
                for deg_field in ("yaw", "pitch", "start_yaw", "end_yaw", "w", "h"):
                    if isinstance(od.get(deg_field), float):
                        od[deg_field] = round(od[deg_field])
                if isinstance(od.get("description"), str):
                    od["description"] = _truncate_text(od["description"], 40)
                objs.append(od)
            if objs:
                seg_d["key_objects"] = objs
            segs.append(seg_d)

        if omitted > 0:
            lines.append(f'    "segments_omitted": {omitted},')
        lines.append('    "segments": [')
        for si, sd in enumerate(segs):
            s_comma = "," if si + 1 < len(segs) else ""
            lines.append(f"      {json.dumps(sd, separators=(',', ':'))}{s_comma}")
        lines.append("    ]")
        lines.append(f"  }}{clip_comma}")
    lines.append("]")
    return "\n".join(lines)
