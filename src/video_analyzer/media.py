"""Media discovery, Insta360 LRV/INSV pairing, and PyAV/Pillow frame & audio loaders."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import av
import numpy as np
from PIL import Image, ImageOps
import pillow_heif

from video_analyzer.projection import Layout360
from video_analyzer.schemas import MediaType

pillow_heif.register_heif_opener()

VIDEO_360_EXTS = {".lrv", ".insv"}
PHOTO_360_EXTS = {".insp"}
VIDEO_FLAT_EXTS = {".mp4", ".mov", ".mkv", ".m4v", ".avi"}
PHOTO_FLAT_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}

# Matches Insta360 naming like LRV_20261205_004327_01_013.lrv or VID_20261205_004327_00_013.insv
_INSTA360_RE = re.compile(r"^(?:LRV|VID)_(\d{8}_\d{6})_(\d{2})_(\d+)$", re.IGNORECASE)
_FILENAME_DT_RE = re.compile(r"(\d{4})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})")
_ISO6709_RE = re.compile(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")


@dataclass
class MediaItem:
    """A single logical media item (clip or photo) to analyze."""

    clip_id: str
    media_type: MediaType
    source_path: Path  # Original high-res file (e.g., .insv, .mp4, .insp, .jpg)
    analysis_path: Path  # File actually decoded (e.g., .lrv proxy if available, else source_path)
    proxy_path: Optional[Path] = None


@dataclass
class VideoMetadata:
    """Basic metadata read from a video container."""

    width: int
    height: int
    fps: float
    duration_sec: float
    video_stream_count: int
    has_audio: bool
    layout_360: Optional[Layout360] = None
    captured_at: Optional[str] = None
    gps: Optional[list[float]] = None


def _filename_timestamp_fallback(path: Path) -> Optional[str]:
    m = _FILENAME_DT_RE.search(path.stem)
    if not m:
        return None
    y, mo, d, h, mi, s = m.groups()
    return f"{y}-{mo}-{d}T{h}:{mi}:{s}"


def _parse_iso6709(val: str) -> Optional[list[float]]:
    m = _ISO6709_RE.search(val)
    if not m:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    if abs(lat) < 1e-5 and abs(lon) < 1e-5:
        return None
    return [round(lat, 6), round(lon, 6)]


def _dms_to_deg(dms, ref: str) -> Optional[float]:
    try:
        d, m, s = (float(x) for x in dms)
    except Exception:
        return None
    val = d + m / 60.0 + s / 3600.0
    if str(ref).upper().startswith(("S", "W")):
        val = -val
    return val


def extract_photo_metadata(path: Path) -> tuple[Optional[str], Optional[list[float]]]:
    """Extract (captured_at ISO string, [lat, lon]) from EXIF, falling back to filename."""
    captured_at: Optional[str] = None
    gps: Optional[list[float]] = None
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if exif:
                # 36867=DateTimeOriginal, 306=DateTime
                dt_raw = exif.get(36867) or exif.get(306)
                if not dt_raw:
                    exif_ifd = exif.get_ifd(34665)
                    dt_raw = exif_ifd.get(36867) if exif_ifd else None
                if isinstance(dt_raw, str) and len(dt_raw) >= 19:
                    # "YYYY:MM:DD HH:MM:SS" -> "YYYY-MM-DDTHH:MM:SS"
                    captured_at = dt_raw[:10].replace(":", "-") + "T" + dt_raw[11:19]

                gps_ifd = exif.get_ifd(34853)
                if gps_ifd and 2 in gps_ifd and 4 in gps_ifd:
                    lat = _dms_to_deg(gps_ifd[2], gps_ifd.get(1, "N"))
                    lon = _dms_to_deg(gps_ifd[4], gps_ifd.get(3, "E"))
                    if lat is not None and lon is not None and not (abs(lat) < 1e-5 and abs(lon) < 1e-5):
                        gps = [round(lat, 6), round(lon, 6)]
    except Exception:
        pass

    if captured_at is None:
        captured_at = _filename_timestamp_fallback(path)
    return captured_at, gps


def _insta360_key(path: Path) -> Optional[tuple[str, str]]:
    """Return canonical (timestamp, clip_num) key for Insta360 VID/LRV files."""
    m = _INSTA360_RE.match(path.stem)
    if not m:
        return None
    return (m.group(1), m.group(3))


def discover_media(input_path: Path, recursive: bool = False) -> list[MediaItem]:
    """Discover all supported 360 and flat video/photo files, pairing Insta360 LRV+INSV."""
    if input_path.is_file():
        files = [input_path]
    else:
        pattern = "**/*" if recursive else "*"
        files = sorted(p for p in input_path.glob(pattern) if p.is_file() and not p.name.startswith("."))

    # Group Insta360 LRV and INSV files by directory + canonical key
    insta_groups: dict[tuple[Path, str, str], dict[str, Path]] = {}
    items: list[MediaItem] = []

    for f in files:
        ext = f.suffix.lower()
        if ext in VIDEO_360_EXTS:
            key = _insta360_key(f)
            if key is not None:
                gkey = (f.parent, key[0], key[1])
                group = insta_groups.setdefault(gkey, {})
                if ext == ".lrv":
                    group["lrv"] = f
                elif "_00_" in f.stem or "insv" not in group:
                    group["insv"] = f
            else:
                items.append(
                    MediaItem(
                        clip_id=f.stem,
                        media_type="video_360",
                        source_path=f,
                        analysis_path=f,
                    )
                )
        elif ext in PHOTO_360_EXTS:
            items.append(
                MediaItem(
                    clip_id=f.stem,
                    media_type="photo_360",
                    source_path=f,
                    analysis_path=f,
                )
            )
        elif ext in VIDEO_FLAT_EXTS:
            items.append(
                MediaItem(
                    clip_id=f.stem,
                    media_type="video_flat",
                    source_path=f,
                    analysis_path=f,
                )
            )
        elif ext in PHOTO_FLAT_EXTS:
            items.append(
                MediaItem(
                    clip_id=f.stem,
                    media_type="photo_flat",
                    source_path=f,
                    analysis_path=f,
                )
            )

    for (_parent, _ts, _num), group in sorted(insta_groups.items()):
        lrv = group.get("lrv")
        insv = group.get("insv")
        if insv and lrv:
            items.append(
                MediaItem(
                    clip_id=insv.stem,
                    media_type="video_360",
                    source_path=insv,
                    analysis_path=lrv,
                    proxy_path=lrv,
                )
            )
        elif lrv:
            items.append(
                MediaItem(
                    clip_id=lrv.stem,
                    media_type="video_360",
                    source_path=lrv,
                    analysis_path=lrv,
                )
            )
        elif insv:
            items.append(
                MediaItem(
                    clip_id=insv.stem,
                    media_type="video_360",
                    source_path=insv,
                    analysis_path=insv,
                )
            )

    items.sort(key=lambda x: x.clip_id)
    return items


def probe_video(path: Path, is_360: bool) -> VideoMetadata:
    """Read video container metadata via PyAV."""
    with av.open(str(path)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        a_streams = [s for s in container.streams if s.type == "audio"]
        if not v_streams:
            raise ValueError(f"No video streams found in {path}")

        v0 = v_streams[0]
        fps = float(v0.average_rate) if v0.average_rate else 30.0
        if container.duration is not None:
            duration_sec = float(container.duration) / float(av.time_base)
        elif v0.duration is not None and v0.time_base is not None:
            duration_sec = float(v0.duration * v0.time_base)
        else:
            duration_sec = 0.0

        layout_360: Optional[Layout360] = None
        if is_360:
            layout_360 = "dual_fisheye_sbs"

        meta_dict = {k.lower(): v for k, v in container.metadata.items()}
        ct = meta_dict.get("creation_time")
        captured_at: Optional[str] = None
        if isinstance(ct, str) and ct.strip():
            # Normalize "2026-12-04T11:44:53.000000Z" -> "2026-12-04T11:44:53Z"
            captured_at = re.sub(r"\.\d+Z$", "Z", ct.strip())
        else:
            captured_at = _filename_timestamp_fallback(path)

        gps: Optional[list[float]] = None
        for loc_key in ("location", "com.apple.quicktime.location.iso6709", "location-eng"):
            if loc_key in meta_dict:
                gps = _parse_iso6709(str(meta_dict[loc_key]))
                if gps is not None:
                    break

        return VideoMetadata(
            width=v0.width,
            height=v0.height,
            fps=round(fps, 3),
            duration_sec=round(duration_sec, 2),
            video_stream_count=len(v_streams),
            has_audio=len(a_streams) > 0,
            layout_360=layout_360,
            captured_at=captured_at,
            gps=gps,
        )


def sample_video_frames(
    path: Path,
    sample_fps: float = 1.0,
    is_360: bool = False,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_sec, rgb_frame) sampled at approximately sample_fps.

    For dual-stream Insta360 .lrv/.insv files, combines front (stream 0) and back
    (stream 1) circular fisheye frames side-by-side into a single RGB array.
    """
    interval = 1.0 / max(sample_fps, 0.05)

    with av.open(str(path)) as container:
        v_streams = [s for s in container.streams if s.type == "video"]
        if not v_streams:
            return

        dual_stream = is_360 and len(v_streams) >= 2
        if dual_stream:
            s0, s1 = v_streams[0], v_streams[1]
            s0.thread_type = "AUTO"
            s1.thread_type = "AUTO"
            next_t = 0.0
            pending_f0: Optional[tuple[float, np.ndarray]] = None
            pending_f1: Optional[tuple[float, np.ndarray]] = None

            for packet in container.demux(s0, s1):
                for frame in packet.decode():
                    if frame.pts is None or packet.stream.time_base is None:
                        continue
                    t = float(frame.pts * packet.stream.time_base)
                    if t + 1e-3 < next_t:
                        continue
                    rgb = frame.to_ndarray(format="rgb24")
                    if packet.stream == s0:
                        pending_f0 = (t, rgb)
                    else:
                        pending_f1 = (t, rgb)

                    if pending_f0 is not None and pending_f1 is not None:
                        if abs(pending_f0[0] - pending_f1[0]) <= 0.15:
                            combined = np.hstack([pending_f0[1], pending_f1[1]])
                            yield (round(pending_f0[0], 2), combined)
                            next_t = pending_f0[0] + interval
                            pending_f0 = None
                            pending_f1 = None
        else:
            s0 = v_streams[0]
            s0.thread_type = "AUTO"
            s0.codec_context.skip_frame = "NONREF"
            duration_sec = (float(container.duration) / float(av.time_base)) if container.duration else 0.0

            # Use direct keyframe seeking when sampling sparsely (interval >= 0.8s)
            if interval >= 0.8 and duration_sec > interval:
                target_t = 0.0
                last_yielded = -1.0
                while target_t < duration_sec:
                    try:
                        container.seek(int(target_t * av.time_base), backward=True, any_frame=False)
                    except av.AVError:
                        break
                    found = False
                    for frame in container.decode(s0):
                        if frame.pts is None or s0.time_base is None:
                            continue
                        t = float(frame.pts * s0.time_base)
                        if t + 1e-3 < target_t:
                            continue
                        if t <= last_yielded + 1e-3:
                            continue
                        yield (round(t, 2), frame.to_ndarray(format="rgb24"))
                        last_yielded = t
                        target_t = t + interval
                        found = True
                        break
                    if not found:
                        break
            else:
                next_t = 0.0
                for frame in container.decode(s0):
                    if frame.pts is None or s0.time_base is None:
                        continue
                    t = float(frame.pts * s0.time_base)
                    if t + 1e-3 < next_t:
                        continue
                    yield (round(t, 2), frame.to_ndarray(format="rgb24"))
                    next_t = t + interval


def extract_audio_mono_16k(path: Path) -> Optional[np.ndarray]:
    """Decode audio track to a 16kHz mono float32 numpy array via PyAV."""
    with av.open(str(path)) as container:
        a_streams = [s for s in container.streams if s.type == "audio"]
        if not a_streams:
            return None

        stream = a_streams[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []

        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            if not isinstance(resampled, list):
                resampled = [resampled]
            for rf in resampled:
                if rf is None:
                    continue
                arr = rf.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32, copy=False))

        if not chunks:
            return None
        return np.concatenate(chunks)


def load_photo(path: Path) -> np.ndarray:
    """Load a still photo (.insp, .jpg, .png, .heic, .webp) as an RGB numpy array."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        rgb = img.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)
