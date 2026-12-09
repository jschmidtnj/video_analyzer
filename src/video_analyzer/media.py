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

        return VideoMetadata(
            width=v0.width,
            height=v0.height,
            fps=round(fps, 3),
            duration_sec=round(duration_sec, 2),
            video_stream_count=len(v_streams),
            has_audio=len(a_streams) > 0,
            layout_360=layout_360,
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
            next_t = 0.0
            for frame in container.decode(s0):
                if frame.pts is None or s0.time_base is None:
                    continue
                t = float(frame.pts * s0.time_base)
                if t + 1e-3 < next_t:
                    continue
                rgb = frame.to_ndarray(format="rgb24")
                yield (round(t, 2), rgb)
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
