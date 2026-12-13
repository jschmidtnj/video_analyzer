"""Proxy preview rendering, insta360-rs stitching, FFmpeg reframing, and Google Vids bundle export."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from video_director.schemas import CameraKeyframe, EditPlan, PlannedScene
from video_analyzer.projection import Layout360, ViewSpec, _build_remap_tables, project_view


def project_equirect_fast(
    src_frame: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    fov_deg: float,
    out_w: int,
    out_h: int,
    grid_div: int = 4,
) -> np.ndarray:
    """Fast equirectangular-to-flat projection using 1/4-res coordinate map upscaling.

    Falls back to full-resolution remap automatically if the view crosses the +/-180 deg seam
    so there are zero wrap-around artifacts.
    """
    src_h, src_w = src_frame.shape[:2]
    gw = max(32, out_w // grid_div)
    gh = max(18, out_h // grid_div)
    gx, gy = _build_remap_tables(
        src_h=src_h,
        src_w=src_w,
        layout="equirectangular",
        out_w=gw,
        out_h=gh,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        fov_deg=fov_deg,
    )
    if bool(np.any(np.abs(np.diff(gx, axis=1)) > src_w * 0.4)):
        return project_view(
            src_frame,
            layout="equirectangular",
            view=ViewSpec(name="seam_fallback", yaw_deg=yaw_deg, pitch_deg=pitch_deg, fov_deg=fov_deg),
            out_w=out_w,
            out_h=out_h,
        )
    map_x = cv2.resize(gx, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize(gy, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(
        src_frame,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def apply_headroom_bias(
    pitch: float,
    fov: float,
    obj_height_deg: Optional[float],
    label: str,
) -> tuple[float, float]:
    """Lift pitch and widen FOV for close-up people so heads are not cropped."""
    if label.lower() != "person" or obj_height_deg is None or obj_height_deg < 45.0:
        return pitch, fov
    pitch_boost = min(12.0, (obj_height_deg - 35.0) * 0.25)
    new_pitch = max(-90.0, min(90.0, pitch + pitch_boost))
    new_fov = max(fov, min(115.0, obj_height_deg * 1.35))
    return round(new_pitch, 2), round(new_fov, 2)


def synthesize_tracking_keyframes(
    scene: PlannedScene,
    source_root: Path,
    base_fov: float = 95.0,
) -> list[CameraKeyframe]:
    """Generate smooth, headroom-biased keyframes from *_analysis.json when `scene.track_object` is set."""
    if not scene.track_object:
        return scene.keyframes

    src = scene.resolve_source_path(source_root)
    analysis_path = src.with_name(f"{src.stem}_analysis.json")
    if not analysis_path.exists():
        return scene.keyframes

    raw = json.loads(analysis_path.read_text(encoding="utf-8"))
    target_label = scene.track_object.strip().lower()
    samples: list[tuple[float, float, float, float]] = []  # (rel_t, yaw, pitch, fov)

    for seg in raw.get("segments") or []:
        if seg.get("end", 0.0) < scene.start or seg.get("start", 0.0) > scene.end:
            continue
        for obj in seg.get("objects") or []:
            if str(obj.get("label", "")).strip().lower() != target_label:
                continue
            for pos in obj.get("positions") or []:
                p_start = float(pos.get("start", 0.0))
                p_end = float(pos.get("end", p_start))
                if p_end < scene.start or p_start > scene.end:
                    continue
                if pos.get("yaw") is None or pos.get("pitch") is None:
                    continue
                mid_t = max(scene.start, min(scene.end, 0.5 * (p_start + p_end))) - scene.start
                pitch, fov = apply_headroom_bias(
                    float(pos["pitch"]),
                    base_fov,
                    float(pos["h"]) if pos.get("h") is not None else None,
                    target_label,
                )
                samples.append((mid_t, float(pos["yaw"]), pitch, fov))

    if not samples:
        return scene.keyframes

    samples.sort(key=lambda x: x[0])
    # Smooth with a 3-point moving average (circular for yaw) to avoid jitter
    smoothed: list[CameraKeyframe] = []
    n = len(samples)
    for i, (t_i, _, _, _) in enumerate(samples):
        window = samples[max(0, i - 1) : min(n, i + 2)]
        sin_y = sum(math.sin(math.radians(w[1])) for w in window) / len(window)
        cos_y = sum(math.cos(math.radians(w[1])) for w in window) / len(window)
        yaw = round(math.degrees(math.atan2(sin_y, cos_y)), 2)
        pitch = round(sum(w[2] for w in window) / len(window), 2)
        fov = round(sum(w[3] for w in window) / len(window), 2)
        smoothed.append(CameraKeyframe(t=round(t_i, 2), yaw=yaw, pitch=pitch, fov=fov))

    return smoothed


def resolve_scene_keyframes(scene: PlannedScene, source_root: Path) -> PlannedScene:
    """Return a copy of *scene* with `track_object` resolved into concrete keyframes if set."""
    if not scene.track_object:
        return scene
    base_fov = scene.keyframes[0].fov if scene.keyframes else 95.0
    resolved = synthesize_tracking_keyframes(scene, source_root, base_fov=base_fov)
    return scene.model_copy(update={"keyframes": resolved})


def interpolate_camera_pose(keyframes: list[CameraKeyframe], t: float) -> CameraKeyframe:
    """Cosine ease-in-out interpolation across sorted CameraKeyframes with shortest-arc yaw."""
    if not keyframes:
        return CameraKeyframe(t=t, yaw=0.0, pitch=0.0, fov=90.0)
    if len(keyframes) == 1 or t <= keyframes[0].t:
        k = keyframes[0]
        return CameraKeyframe(t=t, yaw=k.yaw, pitch=k.pitch, fov=k.fov)
    if t >= keyframes[-1].t:
        k = keyframes[-1]
        return CameraKeyframe(t=t, yaw=k.yaw, pitch=k.pitch, fov=k.fov)

    for a, b in zip(keyframes, keyframes[1:]):
        if a.t <= t <= b.t:
            span = b.t - a.t
            frac = 0.0 if span <= 1e-6 else (t - a.t) / span
            # Smooth cosine ease-in-out
            u = 0.5 - 0.5 * math.cos(math.pi * frac)
            # Shortest angular path for yaw in [-180, 180]
            dyaw = ((b.yaw - a.yaw + 180.0) % 360.0) - 180.0
            yaw = ((a.yaw + u * dyaw + 180.0) % 360.0) - 180.0
            pitch = max(-90.0, min(90.0, a.pitch + u * (b.pitch - a.pitch)))
            fov = max(30.0, min(130.0, a.fov + u * (b.fov - a.fov)))
            return CameraKeyframe(t=t, yaw=yaw, pitch=pitch, fov=fov)

    k = keyframes[-1]
    return CameraKeyframe(t=t, yaw=k.yaw, pitch=k.pitch, fov=k.fov)


def has_animated_keyframes(scene: PlannedScene) -> bool:
    """Return True if *scene* has 2+ keyframes with changing yaw, pitch, or fov."""
    if len(scene.keyframes) < 2:
        return False
    first = scene.keyframes[0]
    return any(
        abs(k.yaw - first.yaw) > 0.25
        or abs(k.pitch - first.pitch) > 0.25
        or abs(k.fov - first.fov) > 0.25
        for k in scene.keyframes[1:]
    )


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_")
    return slug or "scene"


def _aspect_height(width: int, resolution: tuple[int, int]) -> int:
    res_w, res_h = resolution
    h = int(round(width * (res_h / res_w)))
    return max(2, h - (h % 2))


def _infer_layout_360(frame: np.ndarray) -> Layout360:
    h, w = frame.shape[:2]
    # Standard dual-fisheye side-by-side or equirectangular are both ~2:1;
    # LRV/INSV raw frames in this pipeline are dual_fisheye_sbs unless pre-stitched.
    return "dual_fisheye_sbs" if w >= h else "equirectangular"


def _extract_video_frame(video_path: Path, timestamp_sec: float) -> np.ndarray:
    """Decode a single BGR frame near *timestamp_sec* using PyAV."""
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        if timestamp_sec > 0 and stream.time_base is not None:
            pts = int(timestamp_sec / float(stream.time_base))
            try:
                container.seek(pts, stream=stream, backward=True)
            except av.AVError:
                pass
        chosen: Optional[np.ndarray] = None
        for frame in container.decode(stream):
            t = float(frame.time) if frame.time is not None else 0.0
            chosen = frame.to_ndarray(format="bgr24")
            if t >= timestamp_sec:
                break
        if chosen is None:
            raise RuntimeError(f"Could not decode any video frame from {video_path}")
        return chosen


def _load_photo_bgr(photo_path: Path) -> np.ndarray:
    with Image.open(photo_path) as img:
        rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _build_contact_sheets(
    items: list[tuple[int, PlannedScene, np.ndarray]],
    output_dir: Path,
    cols: int = 3,
    rows_per_page: int = 4,
) -> list[Path]:
    """Build paginated labeled contact sheets (up to 12 tiles per page) for crisp visual QA."""
    if not items:
        return []
    per_page = max(1, cols * rows_per_page)
    total_pages = math.ceil(len(items) / per_page)
    written: list[Path] = []
    banner_h = 28
    pad = 8

    for page_idx in range(total_pages):
        page_items = items[page_idx * per_page : (page_idx + 1) * per_page]
        page_cols = max(1, min(cols, len(page_items)))
        page_rows = math.ceil(len(page_items) / page_cols)
        tile_h, tile_w = page_items[0][2].shape[:2]
        cell_h = tile_h + banner_h

        sheet_w = page_cols * tile_w + (page_cols + 1) * pad
        sheet_h = page_rows * cell_h + (page_rows + 1) * pad
        sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)

        for i, (idx, scene, bgr) in enumerate(page_items):
            r, c = divmod(i, page_cols)
            x = pad + c * (tile_w + pad)
            y = pad + r * (cell_h + pad)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sheet.paste(Image.fromarray(rgb), (x, y + banner_h))

            kf = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
            tags = []
            if has_animated_keyframes(scene):
                tags.append("PAN")
            if scene.track_object:
                tags.append(f"TRACK:{scene.track_object}")
            tag_str = f" [{' '.join(tags)}]" if tags else ""
            label = (
                f"#{idx:02d} {scene.id} | {scene.start:.1f}-{scene.end:.1f}s "
                f"| y={kf.yaw:.0f} p={kf.pitch:.0f} f={kf.fov:.0f}{tag_str}"
            )
            draw.rectangle([x, y, x + tile_w, y + banner_h], fill=(38, 40, 48))
            draw.text((x + 6, y + 7), label[:90], fill=(235, 240, 245))

        out_name = "contact_sheet.jpg" if total_pages == 1 else f"contact_sheet_p{page_idx + 1}.jpg"
        out_path = output_dir / out_name
        sheet.save(str(out_path), quality=90)
        written.append(out_path)

    return written


def render_previews(
    plan: EditPlan,
    output_dir: Path,
    width: int = 640,
) -> list[Path]:
    """Render fast reframed JPEG previews + paginated contact sheets using .lrv proxies.

    Animated [PAN] scenes show a side-by-side Start -> End split frame in the contact sheet.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    source_root = Path(plan.source_dir)
    res = plan.resolution or (1920, 1080)
    out_h = _aspect_height(width, res)
    written: list[Path] = []
    sheet_items: list[tuple[int, PlannedScene, np.ndarray]] = []

    for idx, raw_scene in enumerate(plan.scenes, start=1):
        scene = resolve_scene_keyframes(raw_scene, source_root)
        proxy = scene.resolve_proxy_path(source_root)
        media_path = proxy if (proxy is not None and proxy.exists()) else scene.resolve_source_path(source_root)
        if not media_path.exists():
            raise FileNotFoundError(f"Scene '{scene.id}': media not found at {media_path}")

        kf_start = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
        if scene.media_type in ("video_360", "video_flat"):
            frame_start = _extract_video_frame(media_path, scene.start + min(kf_start.t, max(0.0, scene.duration * 0.25)))
        else:
            frame_start = _load_photo_bgr(media_path)

        if scene.media_type in ("video_360", "photo_360"):
            layout = _infer_layout_360(frame_start)
            rendered = project_view(
                frame_start,
                layout=layout,
                view=ViewSpec(name=scene.id, yaw_deg=kf_start.yaw, pitch_deg=kf_start.pitch, fov_deg=kf_start.fov),
                out_w=width,
                out_h=out_h,
            )
            tile_img = rendered
            if scene.media_type == "video_360" and has_animated_keyframes(scene):
                kf_end = scene.keyframes[-1]
                frame_end = _extract_video_frame(media_path, max(scene.start, scene.end - 0.1))
                rendered_end = project_view(
                    frame_end,
                    layout=_infer_layout_360(frame_end),
                    view=ViewSpec(name=f"{scene.id}_end", yaw_deg=kf_end.yaw, pitch_deg=kf_end.pitch, fov_deg=kf_end.fov),
                    out_w=width,
                    out_h=out_h,
                )
                half_w = width // 2
                left = cv2.resize(rendered, (half_w, out_h), interpolation=cv2.INTER_AREA)
                right = cv2.resize(rendered_end, (width - half_w, out_h), interpolation=cv2.INTER_AREA)
                tile_img = np.hstack([left, right])
                cv2.line(tile_img, (half_w, 0), (half_w, out_h), (240, 200, 60), 2)
        else:
            rendered = cv2.resize(frame_start, (width, out_h), interpolation=cv2.INTER_AREA)
            tile_img = rendered

        out_path = output_dir / f"{idx:02d}_{_safe_slug(scene.id)}_preview.jpg"
        cv2.imwrite(str(out_path), rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        written.append(out_path)
        sheet_items.append((idx, scene, tile_img))

    if sheet_items:
        written.extend(_build_contact_sheets(sheet_items, output_dir))

    return written


def render_proxy_rough_cut(
    plan: EditPlan,
    output_path: Path,
    width: int = 854,
    fps: float = 24.0,
    ffmpeg_bin: str = "ffmpeg",
    video_codec: str = "h264_videotoolbox",
) -> Path:
    """Render a fast low-res stitched rough-cut MP4 directly from .lrv proxies (no insta360-rs)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_root = Path(plan.source_dir)
    res = plan.resolution or (1920, 1080)
    out_w = width - (width % 2)
    out_h = _aspect_height(out_w, res)

    resolved_ffmpeg = _resolve_binary(
        ffmpeg_bin,
        fallback_dirs=(Path("/opt/homebrew/bin"), Path("/usr/local/bin")),
    )
    if resolved_ffmpeg is None:
        raise RuntimeError(f"`{ffmpeg_bin}` not found on PATH. Install it with `brew install ffmpeg`.")

    def _pipe_cmd(codec: str) -> list[str]:
        enc = (
            ["-c:v", "h264_videotoolbox", "-b:v", "4M", "-pix_fmt", "yuv420p"]
            if codec == "h264_videotoolbox"
            else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p"]
        )
        return [
            resolved_ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "pipe:0",
            *enc,
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    def _run(codec: str) -> tuple[int, list[str], str]:
        cmd = _pipe_cmd(codec)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for idx, raw_scene in enumerate(plan.scenes, start=1):
                scene = resolve_scene_keyframes(raw_scene, source_root)
                proxy = scene.resolve_proxy_path(source_root)
                media_path = proxy if (proxy is not None and proxy.exists()) else scene.resolve_source_path(source_root)
                if not media_path.exists():
                    raise FileNotFoundError(f"Scene '{scene.id}': media not found at {media_path}")

                n_frames = max(1, int(round(scene.duration * fps)))
                if scene.media_type in ("photo_360", "photo_flat"):
                    frame = _load_photo_bgr(media_path)
                    kf = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
                    rendered = (
                        project_view(
                            frame,
                            layout=_infer_layout_360(frame),
                            view=ViewSpec(name=scene.id, yaw_deg=kf.yaw, pitch_deg=kf.pitch, fov_deg=kf.fov),
                            out_w=out_w,
                            out_h=out_h,
                        )
                        if scene.media_type == "photo_360"
                        else cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    )
                    cv2.putText(
                        rendered,
                        f"#{idx:02d} {scene.id}",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    raw_bytes = rendered.tobytes()
                    for _ in range(n_frames):
                        proc.stdin.write(raw_bytes)
                    continue

                with av.open(str(media_path)) as container:
                    stream = container.streams.video[0]
                    if scene.start > 0 and stream.time_base is not None:
                        pts = int(scene.start / float(stream.time_base))
                        try:
                            container.seek(pts, stream=stream, backward=True)
                        except av.AVError:
                            pass
                    next_target_t = scene.start
                    step = 1.0 / fps
                    emitted = 0
                    for frame in container.decode(stream):
                        ft = float(frame.time) if frame.time is not None else 0.0
                        if ft < next_target_t:
                            continue
                        if ft > scene.end or emitted >= n_frames:
                            break
                        src_bgr = frame.to_ndarray(format="bgr24")
                        rel_t = max(0.0, ft - scene.start)
                        pose = interpolate_camera_pose(scene.keyframes, rel_t)
                        if scene.media_type == "video_360":
                            layout = _infer_layout_360(src_bgr)
                            rendered = (
                                project_equirect_fast(src_bgr, pose.yaw, pose.pitch, pose.fov, out_w, out_h)
                                if layout == "equirectangular"
                                else project_view(
                                    src_bgr,
                                    layout=layout,
                                    view=ViewSpec(name=scene.id, yaw_deg=pose.yaw, pitch_deg=pose.pitch, fov_deg=pose.fov),
                                    out_w=out_w,
                                    out_h=out_h,
                                )
                            )
                        else:
                            rendered = cv2.resize(src_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                        cv2.putText(
                            rendered,
                            f"#{idx:02d} {scene.id}",
                            (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        proc.stdin.write(rendered.tobytes())
                        emitted += 1
                        next_target_t += step
        finally:
            proc.stdin.close()
        err = (proc.stderr.read() or b"").decode("utf-8", errors="replace") if proc.stderr else ""
        return proc.wait(), cmd, err

    rc, cmd, err = _run(video_codec)
    if rc != 0 and video_codec == "h264_videotoolbox":
        rc, cmd, err = _run("libx264")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, stderr=err)
    return output_path


def _resolve_binary(name: str, fallback_dirs: tuple[Path, ...] = ()) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for d in fallback_dirs:
        candidate = d / name
        if candidate.exists() and candidate.is_file():
            return str(candidate)
    return None


@dataclass
class Insta360RsStitcher:
    """Wrapper around `insta360-rs export-video` with interval trimming & caching."""

    binary: str = "insta360-rs"
    stabilization: str = "flow-state"
    rolling_shutter: str = "auto"
    stitching_optimization: str = "dynamic"
    backend: str = "auto"
    audio: str = "copy"
    width: Optional[int] = None
    extra_args: tuple[str, ...] = ()

    def resolve_binary(self) -> Optional[str]:
        return _resolve_binary(
            self.binary,
            fallback_dirs=(Path.home() / ".cargo" / "bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")),
        )

    def build_command(
        self,
        source_insv: Path,
        output_equirect: Path,
        start: Optional[float] = None,
        duration: Optional[float] = None,
        binary_path: Optional[str] = None,
        stabilization: Optional[str] = None,
        rolling_shutter: Optional[str] = None,
    ) -> list[str]:
        stab = stabilization if stabilization is not None else self.stabilization
        rs = rolling_shutter if rolling_shutter is not None else ("off" if stab == "off" else self.rolling_shutter)
        cmd = [
            binary_path or self.binary,
            "export-video",
            "--backend",
            self.backend,
            "--audio",
            self.audio,
            "--stabilization",
            stab,
            "--rolling-shutter",
            rs,
            "--stitching-optimization",
            self.stitching_optimization,
        ]
        if self.width is not None:
            cmd.extend(["--width", str(self.width)])
        if start is not None:
            cmd.extend(["--start", f"{start:.3f}"])
        if duration is not None:
            cmd.extend(["--duration", f"{duration:.3f}"])
        cmd.extend(self.extra_args)
        cmd.extend([str(source_insv), str(output_equirect)])
        return cmd

    def ensure_stitched(
        self,
        source_insv: Path,
        cache_dir: Path,
        start: Optional[float] = None,
        duration: Optional[float] = None,
        dry_run: bool = False,
    ) -> tuple[Path, Optional[list[str]], bool]:
        """Return (stitched_path, cmd, fell_back_to_unstabilized)."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_{start:.2f}_{duration:.2f}" if (start is not None and duration is not None) else ""
        cached = cache_dir / f"{source_insv.stem}{suffix}_equirect.mp4"
        fallback_marker = Path(f"{cached}.unstabilized")
        if cached.exists():
            return cached, None, fallback_marker.exists()
        # Clean up any stale partial file from an interrupted insta360-rs run (avoids os error 17)
        if not dry_run:
            Path(f"{cached}.insta360-rs-part").unlink(missing_ok=True)

        resolved = self.resolve_binary()
        if not dry_run and resolved is None:
            raise RuntimeError(
                f"`{self.binary}` not found on PATH or ~/.cargo/bin. "
                "See README.md for installation instructions "
                f"(or place a pre-stitched equirectangular file at `{cached}`)."
            )

        cmd = self.build_command(
            source_insv,
            cached,
            start=start,
            duration=duration,
            binary_path=resolved or self.binary,
        )
        if dry_run:
            return cached, cmd, False

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err_text = (proc.stderr or "") + "\n" + (proc.stdout or "")
            if self.stabilization != "off" and (
                "no qualified raw IMU profile" in err_text
                or "cannot initialize gravity" in err_text
                or "gravity" in err_text.lower()
            ):
                Path(f"{cached}.insta360-rs-part").unlink(missing_ok=True)
                fallback_cmd = self.build_command(
                    source_insv,
                    cached,
                    start=start,
                    duration=duration,
                    binary_path=resolved or self.binary,
                    stabilization="off",
                    rolling_shutter="off",
                )
                subprocess.run(fallback_cmd, check=True)
                fallback_marker.write_text("1", encoding="utf-8")
                return cached, fallback_cmd, True
            raise subprocess.CalledProcessError(
                proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr
            )
        return cached, cmd, False


def build_ffmpeg_v360_filter(
    kf: CameraKeyframe,
    width: int,
    height: int,
) -> str:
    """Build an FFmpeg `v360` filter string to reframe equirectangular 360 into a flat view."""
    return (
        f"v360=input=e:output=flat:interp=cubic"
        f":w={width}:h={height}"
        f":h_fov={kf.fov:.2f}:yaw={kf.yaw:.2f}:pitch={kf.pitch:.2f}"
    )


def build_ffmpeg_clip_command(
    scene: PlannedScene,
    input_path: Path,
    output_path: Path,
    resolution: tuple[int, int],
    fps: float,
    ffmpeg_bin: str = "ffmpeg",
    pre_trimmed: bool = False,
    video_codec: str = "libx264",
    rotate_180: bool = False,
) -> list[str]:
    """Build an FFmpeg command to export a Google Vids-ready H.264/AAC MP4 clip."""
    width, height = resolution
    kf = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
    encode_args = (
        ["-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p"]
        if video_codec == "h264_videotoolbox"
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
    )

    if scene.media_type == "video_360":
        vf = build_ffmpeg_v360_filter(kf, width, height)
        if rotate_180:
            vf = f"hflip,vflip,{vf}"
        cmd = [ffmpeg_bin, "-y"]
        if not pre_trimmed:
            cmd.extend(["-ss", f"{scene.start:.3f}", "-to", f"{scene.end:.3f}"])
        cmd.extend(
            [
                "-i",
                str(input_path),
                "-vf",
                vf,
                "-r",
                f"{fps:.3f}",
                *encode_args,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        return cmd

    if scene.media_type == "video_flat":
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
        )
        return [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{scene.start:.3f}",
            "-to",
            f"{scene.end:.3f}",
            "-i",
            str(input_path),
            "-vf",
            vf,
            "-r",
            f"{fps:.3f}",
            *encode_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    # photo_360 or photo_flat -> encode a timed still video clip with silent stereo audio for seamless stitching
    vf = (
        build_ffmpeg_v360_filter(kf, width, height)
        if scene.media_type == "photo_360"
        else (
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
        )
    )
    return [
        ffmpeg_bin,
        "-y",
        "-loop",
        "1",
        "-t",
        f"{scene.duration:.3f}",
        "-i",
        str(input_path),
        "-f",
        "lavfi",
        "-t",
        f"{scene.duration:.3f}",
        "-i",
        "anullsrc=r=48000:cl=stereo",
        "-vf",
        vf,
        "-r",
        f"{fps:.3f}",
        *encode_args,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def _export_animated_360_clip(
    scene: PlannedScene,
    equirect_path: Path,
    output_path: Path,
    resolution: tuple[int, int],
    fps: float,
    ffmpeg_bin: str,
    video_codec: str = "h264_videotoolbox",
    pre_trimmed: bool = True,
    rotate_180: bool = False,
) -> list[str]:
    """Render smooth animated yaw/pitch/fov keyframe pans from an equirectangular MP4."""
    width, height = resolution

    def _pipe_cmd(codec: str) -> list[str]:
        enc = (
            ["-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p"]
            if codec == "h264_videotoolbox"
            else ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "pipe:0",
        ]
        if not pre_trimmed:
            cmd.extend(["-ss", f"{scene.start:.3f}", "-to", f"{scene.end:.3f}"])
        cmd.extend(
            [
                "-i",
                str(equirect_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                *enc,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        return cmd

    def _run_with_codec(codec: str) -> tuple[int, list[str], str]:
        cmd = _pipe_cmd(codec)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            with av.open(str(equirect_path)) as container:
                stream = container.streams.video[0]
                if not pre_trimmed and scene.start > 0 and stream.time_base is not None:
                    pts = int(scene.start / float(stream.time_base))
                    try:
                        container.seek(pts, stream=stream, backward=True)
                    except av.AVError:
                        pass
                base_t: Optional[float] = None
                for frame in container.decode(stream):
                    ft = float(frame.time) if frame.time is not None else 0.0
                    if not pre_trimmed:
                        if ft < scene.start:
                            continue
                        if ft > scene.end:
                            break
                        rel_t = ft - scene.start
                    else:
                        if base_t is None:
                            base_t = ft
                        rel_t = ft - base_t
                    pose = interpolate_camera_pose(scene.keyframes, rel_t)
                    src_bgr = frame.to_ndarray(format="bgr24")
                    if rotate_180:
                        src_bgr = cv2.rotate(src_bgr, cv2.ROTATE_180)
                    out_bgr = project_equirect_fast(
                        src_bgr,
                        yaw_deg=pose.yaw,
                        pitch_deg=pose.pitch,
                        fov_deg=pose.fov,
                        out_w=width,
                        out_h=height,
                    )
                    proc.stdin.write(out_bgr.tobytes())
        finally:
            proc.stdin.close()
        stderr_out = (proc.stderr.read() or b"").decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        return rc, cmd, stderr_out

    rc, cmd, err = _run_with_codec(video_codec)
    if rc != 0 and video_codec == "h264_videotoolbox":
        rc, cmd, err = _run_with_codec("libx264")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, stderr=err)
    return cmd


def render_google_vids_storyboard(plan: EditPlan, exported_files: list[str]) -> str:
    """Generate a copy-paste Markdown storyboard for assembling the project in Google Vids."""
    lines = [
        f"# Google Vids Storyboard: {plan.project_name}",
        "",
        f"- **Aspect Ratio:** {plan.aspect_ratio} ({plan.resolution[0]}x{plan.resolution[1]})"
        if plan.resolution
        else f"- **Aspect Ratio:** {plan.aspect_ratio}",
        f"- **Total Duration:** {plan.total_duration:.1f}s ({len(plan.scenes)} scenes)",
    ]
    if plan.music_mood:
        lines.append(f"- **Suggested Music Mood:** {plan.music_mood}")
    if plan.prompt:
        lines.append(f"- **Creative Brief:** {plan.prompt}")

    lines.extend(
        [
            "",
            "## Import Checklist",
            "1. Upload this folder to Google Drive (or import clips directly into Google Vids).",
            "2. Drag the numbered `.mp4` clips onto the Google Vids timeline in order (`01_...` through the last clip).",
            "3. Paste any scene titles, captions, or voiceover scripts from the table below.",
            "",
            "## Scenes",
            "",
            "| # | File | Duration | Transition | Title | Caption / Voiceover |",
            "|---:|---|---:|---|---|---|",
        ]
    )

    for idx, (scene, filename) in enumerate(zip(plan.scenes, exported_files), start=1):
        text_parts = []
        if scene.caption:
            text_parts.append(f"**Caption:** {scene.caption}")
        if scene.narration:
            text_parts.append(f"**VO:** {scene.narration}")
        voice_col = " / ".join(text_parts) if text_parts else (scene.notes or "—")
        lines.append(
            f"| {idx} | `{filename}` | {scene.duration:.1f}s | {scene.transition} | "
            f"{scene.title or '—'} | {voice_col} |"
        )

    lines.append("")
    return "\n".join(lines)


@dataclass
class ExportResult:
    output_dir: Path
    clip_paths: list[Path]
    manifest_path: Path
    storyboard_path: Path
    commands: list[list[str]]
    stitched_path: Optional[Path] = None


def _probe_video_duration(video_path: Path, fallback: float) -> float:
    """Return actual video stream duration in seconds via PyAV, or *fallback* if unreadable."""
    if not video_path.exists():
        return fallback
    try:
        with av.open(str(video_path)) as container:
            vstream = container.streams.video[0]
            if vstream.duration is not None and vstream.time_base is not None:
                return max(0.1, float(vstream.duration * vstream.time_base))
            if container.duration is not None:
                return max(0.1, float(container.duration) / av.time_base)
    except Exception:
        pass
    return fallback


def build_ffmpeg_xfade_command(
    clip_paths: list[Path],
    scenes: list[PlannedScene],
    output_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    video_codec: str = "h264_videotoolbox",
    transition_sec: float = 0.5,
    fps: float = 30.0,
) -> list[str]:
    """Build an FFmpeg xfade + acrossfade filtergraph command using exact probed clip durations."""
    cmd = [ffmpeg_bin, "-y"]
    for p in clip_paths:
        cmd.extend(["-i", str(p)])

    actual_durs = [_probe_video_duration(p, sc.duration) for p, sc in zip(clip_paths, scenes)]

    v_filters: list[str] = []
    a_filters: list[str] = []
    # Normalize fps, pixel format, and timebase/pts per clip so xfade never stalls or drifts
    for i in range(len(clip_paths)):
        v_filters.append(f"[{i}:v]fps={fps:.3f},format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[v{i}]")
        a_filters.append(f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]")

    cur_v = "v0"
    cur_a = "a0"
    running_dur = actual_durs[0]
    for i in range(1, len(clip_paths)):
        t_mode = scenes[i].transition
        if t_mode == "cut":
            xfade_name = "fade"
            dur = 0.04
        else:
            xfade_name = "fadeblack" if t_mode == "fade_black" else "fade"
            dur = min(transition_sec, max(0.1, actual_durs[i - 1] * 0.25), max(0.1, actual_durs[i] * 0.25))
        # Ensure offset is strictly within running_dur so xfade always fires cleanly
        offset = max(0.0, running_dur - dur - 0.02)
        next_v = f"xv{i}"
        next_a = f"xa{i}"
        v_filters.append(f"[{cur_v}][v{i}]xfade=transition={xfade_name}:duration={dur:.3f}:offset={offset:.3f}[{next_v}]")
        a_filters.append(f"[{cur_a}][a{i}]acrossfade=d={dur:.3f}[{next_a}]")
        cur_v = next_v
        cur_a = next_a
        running_dur = offset + actual_durs[i]

    a_filters.append(f"[{cur_a}]loudnorm=I=-16:TP=-1.5:LRA=11[aout]")
    filter_complex = ";".join(v_filters + a_filters)
    enc = (
        ["-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p"]
        if video_codec == "h264_videotoolbox"
        else ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
    )
    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            f"[{cur_v}]",
            "-map",
            "[aout]",
            *enc,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return cmd
def build_ffmpeg_concat_command(
    concat_list_path: Path,
    output_path: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build an FFmpeg concat command to stitch exported clips into one final MP4."""
    return [
        ffmpeg_bin,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def export_google_vids_bundle(
    plan: EditPlan,
    output_dir: Path,
    stitcher: Optional[Insta360RsStitcher] = None,
    ffmpeg_bin: str = "ffmpeg",
    video_codec: str = "h264_videotoolbox",
    cache_dir: Optional[Path] = None,
    stitch_final: bool = False,
    skip_existing: bool = True,
    workers: int = 2,
    dry_run: bool = False,
) -> ExportResult:
    """Export all planned scenes to numbered Google Vids-ready MP4s + manifest + storyboard."""
    output_dir.mkdir(parents=True, exist_ok=True)
    source_root = Path(plan.source_dir)
    stitch_cache = cache_dir or (output_dir / ".stitch_cache")
    stitch_cache.mkdir(parents=True, exist_ok=True)
    stitcher = stitcher or Insta360RsStitcher()
    res = plan.resolution or (1920, 1080)

    resolved_ffmpeg = _resolve_binary(
        ffmpeg_bin,
        fallback_dirs=(Path("/opt/homebrew/bin"), Path("/usr/local/bin")),
    )
    if not dry_run and resolved_ffmpeg is None:
        raise RuntimeError(
            f"`{ffmpeg_bin}` not found on PATH. Install it with `brew install ffmpeg`."
        )
    ffmpeg_exe = resolved_ffmpeg or ffmpeg_bin

    def _export_one(idx: int, raw_scene: PlannedScene) -> tuple[Path, str, dict, list[list[str]]]:
        scene = resolve_scene_keyframes(raw_scene, source_root)
        src = scene.resolve_source_path(source_root)
        if not dry_run and not src.exists():
            raise FileNotFoundError(f"Scene '{scene.id}': source file not found: {src}")

        out_name = f"{idx:02d}_{_safe_slug(scene.id)}.mp4"
        out_path = output_dir / out_name
        scene_cmds: list[list[str]] = []

        if skip_existing and not dry_run and out_path.exists() and out_path.stat().st_size > 0:
            return (
                out_path,
                out_name,
                {
                    "index": idx,
                    "id": scene.id,
                    "output_file": out_name,
                    "source_file": scene.source_file,
                    "media_type": scene.media_type,
                    "start": scene.start,
                    "end": scene.end,
                    "duration": round(scene.duration, 2),
                    "title": scene.title,
                    "caption": scene.caption,
                    "narration": scene.narration,
                    "transition": scene.transition,
                    "skipped_existing": True,
                },
                scene_cmds,
            )

        ffmpeg_input = src
        pre_trimmed = False
        rotate_180 = False
        effective_scene = scene
        if scene.media_type == "video_360" and src.suffix.lower() == ".insv":
            stitched_path, stitch_cmd, used_fallback = stitcher.ensure_stitched(
                src,
                stitch_cache,
                start=scene.start,
                duration=scene.duration,
                dry_run=dry_run,
            )
            if stitch_cmd is not None:
                scene_cmds.append(stitch_cmd)
            ffmpeg_input = stitched_path
            pre_trimmed = True
            rotate_180 = used_fallback
        elif scene.media_type == "photo_360" and not dry_run:
            kf = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
            frame = _load_photo_bgr(src)
            dewarped = project_view(
                frame,
                layout=_infer_layout_360(frame),
                view=ViewSpec(name=scene.id, yaw_deg=kf.yaw, pitch_deg=kf.pitch, fov_deg=kf.fov),
                out_w=res[0],
                out_h=res[1],
            )
            dewarped_png = stitch_cache / f"{idx:02d}_{_safe_slug(scene.id)}_dewarped.png"
            cv2.imwrite(str(dewarped_png), dewarped)
            ffmpeg_input = dewarped_png
            effective_scene = scene.model_copy(update={"media_type": "photo_flat"})

        if effective_scene.media_type == "video_360" and has_animated_keyframes(effective_scene) and not dry_run:
            anim_cmd = _export_animated_360_clip(
                scene=effective_scene,
                equirect_path=ffmpeg_input,
                output_path=out_path,
                resolution=res,
                fps=plan.fps,
                ffmpeg_bin=ffmpeg_exe,
                video_codec=video_codec,
                pre_trimmed=pre_trimmed,
                rotate_180=rotate_180,
            )
            scene_cmds.append(anim_cmd)
        else:
            ff_cmd = build_ffmpeg_clip_command(
                scene=effective_scene,
                input_path=ffmpeg_input,
                output_path=out_path,
                resolution=res,
                fps=plan.fps,
                ffmpeg_bin=ffmpeg_exe,
                pre_trimmed=pre_trimmed,
                video_codec=video_codec,
                rotate_180=rotate_180,
            )
            scene_cmds.append(ff_cmd)
            if not dry_run:
                proc = subprocess.run(ff_cmd, capture_output=True, text=True)
                if proc.returncode != 0 and video_codec == "h264_videotoolbox":
                    ff_cmd = build_ffmpeg_clip_command(
                        scene=effective_scene,
                        input_path=ffmpeg_input,
                        output_path=out_path,
                        resolution=res,
                        fps=plan.fps,
                        ffmpeg_bin=ffmpeg_exe,
                        pre_trimmed=pre_trimmed,
                        video_codec="libx264",
                        rotate_180=rotate_180,
                    )
                    scene_cmds[-1] = ff_cmd
                    subprocess.run(ff_cmd, check=True)
                elif proc.returncode != 0:
                    raise subprocess.CalledProcessError(
                        proc.returncode, ff_cmd, output=proc.stdout, stderr=proc.stderr
                    )

        return (
            out_path,
            out_name,
            {
                "index": idx,
                "id": scene.id,
                "output_file": out_name,
                "source_file": scene.source_file,
                "media_type": scene.media_type,
                "start": scene.start,
                "end": scene.end,
                "duration": round(scene.duration, 2),
                "title": scene.title,
                "caption": scene.caption,
                "narration": scene.narration,
                "transition": scene.transition,
            },
            scene_cmds,
        )

    indexed_scenes = list(enumerate(plan.scenes, start=1))
    if dry_run or workers <= 1 or len(indexed_scenes) <= 1:
        per_scene_results = [_export_one(idx, sc) for idx, sc in indexed_scenes]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_export_one, idx, sc) for idx, sc in indexed_scenes]
            per_scene_results = [f.result() for f in futures]

    clip_paths: list[Path] = []
    exported_names: list[str] = []
    manifest_scenes: list[dict] = []
    commands: list[list[str]] = []
    for out_path, out_name, meta, scene_cmds in per_scene_results:
        clip_paths.append(out_path)
        exported_names.append(out_name)
        manifest_scenes.append(meta)
        commands.extend(scene_cmds)

    stitched_path: Optional[Path] = None
    if stitch_final and clip_paths:
        stitched_path = output_dir / f"{_safe_slug(plan.project_name)}_stitched.mp4"
        uses_xfade = len(clip_paths) > 1 and any(
            sc.transition in ("crossfade", "fade_black") for sc in plan.scenes[1:]
        )
        if uses_xfade:
            stitch_cmd = build_ffmpeg_xfade_command(
                clip_paths=clip_paths,
                scenes=plan.scenes,
                output_path=stitched_path,
                ffmpeg_bin=ffmpeg_exe,
                video_codec=video_codec,
            )
            commands.append(stitch_cmd)
            if not dry_run:
                proc = subprocess.run(stitch_cmd, capture_output=True, text=True)
                if proc.returncode != 0 and video_codec == "h264_videotoolbox":
                    stitch_cmd = build_ffmpeg_xfade_command(
                        clip_paths=clip_paths,
                        scenes=plan.scenes,
                        output_path=stitched_path,
                        ffmpeg_bin=ffmpeg_exe,
                        video_codec="libx264",
                    )
                    commands[-1] = stitch_cmd
                    subprocess.run(stitch_cmd, check=True)
                elif proc.returncode != 0:
                    raise subprocess.CalledProcessError(
                        proc.returncode, stitch_cmd, output=proc.stdout, stderr=proc.stderr
                    )
        else:
            concat_list = output_dir / "concat.txt"
            concat_lines = [f"file '{p.name}'" for p in clip_paths]
            concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
            concat_cmd = build_ffmpeg_concat_command(concat_list, stitched_path, ffmpeg_bin=ffmpeg_exe)
            commands.append(concat_cmd)
            if not dry_run:
                subprocess.run(concat_cmd, check=True)

    manifest_path = output_dir / "manifest.json"
    manifest_payload = {
        "project_name": plan.project_name,
        "aspect_ratio": plan.aspect_ratio,
        "resolution": list(res),
        "fps": plan.fps,
        "total_duration": plan.total_duration,
        "music_mood": plan.music_mood,
        "stitched_file": stitched_path.name if stitched_path else None,
        "scenes": manifest_scenes,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    storyboard_path = output_dir / "google_vids_storyboard.md"
    storyboard_path.write_text(render_google_vids_storyboard(plan, exported_names), encoding="utf-8")

    return ExportResult(
        output_dir=output_dir,
        clip_paths=clip_paths,
        manifest_path=manifest_path,
        storyboard_path=storyboard_path,
        commands=commands,
        stitched_path=stitched_path,
    )
