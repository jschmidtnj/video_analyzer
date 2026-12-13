"""360-degree reframing, headroom bias, keyframe tracking/interpolation, and export hints."""

from __future__ import annotations

import contextlib
import json
import math
import threading
from pathlib import Path

import av
import cv2
import numpy as np

from video_analyzer.projection import Layout360, ViewSpec, _build_remap_tables, bbox_to_spherical, project_view
from video_analyzer.schemas import ExportHints
from video_director.schemas import CameraKeyframe, PlannedScene

_YOLO_TRACKER = None
_YOLO_TRACKER_LOCK = threading.Lock()


def _get_yolo_tracker():
    global _YOLO_TRACKER
    with _YOLO_TRACKER_LOCK:
        if _YOLO_TRACKER is None:
            from video_analyzer.detectors import YoloDetector

            _YOLO_TRACKER = YoloDetector(model_name="yolo11n.pt", conf=0.35)
        return _YOLO_TRACKER


def format_duration(sec: float) -> str:
    """Format seconds into a compact human string (e.g. '45s', '3m12s', '1h02m05s')."""
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def seek_video_stream(container, stream, timestamp_sec: float) -> None:
    """Best-effort backward keyframe seek on a PyAV video stream."""
    if timestamp_sec > 0 and stream.time_base is not None:
        pts = int(timestamp_sec / float(stream.time_base))
        with contextlib.suppress(av.FFmpegError):
            container.seek(pts, stream=stream, backward=True)


def find_proxy_for_media(media_path: Path) -> Path | None:
    """Find a sibling `.lrv` proxy for an Insta360 `.insv` file if present."""
    if media_path.suffix.lower() != ".insv":
        return None
    stem_rest = media_path.stem[4:] if media_path.stem.startswith("VID_") else media_path.stem
    for cand in (
        media_path.with_name(f"LRV_{stem_rest}.lrv"),
        media_path.with_suffix(".lrv"),
    ):
        if cand.exists():
            return cand
    parts = media_path.stem.split("_")
    if len(parts) >= 4:
        matches = sorted(media_path.parent.glob(f"LRV_{parts[1]}_{parts[2]}_*_{parts[-1]}.lrv"))
        if matches:
            return matches[0]
    return None


def infer_layout_360(frame: np.ndarray) -> Layout360:
    """Infer whether a 360 frame is dual-fisheye side-by-side or equirectangular."""
    h, w = frame.shape[:2]
    return "dual_fisheye_sbs" if w >= h else "equirectangular"


def load_export_hints(scene: PlannedScene, source_root: Path) -> ExportHints:
    """Load clip-level (and overlapping segment-level) ExportHints from *_analysis.json if present."""
    src = scene.resolve_source_path(source_root)
    analysis_path = src.with_name(f"{src.stem}_analysis.json")
    if not analysis_path.exists():
        return ExportHints()
    try:
        raw = json.loads(analysis_path.read_text(encoding="utf-8"))
    except Exception:
        return ExportHints()

    hints = ExportHints.model_validate(raw["export_hints"]) if raw.get("export_hints") else ExportHints()
    for seg in raw.get("segments") or []:
        if seg.get("export_hints") and seg.get("end", 0.0) > scene.start and seg.get("start", 0.0) < scene.end:
            seg_h = ExportHints.model_validate(seg["export_hints"])
            hints = ExportHints(
                stabilization=seg_h.stabilization or hints.stabilization,
                roll_deg=seg_h.roll_deg if abs(seg_h.roll_deg) > 1e-3 else hints.roll_deg,
                rotate_180=seg_h.rotate_180 or hints.rotate_180,
                reason=seg_h.reason or hints.reason,
            )
            break
    return hints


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
    obj_height_deg: float | None,
    label: str,
) -> tuple[float, float]:
    """Lift pitch and widen FOV for close-up people so heads are not cropped."""
    if label.lower() != "person" or obj_height_deg is None or obj_height_deg < 45.0:
        return pitch, fov
    pitch_boost = min(12.0, (obj_height_deg - 35.0) * 0.25)
    new_pitch = max(-90.0, min(90.0, pitch + pitch_boost))
    new_fov = max(fov, min(104.0, obj_height_deg * 1.35))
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

    # Score each individual DetectedObject instance so we lock onto ONE subject
    # rather than jumping between multiple people in the same segment.
    candidates: list[tuple[tuple[int, int, float, float], list[tuple[float, float, float, float]]]] = []

    for seg in raw.get("segments") or []:
        if seg.get("end", 0.0) < scene.start or seg.get("start", 0.0) > scene.end:
            continue
        for obj in seg.get("objects") or []:
            if str(obj.get("label", "")).strip().lower() != target_label:
                continue
            obj_samples: list[tuple[float, float, float, float]] = []
            overlap_dur = 0.0
            heights: list[float] = []
            for pos in obj.get("positions") or []:
                p_start = float(pos.get("start", 0.0))
                p_end = float(pos.get("end", p_start))
                if p_end < scene.start or p_start > scene.end:
                    continue
                if pos.get("yaw") is None or pos.get("pitch") is None:
                    continue
                clamped_s = max(scene.start, p_start)
                clamped_e = min(scene.end, p_end)
                overlap_dur += max(0.25, clamped_e - clamped_s)
                mid_t = 0.5 * (clamped_s + clamped_e) - scene.start
                h_val = float(pos["h"]) if pos.get("h") is not None else None
                if h_val is not None:
                    heights.append(h_val)
                pitch, fov = apply_headroom_bias(float(pos["pitch"]), base_fov, h_val, target_label)
                obj_samples.append((mid_t, float(pos["yaw"]), pitch, fov))
            if obj_samples:
                is_primary = 1 if obj.get("prominence") == "primary" else 0
                facing = 1 if obj.get("facing_camera") else 0
                avg_h = (sum(heights) / len(heights)) if heights else 0.0
                score = (is_primary, facing, overlap_dur, avg_h)
                candidates.append((score, obj_samples))

    if not candidates:
        return scene.keyframes

    candidates.sort(key=lambda item: item[0], reverse=True)
    return _smooth_and_rate_limit_keyframes(candidates[0][1])


def _smooth_and_rate_limit_keyframes(samples: list[tuple[float, float, float, float]]) -> list[CameraKeyframe]:
    """Apply 3-point moving average, small-motion deadzone, and angular-velocity rate limiting."""
    if not samples:
        return []
    samples = sorted(samples, key=lambda x: x[0])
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

    if len(smoothed) <= 1:
        return smoothed

    # Deadzone: if total motion across the clip is small jitter, lock steady.
    ref = smoothed[0]
    max_dyaw = max(abs(((k.yaw - ref.yaw + 180.0) % 360.0) - 180.0) for k in smoothed[1:])
    max_dpitch = max(abs(k.pitch - ref.pitch) for k in smoothed[1:])
    if max_dyaw <= 8.0 and max_dpitch <= 6.0:
        sin_y = sum(math.sin(math.radians(k.yaw)) for k in smoothed) / len(smoothed)
        cos_y = sum(math.cos(math.radians(k.yaw)) for k in smoothed) / len(smoothed)
        mean_yaw = round(math.degrees(math.atan2(sin_y, cos_y)), 2)
        mean_pitch = round(sum(k.pitch for k in smoothed) / len(smoothed), 2)
        mean_fov = round(sum(k.fov for k in smoothed) / len(smoothed), 2)
        return [CameraKeyframe(t=0.0, yaw=mean_yaw, pitch=mean_pitch, fov=mean_fov)]

    # Rate-limit angular velocity so tracking glides smoothly instead of chasing box jumps.
    max_yaw_rate = 18.0  # deg/sec
    max_pitch_rate = 10.0  # deg/sec
    glided: list[CameraKeyframe] = [smoothed[0]]
    for k in smoothed[1:]:
        prev = glided[-1]
        dt = max(0.3, k.t - prev.t)
        dyaw = ((k.yaw - prev.yaw + 180.0) % 360.0) - 180.0
        clamped_dyaw = max(-max_yaw_rate * dt, min(max_yaw_rate * dt, dyaw))
        new_yaw = round(((prev.yaw + clamped_dyaw + 180.0) % 360.0) - 180.0, 2)
        dpitch = k.pitch - prev.pitch
        clamped_dpitch = max(-max_pitch_rate * dt, min(max_pitch_rate * dt, dpitch))
        new_pitch = round(max(-90.0, min(90.0, prev.pitch + clamped_dpitch)), 2)
        glided.append(CameraKeyframe(t=k.t, yaw=new_yaw, pitch=new_pitch, fov=k.fov))

    return glided


def refine_tracking_keyframes_with_yolo(
    scene: PlannedScene,
    source_root: Path,
    seed_keyframes: list[CameraKeyframe],
    base_fov: float = 95.0,
    sample_fps: float = 3.0,
) -> list[CameraKeyframe]:
    """Refine `track_object` keyframes using fast 3-fps local YOLO on the trimmed clip proxy.

    Falls back to *seed_keyframes* cleanly if media is unreadable or too few detections match.
    """
    if not scene.track_object or scene.media_type != "video_360":
        return seed_keyframes
    proxy = scene.resolve_proxy_path(source_root)
    src_path = scene.resolve_source_path(source_root)
    if proxy is None or not proxy.exists():
        proxy = find_proxy_for_media(src_path)
    media_path = proxy if (proxy is not None and proxy.exists()) else src_path
    if not media_path.exists() or media_path.stat().st_size < 1024:
        return seed_keyframes

    try:
        detector = _get_yolo_tracker()
        target_label = scene.track_object.strip().lower()
        cur_pose = seed_keyframes[0] if seed_keyframes else CameraKeyframe(t=0.0, yaw=0.0, pitch=0.0, fov=base_fov)
        cur_yaw, cur_pitch = cur_pose.yaw, cur_pose.pitch
        tracked: list[tuple[float, float, float, float]] = []
        step = 1.0 / max(1.0, sample_fps)
        next_t = scene.start
        view_w, view_h, view_fov = 320, 180, 110.0

        with av.open(str(media_path)) as container:
            stream = container.streams.video[0]
            seek_video_stream(container, stream, scene.start)

            for frame in container.decode(stream):
                ft = float(frame.time) if frame.time is not None else 0.0
                if ft < next_t:
                    continue
                if ft > scene.end:
                    break
                next_t = ft + step
                src_bgr = frame.to_ndarray(format="bgr24")
                layout = infer_layout_360(src_bgr)
                view = ViewSpec(name="track", yaw_deg=cur_yaw, pitch_deg=cur_pitch, fov_deg=view_fov)
                crop_bgr = project_view(src_bgr, layout=layout, view=view, out_w=view_w, out_h=view_h)
                crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                dets = detector.detect_flat(crop_rgb)
                best = None
                best_dist = 999.0
                for d in dets:
                    if d.label.strip().lower() != target_label or d.box_2d is None:
                        continue
                    x1, y1, x2, y2 = d.box_2d
                    sy, sp, _sw, sh = bbox_to_spherical(
                        x1 * view_w, y1 * view_h, x2 * view_w, y2 * view_h, view_w, view_h, view
                    )
                    dy = abs(((sy - cur_yaw + 180.0) % 360.0) - 180.0)
                    dp = abs(sp - cur_pitch)
                    dist = math.hypot(dy, dp)
                    if dist < 40.0 and dist < best_dist:
                        best_dist = dist
                        best = (sy, sp, sh)
                if best is not None:
                    sy, sp, sh = best
                    adj_pitch, adj_fov = apply_headroom_bias(sp, base_fov, sh, target_label)
                    cur_yaw, cur_pitch = sy, adj_pitch
                    tracked.append((round(ft - scene.start, 2), sy, adj_pitch, adj_fov))

        if len(tracked) >= 3:
            return _smooth_and_rate_limit_keyframes(tracked)
    except Exception:
        return seed_keyframes
    return seed_keyframes


def resolve_scene_keyframes(scene: PlannedScene, source_root: Path) -> PlannedScene:
    """Return a copy of *scene* with `track_object` resolved into concrete keyframes if set."""
    if not scene.track_object:
        return scene
    base_fov = scene.keyframes[0].fov if scene.keyframes else 95.0
    resolved = synthesize_tracking_keyframes(scene, source_root, base_fov=base_fov)
    resolved = refine_tracking_keyframes_with_yolo(scene, source_root, resolved, base_fov=base_fov)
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
            u = 0.5 - 0.5 * math.cos(math.pi * frac)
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
        abs(k.yaw - first.yaw) > 0.25 or abs(k.pitch - first.pitch) > 0.25 or abs(k.fov - first.fov) > 0.25
        for k in scene.keyframes[1:]
    )
