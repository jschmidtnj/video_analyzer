"""360-degree reframing, headroom bias, keyframe tracking/interpolation, and export hints."""

from __future__ import annotations

import contextlib
import json
import math
import re
import threading
from dataclasses import dataclass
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


def shift_equirect_yaw(
    src_frame: np.ndarray,
    yaw_deg: float,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Resize and recenter an equirectangular frame horizontally so *yaw_deg* sits at center (yaw=0°).

    Uses an exact sub-pixel circular horizontal wrap with zero vertical resampling distortion,
    preserving FlowState's gravity-leveled horizon across the ±180° seam.
    """
    src_h, src_w = src_frame.shape[:2]
    if src_w != out_w or src_h != out_h:
        interp = cv2.INTER_AREA if (out_w < src_w or out_h < src_h) else cv2.INTER_LINEAR
        frame = cv2.resize(src_frame, (out_w, out_h), interpolation=interp)
    else:
        frame = src_frame

    norm_yaw = yaw_deg % 360.0
    if norm_yaw < 1e-4 or (360.0 - norm_yaw) < 1e-4:
        return frame

    shift_px = (norm_yaw / 360.0) * out_w
    k = int(math.floor(shift_px)) % out_w
    frac = shift_px - math.floor(shift_px)
    shifted_a = np.roll(frame, -k, axis=1)
    if frac < 1e-4:
        return np.ascontiguousarray(shifted_a)
    shifted_b = np.roll(frame, -(k + 1), axis=1)
    return cv2.addWeighted(shifted_a, 1.0 - frac, shifted_b, frac, 0.0)


def dual_fisheye_to_equirect(
    src_frame: np.ndarray,
    out_w: int,
    out_h: int,
    yaw_deg: float = 0.0,
    lens_fov_deg: float = 195.0,
) -> np.ndarray:
    """Convert a dual-fisheye side-by-side 360° image into a 2:1 equirectangular image centered on *yaw_deg*."""
    src_h, src_w = src_frame.shape[:2]
    u = np.arange(out_w, dtype=np.float32)
    v = np.arange(out_h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    lon = ((uu / max(1, out_w - 1)) - 0.5) * (2.0 * np.pi) + np.deg2rad(yaw_deg)
    lat = (0.5 - (vv / max(1, out_h - 1))) * np.pi

    cos_lat = np.cos(lat)
    wx = cos_lat * np.sin(lon)
    wy = np.sin(lat)
    wz = cos_lat * np.cos(lon)

    half_w = src_w * 0.5
    radius = min(half_w * 0.5, src_h * 0.5) * 0.98
    lens_half_rad = np.deg2rad(lens_fov_deg * 0.5)

    front_mask = wz >= 0.0

    theta_f = np.arccos(np.clip(wz, -1.0, 1.0))
    phi_f = np.arctan2(-wy, wx)
    r_f = (theta_f / lens_half_rad) * radius
    fx = (half_w * 0.5) + r_f * np.cos(phi_f)
    fy = (src_h * 0.5) + r_f * np.sin(phi_f)

    theta_b = np.arccos(np.clip(-wz, -1.0, 1.0))
    phi_b = np.arctan2(-wy, -wx)
    r_b = (theta_b / lens_half_rad) * radius
    bx = (half_w * 1.5) + r_b * np.cos(phi_b)
    by = (src_h * 0.5) + r_b * np.sin(phi_b)

    map_x = np.where(front_mask, fx, bx).astype(np.float32)
    map_y = np.where(front_mask, fy, by).astype(np.float32)
    return cv2.remap(src_frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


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


def _wrap_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def _smooth_and_rate_limit_keyframes(samples: list[tuple[float, float, float, float]]) -> list[CameraKeyframe]:
    """Fit a jitter-free 1, 2, or 3-keyframe smooth trajectory from noisy tracking samples."""
    if not samples:
        return []
    samples = sorted(samples, key=lambda x: x[0])
    if len(samples) == 1:
        t0, y0, p0, f0 = samples[0]
        return [CameraKeyframe(t=round(t0, 2), yaw=round(_wrap_deg(y0), 2), pitch=round(p0, 2), fov=round(f0, 2))]

    ts = np.array([s[0] for s in samples], dtype=np.float64)
    yaws_u = np.rad2deg(np.unwrap(np.deg2rad([s[1] for s in samples])))
    pitches = np.array([s[2] for s in samples], dtype=np.float64)
    fovs = np.array([s[3] for s in samples], dtype=np.float64)

    # Deadzone: if total motion across the clip is small jitter, lock steady.
    if float(np.ptp(yaws_u)) <= 8.0 and float(np.ptp(pitches)) <= 6.0:
        return [
            CameraKeyframe(
                t=0.0,
                yaw=round(_wrap_deg(float(np.mean(yaws_u))), 2),
                pitch=round(float(np.mean(pitches)), 2),
                fov=round(float(np.mean(fovs)), 2),
            )
        ]

    t_start, t_end = float(ts[0]), float(ts[-1])
    span = max(0.5, t_end - t_start)

    # Least-squares linear trend eliminates frame-to-frame left/right YOLO oscillation.
    y_slope, y_int = np.polyfit(ts, yaws_u, 1)
    p_slope, p_int = np.polyfit(ts, pitches, 1)
    f_slope, f_int = np.polyfit(ts, fovs, 1)

    # Rate-limit total pan speed so tracking glides cinematically.
    y_slope = float(np.clip(y_slope, -14.0, 14.0))
    p_slope = float(np.clip(p_slope, -8.0, 8.0))
    t_mid = 0.5 * (t_start + t_end)
    y_center = float(np.mean(yaws_u))
    p_center = float(np.mean(pitches))
    f_center = float(np.mean(fovs))

    y0 = y_center + y_slope * (t_start - t_mid)
    y1 = y_center + y_slope * (t_end - t_mid)
    p0 = float(np.clip(p_center + p_slope * (t_start - t_mid), -90.0, 90.0))
    p1 = float(np.clip(p_center + p_slope * (t_end - t_mid), -90.0, 90.0))
    f0 = float(np.clip(f_center + f_slope * (t_start - t_mid), 30.0, 104.0))
    f1 = float(np.clip(f_center + f_slope * (t_end - t_mid), 30.0, 104.0))

    # Only add a midpoint keyframe if the subject genuinely curves (>15 deg yaw or >10 deg pitch).
    mid_mask = (ts >= t_start + 0.3 * span) & (ts <= t_end - 0.3 * span)
    if np.any(mid_mask):
        mid_y = float(np.median(yaws_u[mid_mask]))
        mid_p = float(np.median(pitches[mid_mask]))
        mid_f = float(np.clip(float(np.median(fovs[mid_mask])), 30.0, 104.0))
        lin_mid_y = y_center
        lin_mid_p = p_center
        if abs(mid_y - lin_mid_y) > 15.0 or abs(mid_p - lin_mid_p) > 10.0:
            return [
                CameraKeyframe(t=round(t_start, 2), yaw=round(_wrap_deg(y0), 2), pitch=round(p0, 2), fov=round(f0, 2)),
                CameraKeyframe(
                    t=round(t_mid, 2),
                    yaw=round(_wrap_deg(mid_y), 2),
                    pitch=round(float(np.clip(mid_p, -90.0, 90.0)), 2),
                    fov=round(mid_f, 2),
                ),
                CameraKeyframe(t=round(t_end, 2), yaw=round(_wrap_deg(y1), 2), pitch=round(p1, 2), fov=round(f1, 2)),
            ]

    return [
        CameraKeyframe(t=round(t_start, 2), yaw=round(_wrap_deg(y0), 2), pitch=round(p0, 2), fov=round(f0, 2)),
        CameraKeyframe(t=round(t_end, 2), yaw=round(_wrap_deg(y1), 2), pitch=round(p1, 2), fov=round(f1, 2)),
    ]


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


def _catmull_rom(p0: float, p1: float, p2: float, p3: float, u: float) -> float:
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        (2.0 * p1) + (-p0 + p2) * u + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


def interpolate_camera_pose(keyframes: list[CameraKeyframe], t: float) -> CameraKeyframe:
    """Smooth interpolation across sorted CameraKeyframes (cosine for 2, Catmull-Rom for 3+)."""
    if not keyframes:
        return CameraKeyframe(t=t, yaw=0.0, pitch=0.0, fov=90.0)
    if len(keyframes) == 1 or t <= keyframes[0].t:
        k = keyframes[0]
        return CameraKeyframe(t=t, yaw=k.yaw, pitch=k.pitch, fov=k.fov)
    if t >= keyframes[-1].t:
        k = keyframes[-1]
        return CameraKeyframe(t=t, yaw=k.yaw, pitch=k.pitch, fov=k.fov)

    if len(keyframes) == 2:
        a, b = keyframes[0], keyframes[1]
        span = b.t - a.t
        frac = 0.0 if span <= 1e-6 else (t - a.t) / span
        u = 0.5 - 0.5 * math.cos(math.pi * frac)
        dyaw = _wrap_deg(b.yaw - a.yaw)
        yaw = _wrap_deg(a.yaw + u * dyaw)
        pitch = max(-90.0, min(90.0, a.pitch + u * (b.pitch - a.pitch)))
        fov = max(30.0, min(130.0, a.fov + u * (b.fov - a.fov)))
        return CameraKeyframe(t=t, yaw=yaw, pitch=pitch, fov=fov)

    # Unwrap yaw continuously so Catmull-Rom spline glides without stop-and-go at intermediate points.
    yaws_u = list(np.rad2deg(np.unwrap(np.deg2rad([k.yaw for k in keyframes]))))
    n = len(keyframes)
    for i in range(n - 1):
        a, b = keyframes[i], keyframes[i + 1]
        if a.t <= t <= b.t:
            span = b.t - a.t
            u = 0.0 if span <= 1e-6 else (t - a.t) / span
            i0 = max(0, i - 1)
            i3 = min(n - 1, i + 2)
            yaw = _wrap_deg(_catmull_rom(yaws_u[i0], yaws_u[i], yaws_u[i + 1], yaws_u[i3], u))
            pitch = max(
                -90.0,
                min(
                    90.0,
                    _catmull_rom(keyframes[i0].pitch, a.pitch, b.pitch, keyframes[i3].pitch, u),
                ),
            )
            fov = max(
                30.0,
                min(
                    130.0,
                    _catmull_rom(keyframes[i0].fov, a.fov, b.fov, keyframes[i3].fov, u),
                ),
            )
            return CameraKeyframe(t=t, yaw=yaw, pitch=pitch, fov=fov)

    k = keyframes[-1]
    return CameraKeyframe(t=t, yaw=k.yaw, pitch=k.pitch, fov=k.fov)


def has_animated_keyframes(scene: PlannedScene) -> bool:
    """Return True if *scene* has 2+ keyframes with changing yaw, pitch, or fov."""
    if len(scene.keyframes) < 2:
        return False
    first = scene.keyframes[0]
    return any(
        abs(_wrap_deg(k.yaw - first.yaw)) > 0.25 or abs(k.pitch - first.pitch) > 0.25 or abs(k.fov - first.fov) > 0.25
        for k in scene.keyframes[1:]
    )


def has_animated_yaw(scene: PlannedScene) -> bool:
    """Return True if *scene* has 2+ keyframes with changing yaw (> 0.25 deg)."""
    if len(scene.keyframes) < 2:
        return False
    first = scene.keyframes[0]
    return any(abs(_wrap_deg(k.yaw - first.yaw)) > 0.25 for k in scene.keyframes[1:])


def smooth_yaw_jitter_series(
    frame_dyaw_deg: list[float],
    fps: float = 30.0,
    sigma_sec: float = 0.45,
    max_offset_deg: float = 25.0,
) -> list[float]:
    """Extract high-frequency yaw jitter (deg) to add to virtual camera yaw to cancel wrist wobble.

    Given per-frame equatorial image shifts `frame_dyaw_deg` (positive = world shifted right / +yaw),
    integrates cumulative yaw, low-pass filters slow intentional camera turns with a Gaussian kernel,
    and returns the high-frequency residual `cum - smooth` clamped to `[-max_offset_deg, +max_offset_deg]`.
    """
    n = len(frame_dyaw_deg)
    if n < 5:
        return [0.0] * n
    cum = np.cumsum(np.asarray(frame_dyaw_deg, dtype=np.float64))
    sigma = max(2.0, sigma_sec * max(1.0, fps))
    ksize = int(math.ceil(sigma * 6.0)) | 1
    ksize = max(5, min(ksize, (n * 2) | 1))
    smooth = cv2.GaussianBlur(cum.reshape(1, -1), (ksize, 1), sigma, borderType=cv2.BORDER_REPLICATE).ravel()
    jitter = np.clip(cum - smooth, -max_offset_deg, max_offset_deg)
    return [float(x) for x in jitter]


def estimate_equirect_yaw_jitter(
    equirect_path: Path,
    start: float = 0.0,
    end: float | None = None,
    pre_trimmed: bool = True,
    sigma_sec: float = 0.45,
    max_offset_deg: float = 25.0,
    min_response: float = 0.08,
) -> list[float]:
    """Estimate per-frame equatorial yaw jitter (degrees) on a horizon-leveled equirectangular clip."""
    dxs_deg: list[float] = []
    prev_band: np.ndarray | None = None
    src_fps = 30.0
    band_w, band_h = 320, 60

    with av.open(str(equirect_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if stream.average_rate:
            src_fps = float(stream.average_rate)
        elif stream.guessed_rate:
            src_fps = float(stream.guessed_rate)
        if not pre_trimmed:
            seek_video_stream(container, stream, start)

        for frame in container.decode(stream):
            ft = float(frame.time) if frame.time is not None else 0.0
            if not pre_trimmed:
                if ft < start:
                    continue
                if end is not None and ft > end:
                    break
            gray = frame.to_ndarray(format="gray")
            h = gray.shape[0]
            band = cv2.resize(gray[h // 3 : (2 * h) // 3, :], (band_w, band_h), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )
            if prev_band is None:
                dxs_deg.append(0.0)
            else:
                (dx, _dy), resp = cv2.phaseCorrelate(prev_band, band)
                dyaw = float(dx) * (360.0 / band_w) if resp >= min_response else 0.0
                dxs_deg.append(dyaw)
            prev_band = band

    return smooth_yaw_jitter_series(
        dxs_deg,
        fps=src_fps,
        sigma_sec=sigma_sec,
        max_offset_deg=max_offset_deg,
    )


_INLINE_SPEECH_RE = re.compile(r"\[(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\]\s*([^\[]+)")


@dataclass(frozen=True)
class SpeechBoundaryIssue:
    """A scene trim boundary (`start` or `end`) that cuts inside an active spoken phrase."""

    scene_index: int
    scene_id: str
    edge: str  # "start" or "end"
    cut_time: float
    phrase_start: float
    phrase_end: float
    phrase_text: str


def _extract_inline_speech_chunks(segments: list[dict]) -> list[tuple[float, float, str]]:
    seen: dict[tuple[float, float], str] = {}
    for seg in segments:
        audio = seg.get("audio")
        transcript = (audio.get("transcript") if isinstance(audio, dict) else seg.get("transcript")) or ""
        for m in _INLINE_SPEECH_RE.finditer(transcript):
            cs, ce, txt = float(m.group(1)), float(m.group(2)), m.group(3).strip()
            if txt and ce > cs:
                seen[(cs, ce)] = txt
    return sorted(((cs, ce, txt) for (cs, ce), txt in seen.items()), key=lambda x: (x[0], x[1]))


def find_speech_boundary_issues(
    plan,
    catalog_path: Path | None = None,
    margin_sec: float = 0.05,
) -> list[SpeechBoundaryIssue]:
    """Return any video scenes whose `start` or `end` cuts inside an inline-timed spoken phrase.

    Reads inline `[start-end]` transcript timings from *catalog_path* if provided, otherwise
    from sibling `*_analysis.json` files next to each scene's `source_file` in `plan.source_dir`.
    """
    segments_by_file: dict[str, list[dict]] = {}
    if catalog_path is not None and catalog_path.exists():
        try:
            cat_raw = json.loads(catalog_path.read_text(encoding="utf-8"))
            for entry in cat_raw.get("entries") or []:
                segments_by_file[entry["file"]] = entry.get("segments") or []
        except Exception:
            pass

    source_root = Path(plan.source_dir)
    issues: list[SpeechBoundaryIssue] = []

    for idx, scene in enumerate(plan.scenes, start=1):
        if scene.media_type not in ("video_360", "video_flat"):
            continue
        segs = segments_by_file.get(scene.source_file)
        if segs is None:
            src = scene.resolve_source_path(source_root)
            analysis_path = src.with_name(f"{src.stem}_analysis.json")
            if analysis_path.exists():
                try:
                    raw = json.loads(analysis_path.read_text(encoding="utf-8"))
                    segs = raw.get("segments") or []
                    segments_by_file[scene.source_file] = segs
                except Exception:
                    segs = []
            else:
                segs = []

        chunks = _extract_inline_speech_chunks(segs)
        for cs, ce, txt in chunks:
            if cs + margin_sec < scene.start < ce - margin_sec:
                issues.append(
                    SpeechBoundaryIssue(
                        scene_index=idx,
                        scene_id=scene.id,
                        edge="start",
                        cut_time=scene.start,
                        phrase_start=cs,
                        phrase_end=ce,
                        phrase_text=txt,
                    )
                )
            if cs + margin_sec < scene.end < ce - margin_sec:
                issues.append(
                    SpeechBoundaryIssue(
                        scene_index=idx,
                        scene_id=scene.id,
                        edge="end",
                        cut_time=scene.end,
                        phrase_start=cs,
                        phrase_end=ce,
                        phrase_text=txt,
                    )
                )

    return issues
