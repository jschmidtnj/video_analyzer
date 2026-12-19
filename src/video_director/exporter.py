"""insta360-rs stitching, FFmpeg reframing/stitching, and editor export bundle generation."""

from __future__ import annotations

import contextlib
import json
import math
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import av
import cv2
import numpy as np

from video_analyzer.projection import ViewSpec, project_view
from video_director.ffmpeg_ops import (
    BACKLIT_COLOR_FILTER as BACKLIT_COLOR_FILTER,
)
from video_director.ffmpeg_ops import (
    BRIGHT_OUTDOOR_COLOR_FILTER as BRIGHT_OUTDOOR_COLOR_FILTER,
)
from video_director.ffmpeg_ops import (
    UNDERWATER_COLOR_FILTER as UNDERWATER_COLOR_FILTER,
)
from video_director.ffmpeg_ops import (
    build_ffmpeg_clip_command,
    build_ffmpeg_concat_command,
    build_ffmpeg_v360_equirect_filter,
    build_ffmpeg_v360_filter,
    build_ffmpeg_xfade_command,
    select_video_codec,
)
from video_director.ffmpeg_ops import color_grade_filter as _color_grade_filter
from video_director.ffmpeg_ops import encode_args as _encode_args
from video_director.ffmpeg_ops import probe_video_duration as _probe_video_duration
from video_director.ffmpeg_ops import probe_video_fps as _probe_video_fps
from video_director.ffmpeg_ops import run_ffmpeg_with_fallback as _run_ffmpeg_with_fallback
from video_director.ffmpeg_ops import run_piped_with_fallback as _run_piped_with_fallback
from video_director.framing import (
    dual_fisheye_to_equirect,
    estimate_equirect_yaw_jitter,
    format_duration,
    has_animated_keyframes,
    has_animated_yaw,
    infer_layout_360,
    interpolate_camera_pose,
    load_export_hints,
    project_equirect_fast,
    resolve_scene_keyframes,
    seek_video_stream,
    shift_equirect_yaw,
)
from video_director.preview import _build_contact_sheets, aspect_height, extract_video_frame, load_photo_bgr
from video_director.preview import safe_slug as _safe_slug
from video_director.schemas import DEFAULT_360_RESOLUTION, CameraKeyframe, EditPlan, OutputProjection, PlannedScene
from video_director.spatial_metadata import inject_spherical_metadata
from video_director.stitcher import Insta360RsStitcher, resolve_binary

if TYPE_CHECKING:
    from video_director.remote import DriveMediaFetcher

__all__ = [
    "ExportResult",
    "Insta360RsStitcher",
    "build_ffmpeg_clip_command",
    "build_ffmpeg_concat_command",
    "build_ffmpeg_v360_equirect_filter",
    "build_ffmpeg_v360_filter",
    "build_ffmpeg_xfade_command",
    "export_editor_bundle",
    "render_editor_storyboard",
    "render_ken_burns_frame",
]


def render_ken_burns_frame(
    src_bgr: np.ndarray,
    out_w: int,
    out_h: int,
    mode: str,
    frac: float,
    zoom_amount: float = 0.14,
) -> np.ndarray:
    """Render one smooth subpixel Ken Burns frame (cosine ease-in-out) for a flat photo."""
    u = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, frac)))
    src_h, src_w = src_bgr.shape[:2]
    # Base cover scale so output fills out_w x out_h with no black bars
    base_scale = max(out_w / src_w, out_h / src_h)

    if mode == "zoom_in":
        scale = base_scale * (1.0 + u * zoom_amount)
        pan_x = 0.0
    elif mode == "zoom_out":
        scale = base_scale * (1.0 + (1.0 - u) * zoom_amount)
        pan_x = 0.0
    elif mode == "pan_right":
        scale = base_scale * (1.0 + zoom_amount)
        max_dx = max(0.0, (src_w * scale - out_w) * 0.45)
        pan_x = -max_dx + 2.0 * max_dx * u
    elif mode == "pan_left":
        scale = base_scale * (1.0 + zoom_amount)
        max_dx = max(0.0, (src_w * scale - out_w) * 0.45)
        pan_x = max_dx - 2.0 * max_dx * u
    else:
        scale = base_scale
        pan_x = 0.0

    tx = (out_w * 0.5) - (src_w * 0.5) * scale - pan_x
    ty = (out_h * 0.5) - (src_h * 0.5) * scale
    M = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
    return cv2.warpAffine(src_bgr, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _export_animated_photo_clip(
    scene: PlannedScene,
    photo_path: Path,
    output_path: Path,
    resolution: tuple[int, int],
    fps: float,
    ffmpeg_bin: str,
    video_codec: str = "h264_videotoolbox",
    projection: OutputProjection = "flat",
) -> list[str]:
    """Render an animated 360-photo pan/zoom or flat-photo Ken Burns clip with silent stereo AAC."""
    width, height = resolution
    src_bgr = load_photo_bgr(photo_path)
    n_frames = max(1, int(round(scene.duration * fps)))
    is_360 = scene.media_type == "photo_360"
    layout = infer_layout_360(src_bgr) if is_360 else None
    eq_base: np.ndarray | None = None
    if is_360 and projection == "360":
        eq_base = (
            src_bgr if layout == "equirectangular" else dual_fisheye_to_equirect(src_bgr, width, height, yaw_deg=0.0)
        )

    grade_vf = _color_grade_filter(scene)

    def _pipe_cmd(codec: str) -> list[str]:
        return [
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
            "-f",
            "lavfi",
            "-t",
            f"{scene.duration:.3f}",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *(["-vf", grade_vf] if grade_vf else []),
            *_encode_args(codec, resolution),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    def _run(codec: str) -> tuple[int, list[str], str]:
        cmd = _pipe_cmd(codec)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(n_frames):
                frac = 0.0 if n_frames <= 1 else i / (n_frames - 1)
                if is_360 and projection == "360" and eq_base is not None:
                    pose = interpolate_camera_pose(scene.keyframes, frac * scene.duration)
                    out_bgr = shift_equirect_yaw(eq_base, pose.yaw, width, height)
                elif is_360:
                    pose = interpolate_camera_pose(scene.keyframes, frac * scene.duration)
                    out_bgr = (
                        project_equirect_fast(src_bgr, pose.yaw, pose.pitch, pose.fov, width, height)
                        if layout == "equirectangular"
                        else project_view(
                            src_bgr,
                            layout=layout,  # type: ignore[arg-type]
                            view=ViewSpec(name=scene.id, yaw_deg=pose.yaw, pitch_deg=pose.pitch, fov_deg=pose.fov),
                            out_w=width,
                            out_h=height,
                        )
                    )
                else:
                    out_bgr = render_ken_burns_frame(src_bgr, width, height, scene.ken_burns or "zoom_in", frac)
                try:
                    proc.stdin.write(out_bgr.tobytes())
                except BrokenPipeError:
                    break
        finally:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
        err = (proc.stderr.read() or b"").decode("utf-8", errors="replace") if proc.stderr else ""
        return proc.wait(), cmd, err

    return _run_piped_with_fallback(_run, video_codec)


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
    roll_deg: float = 0.0,
    deshake: bool = False,
    stabilize_yaw: bool = True,
    precomputed_yaw_jitter: list[float] | None = None,
    projection: OutputProjection = "flat",
    lock_scene_yaw: bool = False,
) -> list[str]:
    """Render smooth animated yaw/pitch/fov pans (flat) or dynamic yaw recentering (360° equirectangular)."""
    width, height = resolution
    is_360_out = projection == "360"
    src_fps = _probe_video_fps(equirect_path, fallback=fps)
    yaw_jitter: list[float] = []
    if precomputed_yaw_jitter is not None:
        yaw_jitter = precomputed_yaw_jitter
    elif stabilize_yaw and (is_360_out or not deshake):
        try:
            yaw_jitter = estimate_equirect_yaw_jitter(
                equirect_path,
                start=scene.start,
                end=scene.end,
                pre_trimmed=pre_trimmed,
            )
        except Exception:
            yaw_jitter = []

    def _pipe_cmd(codec: str) -> list[str]:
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
            f"{src_fps:.6f}",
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
            ]
        )
        vf_parts: list[str] = []
        if is_360_out and abs(roll_deg) > 1e-3:
            vf_parts.append(f"v360=input=e:output=e:interp=cubic:roll={roll_deg:.2f}")
        if deshake and not is_360_out:
            vf_parts.append("deshake=rx=16:ry=16:edge=mirror")
        grade_vf = _color_grade_filter(scene)
        if grade_vf:
            vf_parts.append(grade_vf)
        if vf_parts:
            cmd.extend(["-vf", ",".join(vf_parts)])
        cmd.extend(
            [
                "-r",
                f"{fps:.3f}",
                *_encode_args(codec, resolution),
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

    base_yaw = scene.keyframes[0].yaw if scene.keyframes else 0.0

    def _run_with_codec(codec: str) -> tuple[int, list[str], str]:
        cmd = _pipe_cmd(codec)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            with av.open(str(equirect_path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                if not pre_trimmed:
                    seek_video_stream(container, stream, scene.start)
                base_t: float | None = None
                frame_idx = 0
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
                    yaw = base_yaw if (is_360_out and lock_scene_yaw) else pose.yaw
                    if frame_idx < len(yaw_jitter):
                        yaw = ((yaw + yaw_jitter[frame_idx] + 180.0) % 360.0) - 180.0
                    frame_idx += 1
                    src_bgr = frame.to_ndarray(format="bgr24")
                    if rotate_180:
                        src_bgr = cv2.rotate(src_bgr, cv2.ROTATE_180)
                    if is_360_out:
                        out_bgr = shift_equirect_yaw(src_bgr, yaw, width, height)
                    else:
                        out_bgr = project_equirect_fast(src_bgr, yaw, pose.pitch, pose.fov, width, height)
                        if abs(roll_deg) > 1e-3:
                            M = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), -roll_deg, 1.0)
                            out_bgr = cv2.warpAffine(out_bgr, M, (width, height), borderMode=cv2.BORDER_REFLECT)
                    try:
                        proc.stdin.write(out_bgr.tobytes())
                    except BrokenPipeError:
                        # FFmpeg with `-shortest` may close stdin cleanly once the shorter audio track ends.
                        break
        finally:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
        stderr_out = (proc.stderr.read() or b"").decode("utf-8", errors="replace") if proc.stderr else ""
        return proc.wait(), cmd, stderr_out

    return _run_piped_with_fallback(_run_with_codec, video_codec)


def render_export_contact_sheets(
    plan: EditPlan,
    clip_paths: list[Path],
    output_dir: Path,
    width: int = 640,
    projection: OutputProjection | None = None,
) -> list[Path]:
    """Render paginated contact sheets from actual horizon-leveled exported MP4 clips.

    Each tile shows a Start -> End split frame so post-stabilization pitch, headroom,
    and framing can be audited directly against the final export while `.stitch_cache` is warm.
    When *projection* is `'360'`, projects the forward rectilinear view (`yaw=0°, pitch=0°`) of
    each exported equirectangular clip so the tile shows what a YouTube 360° / VR viewer sees first.
    """
    eff_proj = projection or plan.projection
    res = (1920, 1080) if eff_proj == "360" else (plan.resolution or (1920, 1080))
    out_h = aspect_height(width, res)
    half_w = max(2, (width // 2) - ((width // 2) % 2))
    right_w = width - half_w
    sheet_items: list[tuple[int, PlannedScene, np.ndarray]] = []

    for idx, (clip_path, scene) in enumerate(zip(clip_paths, plan.scenes), start=1):
        if not clip_path.exists() or clip_path.stat().st_size == 0:
            continue
        dur = _probe_video_duration(clip_path, scene.duration)
        try:
            f_start = extract_video_frame(clip_path, min(0.25, dur * 0.1))
            f_end = extract_video_frame(clip_path, max(0.0, dur - min(0.25, dur * 0.1)))
        except Exception:
            continue
        if eff_proj == "360":
            left = project_equirect_fast(f_start, 0.0, 0.0, 100.0, half_w, out_h)
            right = project_equirect_fast(f_end, 0.0, 0.0, 100.0, right_w, out_h)
        else:
            left = cv2.resize(f_start, (half_w, out_h), interpolation=cv2.INTER_AREA)
            right = cv2.resize(f_end, (right_w, out_h), interpolation=cv2.INTER_AREA)
        tile = np.concatenate([left, right], axis=1)
        cv2.line(tile, (half_w, 0), (half_w, out_h - 1), (220, 220, 220), 2)
        sheet_items.append((idx, scene, tile))

    if not sheet_items:
        return []
    written = _build_contact_sheets(sheet_items, output_dir=output_dir)
    renamed: list[Path] = []
    for p in written:
        target = p.with_name(f"export_{p.name}")
        p.replace(target)
        renamed.append(target)
    return renamed


def _export_still_jpeg(
    src: Path,
    media_type: str,
    output_path: Path,
    resolution: tuple[int, int],
    yaw: float = 0.0,
    pitch: float = 0.0,
    fov: float = 95.0,
    projection: OutputProjection = "flat",
) -> Path:
    """Export a high-resolution JPEG still (recentered 2:1 equirectangular in 360° mode, or dewarped flat)."""
    frame = load_photo_bgr(src)
    if media_type == "photo_360":
        layout = infer_layout_360(frame)
        if projection == "360":
            frame = (
                shift_equirect_yaw(frame, yaw, resolution[0], resolution[1])
                if layout == "equirectangular"
                else dual_fisheye_to_equirect(frame, resolution[0], resolution[1], yaw_deg=yaw)
            )
        else:
            frame = project_view(
                frame,
                layout=layout,
                view=ViewSpec(name=output_path.stem, yaw_deg=yaw, pitch_deg=pitch, fov_deg=fov),
                out_w=resolution[0],
                out_h=resolution[1],
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return output_path


def render_editor_storyboard(
    plan: EditPlan,
    exported_files: list[str],
    scene_assets: list[list[str]] | None = None,
    projection: OutputProjection | None = None,
    resolution: tuple[int, int] | None = None,
) -> str:
    """Generate a copy-paste Markdown storyboard for assembling the project in a video editor."""
    eff_proj = projection or plan.projection
    eff_res = resolution or plan.resolution
    eff_aspect = "2:1" if eff_proj == "360" else plan.aspect_ratio
    res_str = f"{eff_aspect} ({eff_res[0]}x{eff_res[1]})" if eff_res else eff_aspect
    lines = [
        f"# Editor Storyboard: {plan.project_name}",
        "",
        f"- **Projection:** {'360° equirectangular (Spatial Media V1 metadata embedded)' if eff_proj == '360' else 'flat'}",
        f"- **Aspect Ratio:** {res_str}",
        f"- **Total Duration:** {plan.total_duration:.1f}s ({len(plan.scenes)} scenes)",
    ]
    if plan.music_mood:
        lines.append(f"- **Suggested Music Mood:** {plan.music_mood}")
    if plan.prompt:
        lines.append(f"- **Creative Brief:** {plan.prompt}")

    import_steps = (
        [
            "1. Upload the stitched `.mp4` directly to YouTube 360° / VR players, or import this export folder into a 360°-capable editor.",
            "2. Each numbered `.mp4` clip is already recentered so its planned primary viewing angle starts at forward center (`yaw=0°`).",
            "3. Paste any scene titles, captions, or voiceover scripts from the table below.",
        ]
        if eff_proj == "360"
        else [
            "1. Import this export folder into your video editor.",
            "2. Drag the numbered `.mp4` clips and `.jpg` still photos onto your scenes/timeline in order (`01_...` through the last scene).",
            "3. Paste any scene titles, captions, or voiceover scripts from the table below.",
        ]
    )
    lines.extend(
        [
            "",
            "## Import Checklist",
            *import_steps,
            "",
            "## Scenes",
            "",
            "| # | Assets | Duration | Transition | Title | Caption / Voiceover |",
            "|---:|---|---:|---|---|---|",
        ]
    )

    for idx, (scene, filename) in enumerate(zip(plan.scenes, exported_files), start=1):
        extra = scene_assets[idx - 1] if scene_assets and idx - 1 < len(scene_assets) else []
        asset_list = [f"`{filename}`", *(f"`{a}`" for a in extra)]
        parts = []
        if scene.caption:
            parts.append(f"**Caption:** {scene.caption}")
        if scene.narration:
            parts.append(f"**VO:** {scene.narration}")
        voice_col = " / ".join(parts) if parts else (scene.notes or "—")
        lines.append(
            f"| {idx} | {', '.join(asset_list)} | {scene.duration:.1f}s | {scene.transition} | "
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
    stitched_path: Path | None = None


def export_editor_bundle(
    plan: EditPlan,
    output_dir: Path,
    stitcher: Insta360RsStitcher | None = None,
    ffmpeg_bin: str = "ffmpeg",
    video_codec: str = "h264_videotoolbox",
    cache_dir: Path | None = None,
    stitch_final: bool = False,
    skip_existing: bool = True,
    workers: int = 2,
    resolution_override: tuple[int, int] | None = None,
    projection_override: OutputProjection | None = None,
    lock_scene_yaw: bool = False,
    include_photos_in_stitch: bool = False,
    remote_fetcher: DriveMediaFetcher | None = None,
    cleanup_remote: bool = True,
    dry_run: bool = False,
) -> ExportResult:
    """Export all planned scenes to numbered editor-ready MP4s + manifest + storyboard."""
    output_dir.mkdir(parents=True, exist_ok=True)
    source_root = Path(plan.source_dir)
    stitch_cache = cache_dir or (output_dir / ".stitch_cache")
    stitch_cache.mkdir(parents=True, exist_ok=True)
    remote_cache = stitch_cache / ".remote_cache"
    stitcher = stitcher or Insta360RsStitcher()
    effective_projection: OutputProjection = projection_override or plan.projection
    is_360_out = effective_projection == "360"
    skipped_flat_scenes: list[str] = []
    effective_plan = plan
    if is_360_out:
        scenes_360 = [sc for sc in plan.scenes if sc.media_type in ("video_360", "photo_360")]
        skipped_flat_scenes = [sc.id for sc in plan.scenes if sc.media_type in ("video_flat", "photo_flat")]
        if not scenes_360:
            raise ValueError(
                "360° export requires at least one 360° scene (`video_360` or `photo_360`); "
                f"all {len(plan.scenes)} scene(s) in '{plan.project_name}' are flat."
            )
        if skipped_flat_scenes:
            effective_plan = plan.model_copy(update={"scenes": scenes_360})
    if resolution_override is not None:
        res = resolution_override
    elif is_360_out and plan.projection != "360":
        res = DEFAULT_360_RESOLUTION
    else:
        res = plan.resolution or (DEFAULT_360_RESOLUTION if is_360_out else (1920, 1080))
    effective_codec = select_video_codec(video_codec, res)

    resolved_ffmpeg = resolve_binary(ffmpeg_bin, fallback_dirs=(Path("/opt/homebrew/bin"), Path("/usr/local/bin")))
    if not dry_run and resolved_ffmpeg is None:
        raise RuntimeError(f"`{ffmpeg_bin}` not found on PATH. Install it with `brew install ffmpeg`.")
    ffmpeg_exe = resolved_ffmpeg or ffmpeg_bin

    total_scenes = len(effective_plan.scenes)
    log_lock = threading.Lock()
    completed_count = 0
    rendered_count = 0
    t_export_start = time.monotonic()

    def _log(msg: str) -> None:
        if not dry_run:
            with log_lock:
                print(msg, flush=True)

    def _log_done(idx: int, out_name: str, clip_elapsed: float, skipped: bool = False) -> None:
        nonlocal completed_count, rendered_count
        if dry_run:
            return
        with log_lock:
            completed_count += 1
            if not skipped:
                rendered_count += 1
            done_n = completed_count
            rend_n = rendered_count
            elapsed = time.monotonic() - t_export_start
            remaining = total_scenes - done_n
            if remaining <= 0:
                eta_str = "ETA 0s"
            elif rend_n > 0:
                eta_str = f"ETA ~{format_duration((elapsed / rend_n) * remaining)}"
            else:
                eta_str = "ETA ?"
            action = f"Skipped existing {out_name}" if skipped else f"Done {out_name} ({clip_elapsed:.1f}s)"
            print(
                f"[export {idx:02d}/{total_scenes}] {action} [{done_n}/{total_scenes} | elapsed {format_duration(elapsed)} | {eta_str}]",
                flush=True,
            )

    width_label = str(stitcher.width) if stitcher.width else "native"
    if skipped_flat_scenes:
        _log(
            f"[export] Auto-skipping {len(skipped_flat_scenes)} flat scene(s) in 360° mode: "
            f"{', '.join(skipped_flat_scenes)}"
        )
    _log(
        f"[export] Starting {total_scenes} clip(s) "
        f"(proj={effective_projection}, res={res[0]}x{res[1]}, codec={effective_codec}, "
        f"workers={workers}, stab={stitcher.stabilization}, seam={stitcher.stitching_optimization}, "
        f"blend={stitcher.seam_blend}, width={width_label})"
    )

    def _export_scene_stills(
        idx: int,
        scene: PlannedScene,
        primary_src: Path,
    ) -> tuple[str | None, list[dict]]:
        """Export ready-to-place JPEG stills for photo scenes and any attached companion photos."""
        slug = _safe_slug(scene.id)
        still_name: str | None = None
        if scene.media_type in ("photo_360", "photo_flat"):
            still_name = f"{idx:02d}_{slug}.jpg"
            still_path = output_dir / still_name
            if not dry_run and (not skip_existing or not still_path.exists() or still_path.stat().st_size == 0):
                kf = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
                _export_still_jpeg(
                    src=primary_src,
                    media_type=scene.media_type,
                    output_path=still_path,
                    resolution=res,
                    yaw=kf.yaw,
                    pitch=kf.pitch,
                    fov=kf.fov,
                    projection=effective_projection,
                )

        exported_photos: list[dict] = []
        for p_idx, photo in enumerate(scene.photos, start=1):
            p_src = photo.resolve_source_path(source_root)
            if not dry_run and not p_src.exists():
                if remote_fetcher is not None and remote_fetcher.has_remote(p_src.name):
                    p_src = remote_fetcher.fetch_to(p_src.name, remote_cache, log_fn=_log)
                else:
                    raise FileNotFoundError(f"Scene '{scene.id}' photo #{p_idx}: source file not found: {p_src}")
            p_out_name = f"{idx:02d}_{slug}_photo{p_idx:02d}.jpg"
            p_out_path = output_dir / p_out_name
            if not dry_run and (not skip_existing or not p_out_path.exists() or p_out_path.stat().st_size == 0):
                _export_still_jpeg(
                    src=p_src,
                    media_type=photo.media_type,
                    output_path=p_out_path,
                    resolution=res if not is_360_out else (1920, 1080),
                    yaw=photo.yaw,
                    pitch=photo.pitch,
                    fov=photo.fov,
                    projection="flat",
                )
            p_meta: dict = {
                "file": p_out_name,
                "source_file": photo.source_file,
                "media_type": photo.media_type,
            }
            if photo.caption:
                p_meta["caption"] = photo.caption
            exported_photos.append(p_meta)
        return still_name, exported_photos

    def _scene_meta(
        idx: int,
        scene: PlannedScene,
        out_name: str,
        skipped: bool = False,
        still_name: str | None = None,
        photos_meta: list[dict] | None = None,
    ) -> dict:
        meta: dict = {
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
        }
        if scene.media_type in ("video_360", "photo_360") and scene.keyframes:
            meta["primary_yaw"] = scene.keyframes[0].yaw
            meta["keyframes"] = [kf.model_dump() for kf in scene.keyframes]
        if still_name:
            meta["still_image"] = still_name
        if photos_meta:
            meta["photos"] = photos_meta
        if skipped:
            meta["skipped_existing"] = True
        return meta

    def _export_one(idx: int, raw_scene: PlannedScene) -> tuple[Path, str, dict, list[list[str]]]:
        scene = resolve_scene_keyframes(raw_scene, source_root)
        src = scene.resolve_source_path(source_root)
        if not dry_run and not src.exists():
            if remote_fetcher is not None and remote_fetcher.has_remote(src.name):
                src = remote_fetcher.fetch_to(src.name, remote_cache, log_fn=_log)
            else:
                raise FileNotFoundError(f"Scene '{scene.id}': source file not found: {src}")

        out_name = f"{idx:02d}_{_safe_slug(scene.id)}.mp4"
        out_path = output_dir / out_name
        scene_cmds: list[list[str]] = []
        still_name, photos_meta = _export_scene_stills(idx, scene, src)

        if skip_existing and not dry_run and out_path.exists() and out_path.stat().st_size > 0:
            _log_done(idx, out_name, 0.0, skipped=True)
            return (
                out_path,
                out_name,
                _scene_meta(idx, scene, out_name, skipped=True, still_name=still_name, photos_meta=photos_meta),
                scene_cmds,
            )

        t0 = time.monotonic()
        _log(
            f"[export {idx:02d}/{total_scenes}] Starting {out_name} ({scene.source_file} {scene.start:.1f}-{scene.end:.1f}s)"
        )

        hints = load_export_hints(scene, source_root)
        ffmpeg_input = src
        pre_trimmed = False
        rotate_180 = hints.rotate_180
        roll_deg = hints.roll_deg
        needs_deshake = (hints.stabilization == "off") and not is_360_out
        effective_scene = scene

        photo_360_animated = (
            (not lock_scene_yaw and has_animated_yaw(scene)) if is_360_out else has_animated_keyframes(scene)
        )
        if scene.media_type == "photo_360" and photo_360_animated and not dry_run:
            scene_cmds.append(
                _export_animated_photo_clip(
                    scene=scene,
                    photo_path=src,
                    output_path=out_path,
                    resolution=res,
                    fps=plan.fps,
                    ffmpeg_bin=ffmpeg_exe,
                    video_codec=effective_codec,
                    projection=effective_projection,
                )
            )
            if is_360_out:
                inject_spherical_metadata(out_path)
            _log_done(idx, out_name, time.monotonic() - t0)
            return (
                out_path,
                out_name,
                _scene_meta(idx, scene, out_name, still_name=still_name, photos_meta=photos_meta),
                scene_cmds,
            )

        if scene.media_type == "photo_flat" and scene.ken_burns and not is_360_out and not dry_run:
            scene_cmds.append(
                _export_animated_photo_clip(
                    scene=scene,
                    photo_path=src,
                    output_path=out_path,
                    resolution=res,
                    fps=plan.fps,
                    ffmpeg_bin=ffmpeg_exe,
                    video_codec=effective_codec,
                    projection="flat",
                )
            )
            _log_done(idx, out_name, time.monotonic() - t0)
            return (
                out_path,
                out_name,
                _scene_meta(idx, scene, out_name, still_name=still_name, photos_meta=photos_meta),
                scene_cmds,
            )

        stabilize_yaw = hints.stabilization != "off"
        if scene.media_type == "video_360" and src.suffix.lower() == ".insv":
            scene_stitcher = (
                Insta360RsStitcher(
                    binary=stitcher.binary,
                    stabilization=hints.stabilization,
                    rolling_shutter="off" if hints.stabilization == "off" else stitcher.rolling_shutter,
                    stitching_optimization=stitcher.stitching_optimization,
                    seam_blend=stitcher.seam_blend,
                    backend=stitcher.backend,
                    audio=stitcher.audio,
                    width=stitcher.width,
                    extra_args=stitcher.extra_args,
                )
                if hints.stabilization is not None
                else stitcher
            )
            stitched_path, stitch_cmd, used_fallback = scene_stitcher.ensure_stitched(
                src, stitch_cache, start=scene.start, duration=scene.duration, dry_run=dry_run
            )
            if stitch_cmd is not None:
                scene_cmds.append(stitch_cmd)
            ffmpeg_input = stitched_path
            pre_trimmed = True
            rotate_180 = rotate_180 or used_fallback
            unstabilized = used_fallback or (scene_stitcher.stabilization == "off")
            needs_deshake = (needs_deshake or unstabilized) and not is_360_out
            stabilize_yaw = (scene_stitcher.stabilization == "flow-state") and not unstabilized
        elif scene.media_type == "photo_360" and not dry_run:
            kf = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
            frame = load_photo_bgr(src)
            layout = infer_layout_360(frame)
            if is_360_out:
                recentered = (
                    shift_equirect_yaw(frame, kf.yaw, res[0], res[1])
                    if layout == "equirectangular"
                    else dual_fisheye_to_equirect(frame, res[0], res[1], yaw_deg=kf.yaw)
                )
                recentered_png = stitch_cache / f"{idx:02d}_{_safe_slug(scene.id)}_equirect.png"
                cv2.imwrite(str(recentered_png), recentered)
                ffmpeg_input = recentered_png
                effective_scene = scene.model_copy(
                    update={"keyframes": [CameraKeyframe(t=0.0, yaw=0.0, pitch=0.0, fov=90.0)]}
                )
            else:
                dewarped = project_view(
                    frame,
                    layout=layout,
                    view=ViewSpec(name=scene.id, yaw_deg=kf.yaw, pitch_deg=kf.pitch, fov_deg=kf.fov),
                    out_w=res[0],
                    out_h=res[1],
                )
                dewarped_png = stitch_cache / f"{idx:02d}_{_safe_slug(scene.id)}_dewarped.png"
                cv2.imwrite(str(dewarped_png), dewarped)
                ffmpeg_input = dewarped_png
                effective_scene = scene.model_copy(update={"media_type": "photo_flat"})

        use_animated_360 = effective_scene.media_type == "video_360" and (
            (not lock_scene_yaw and has_animated_yaw(effective_scene))
            if is_360_out
            else has_animated_keyframes(effective_scene)
        )
        static_yaw_jitter: list[float] | None = None
        if effective_scene.media_type == "video_360" and not use_animated_360 and stabilize_yaw and not dry_run:
            try:
                est = estimate_equirect_yaw_jitter(
                    ffmpeg_input,
                    start=effective_scene.start,
                    end=effective_scene.end,
                    pre_trimmed=pre_trimmed,
                )
                if any(abs(c) >= 1.5 for c in est):
                    use_animated_360 = True
                    static_yaw_jitter = est
            except Exception:
                static_yaw_jitter = None

        if use_animated_360 and not dry_run:
            scene_cmds.append(
                _export_animated_360_clip(
                    scene=effective_scene,
                    equirect_path=ffmpeg_input,
                    output_path=out_path,
                    resolution=res,
                    fps=plan.fps,
                    ffmpeg_bin=ffmpeg_exe,
                    video_codec=effective_codec,
                    pre_trimmed=pre_trimmed,
                    rotate_180=rotate_180,
                    roll_deg=roll_deg,
                    deshake=needs_deshake,
                    stabilize_yaw=stabilize_yaw,
                    precomputed_yaw_jitter=static_yaw_jitter,
                    projection=effective_projection,
                    lock_scene_yaw=lock_scene_yaw or (static_yaw_jitter is not None),
                )
            )
        else:

            def _build_clip(codec: str) -> list[str]:
                return build_ffmpeg_clip_command(
                    scene=effective_scene,
                    input_path=ffmpeg_input,
                    output_path=out_path,
                    resolution=res,
                    fps=plan.fps,
                    ffmpeg_bin=ffmpeg_exe,
                    pre_trimmed=pre_trimmed,
                    video_codec=codec,
                    rotate_180=rotate_180,
                    roll_deg=roll_deg,
                    deshake=needs_deshake,
                    projection=effective_projection,
                )

            if dry_run:
                scene_cmds.append(_build_clip(effective_codec))
            else:
                scene_cmds.append(_run_ffmpeg_with_fallback(_build_clip, effective_codec))

        if is_360_out and not dry_run:
            inject_spherical_metadata(out_path)

        _log_done(idx, out_name, time.monotonic() - t0)
        return (
            out_path,
            out_name,
            _scene_meta(idx, scene, out_name, still_name=still_name, photos_meta=photos_meta),
            scene_cmds,
        )

    indexed = list(enumerate(effective_plan.scenes, start=1))
    try:
        if dry_run or workers <= 1 or len(indexed) <= 1:
            results = [_export_one(idx, sc) for idx, sc in indexed]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_export_one, idx, sc) for idx, sc in indexed]
                results = [f.result() for f in futures]
    finally:
        if cleanup_remote and not dry_run and remote_cache.exists():
            freed = sum(f.stat().st_size for f in remote_cache.rglob("*") if f.is_file())
            shutil.rmtree(remote_cache, ignore_errors=True)
            if freed > 0:
                _log(f"[remote] Cleaned up temporary downloaded source cache ({freed / (1024**3):.2f} GB)")

    clip_paths, exported_names, manifest_scenes, commands = [], [], [], []
    for out_path, out_name, meta, scene_cmds in results:
        clip_paths.append(out_path)
        exported_names.append(out_name)
        manifest_scenes.append(meta)
        commands.extend(scene_cmds)

    stitched_path: Path | None = None
    if stitch_final and clip_paths:
        stitch_pairs = [
            (p, sc)
            for p, sc in zip(clip_paths, effective_plan.scenes)
            if include_photos_in_stitch or sc.media_type not in ("photo_360", "photo_flat")
        ]
        excluded_photos = len(clip_paths) - len(stitch_pairs)
        if stitch_pairs:
            stitch_clips = [p for p, _ in stitch_pairs]
            stitch_scenes = [sc for _, sc in stitch_pairs]
            stitched_suffix = "_360_stitched.mp4" if is_360_out else "_stitched.mp4"
            stitched_path = output_dir / f"{_safe_slug(plan.project_name)}{stitched_suffix}"
            uses_xfade = len(stitch_clips) > 1 and any(
                sc.transition in ("crossfade", "fade_black") for sc in stitch_scenes[1:]
            )
            t_stitch = time.monotonic()
            excl_note = f", excluding {excluded_photos} photo(s)" if excluded_photos else ""
            _log(
                f"[stitch] Stitching {len(stitch_clips)} video clips "
                f"({'xfade' if uses_xfade else 'concat'}{excl_note}) -> {stitched_path.name}"
            )
            if uses_xfade:
                # Opening dozens of 4K/5.7K/8K HEVC decoders simultaneously in a single xfade graph
                # exhausts RAM and triggers OOM kills; stitch in bounded hierarchical chunks instead.
                max_xfade_inputs = 8 if res[0] > 2560 else 16

                def _run_xfade_pass(
                    clips_in: list[Path],
                    scenes_in: list[PlannedScene],
                    out_file: Path,
                    loudnorm: bool,
                ) -> list[str]:
                    def _build(codec: str) -> list[str]:
                        return build_ffmpeg_xfade_command(
                            clip_paths=clips_in,
                            scenes=scenes_in,
                            output_path=out_file,
                            ffmpeg_bin=ffmpeg_exe,
                            video_codec=codec,
                            fps=plan.fps,
                            resolution=res,
                            apply_loudnorm=loudnorm,
                        )

                    if dry_run:
                        return _build(effective_codec)
                    return _run_ffmpeg_with_fallback(_build, effective_codec)

                if dry_run or len(stitch_clips) <= max_xfade_inputs:
                    commands.append(_run_xfade_pass(stitch_clips, stitch_scenes, stitched_path, loudnorm=True))
                else:
                    chunk_dir = output_dir / ".xfade_chunks"
                    chunk_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        cur_clips = list(stitch_clips)
                        cur_scenes = list(stitch_scenes)
                        stage = 0
                        while len(cur_clips) > max_xfade_inputs:
                            stage += 1
                            next_clips: list[Path] = []
                            next_scenes: list[PlannedScene] = []
                            n_chunks = math.ceil(len(cur_clips) / max_xfade_inputs)
                            for c_idx in range(n_chunks):
                                lo = c_idx * max_xfade_inputs
                                hi = min(len(cur_clips), lo + max_xfade_inputs)
                                sub_clips = cur_clips[lo:hi]
                                sub_scenes = cur_scenes[lo:hi]
                                if len(sub_clips) == 1:
                                    next_clips.append(sub_clips[0])
                                    next_scenes.append(sub_scenes[0])
                                    continue
                                chunk_out = chunk_dir / f"stage{stage:02d}_chunk{c_idx + 1:02d}.mp4"
                                _log(
                                    f"[stitch] Stage {stage} chunk {c_idx + 1}/{n_chunks} "
                                    f"({len(sub_clips)} clips) -> {chunk_out.name}"
                                )
                                commands.append(_run_xfade_pass(sub_clips, sub_scenes, chunk_out, loudnorm=False))
                                next_clips.append(chunk_out)
                                next_scenes.append(sub_scenes[0])
                            cur_clips = next_clips
                            cur_scenes = next_scenes

                        _log(f"[stitch] Final xfade pass ({len(cur_clips)} chunks) -> {stitched_path.name}")
                        commands.append(_run_xfade_pass(cur_clips, cur_scenes, stitched_path, loudnorm=True))
                    finally:
                        shutil.rmtree(chunk_dir, ignore_errors=True)
            else:
                concat_list = output_dir / "concat.txt"
                concat_list.write_text("\n".join(f"file '{p.name}'" for p in stitch_clips) + "\n", encoding="utf-8")
                concat_cmd = build_ffmpeg_concat_command(concat_list, stitched_path, ffmpeg_bin=ffmpeg_exe)
                commands.append(concat_cmd)
                if not dry_run:
                    subprocess.run(concat_cmd, check=True)
            if is_360_out and not dry_run:
                inject_spherical_metadata(stitched_path)
            _log(f"[stitch] Done {stitched_path.name} ({time.monotonic() - t_stitch:.1f}s)")
        else:
            _log("[stitch] Skipping stitched video (no video scenes to stitch)")

    manifest_path = output_dir / "manifest.json"
    manifest_payload: dict = {
        "project_name": effective_plan.project_name,
        "projection": effective_projection,
        "spherical_metadata": is_360_out,
        "aspect_ratio": "2:1" if is_360_out else effective_plan.aspect_ratio,
        "resolution": list(res),
        "fps": effective_plan.fps,
        "total_duration": effective_plan.total_duration,
        "music_mood": effective_plan.music_mood,
        "stitched_file": stitched_path.name if stitched_path else None,
        "scenes": manifest_scenes,
    }
    if skipped_flat_scenes:
        manifest_payload["skipped_flat_scenes"] = skipped_flat_scenes
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    scene_extra_assets: list[list[str]] = []
    for meta in manifest_scenes:
        extras: list[str] = []
        if meta.get("still_image"):
            extras.append(meta["still_image"])
        for p_item in meta.get("photos") or []:
            extras.append(p_item["file"])
        scene_extra_assets.append(extras)

    storyboard_path = output_dir / "storyboard.md"
    storyboard_path.write_text(
        render_editor_storyboard(
            effective_plan,
            exported_names,
            scene_assets=scene_extra_assets,
            projection=effective_projection,
            resolution=res,
        ),
        encoding="utf-8",
    )

    if not dry_run and clip_paths:
        sheets = render_export_contact_sheets(
            effective_plan, clip_paths, output_dir=output_dir, projection=effective_projection
        )
        if sheets:
            _log(f"[export] Wrote {len(sheets)} post-export contact sheet(s) in {output_dir}")

    return ExportResult(
        output_dir=output_dir,
        clip_paths=clip_paths,
        manifest_path=manifest_path,
        storyboard_path=storyboard_path,
        commands=commands,
        stitched_path=stitched_path,
    )
