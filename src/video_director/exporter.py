"""insta360-rs stitching, FFmpeg reframing/stitching, and editor export bundle generation."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import av
import cv2
import numpy as np

from video_analyzer.projection import ViewSpec, project_view
from video_director.framing import (
    estimate_equirect_yaw_jitter,
    format_duration,
    has_animated_keyframes,
    infer_layout_360,
    interpolate_camera_pose,
    load_export_hints,
    project_equirect_fast,
    resolve_scene_keyframes,
    seek_video_stream,
)
from video_director.preview import _build_contact_sheets, aspect_height, extract_video_frame, load_photo_bgr
from video_director.preview import safe_slug as _safe_slug
from video_director.schemas import CameraKeyframe, EditPlan, PlannedScene
from video_director.stitcher import Insta360RsStitcher, resolve_binary

if TYPE_CHECKING:
    from video_director.remote import DriveMediaFetcher

__all__ = [
    "ExportResult",
    "Insta360RsStitcher",
    "build_ffmpeg_clip_command",
    "build_ffmpeg_concat_command",
    "build_ffmpeg_v360_filter",
    "build_ffmpeg_xfade_command",
    "export_editor_bundle",
    "render_editor_storyboard",
    "render_ken_burns_frame",
]


def _encode_args(video_codec: str, resolution: tuple[int, int] = (1920, 1080)) -> list[str]:
    if video_codec == "h264_videotoolbox":
        pixels = resolution[0] * resolution[1]
        if pixels <= 1280 * 720:
            bitrate = "8M"
        elif pixels <= 1920 * 1080:
            bitrate = "14M"
        elif pixels <= 2560 * 1440:
            bitrate = "24M"
        else:
            bitrate = "40M"
        return ["-c:v", "h264_videotoolbox", "-b:v", bitrate, "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]


def _run_ffmpeg_with_fallback(
    build_cmd: Callable[[str], list[str]],
    video_codec: str,
) -> list[str]:
    """Run an FFmpeg command, falling back from h264_videotoolbox to libx264 if unavailable."""
    cmd = build_cmd(video_codec)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and video_codec == "h264_videotoolbox":
        cmd = build_cmd("libx264")
        subprocess.run(cmd, check=True)
        return cmd
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)
    return cmd


def build_ffmpeg_v360_filter(
    kf: CameraKeyframe,
    width: int,
    height: int,
    roll_deg: float = 0.0,
) -> str:
    """Build an FFmpeg `v360` filter string to reframe equirectangular 360 into a flat view.

    Explicitly computes `v_fov` from `h_fov` and output aspect ratio so FFmpeg does not
    default `v_fov` to 90 degrees (which horizontally squishes 16:9 frames).
    """
    v_fov = math.degrees(2.0 * math.atan(math.tan(math.radians(kf.fov) / 2.0) * (height / width)))
    roll_part = f":roll={roll_deg:.2f}" if abs(roll_deg) > 1e-3 else ""
    return (
        f"v360=input=e:output=flat:interp=cubic"
        f":w={width}:h={height}"
        f":h_fov={kf.fov:.2f}:v_fov={v_fov:.2f}:yaw={kf.yaw:.2f}:pitch={kf.pitch:.2f}{roll_part}"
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
    roll_deg: float = 0.0,
    deshake: bool = False,
) -> list[str]:
    """Build an FFmpeg command to export an editor-ready H.264/AAC MP4 clip."""
    width, height = resolution
    kf = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
    enc = _encode_args(video_codec, resolution)

    if scene.media_type == "video_360":
        vf = build_ffmpeg_v360_filter(kf, width, height, roll_deg=roll_deg)
        if rotate_180:
            vf = f"hflip,vflip,{vf}"
        if deshake:
            vf = f"{vf},deshake=rx=16:ry=16:edge=mirror"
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

    scale_pad = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
    )
    if scene.media_type == "video_flat":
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
            scale_pad,
            "-r",
            f"{fps:.3f}",
            *enc,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

    vf = (
        build_ffmpeg_v360_filter(kf, width, height, roll_deg=roll_deg) if scene.media_type == "photo_360" else scale_pad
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
) -> list[str]:
    """Render an animated 360-photo pan/zoom or flat-photo Ken Burns clip with silent stereo AAC."""
    width, height = resolution
    src_bgr = load_photo_bgr(photo_path)
    n_frames = max(1, int(round(scene.duration * fps)))
    is_360 = scene.media_type == "photo_360"
    layout = infer_layout_360(src_bgr) if is_360 else None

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
                if is_360:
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
                proc.stdin.write(out_bgr.tobytes())
        finally:
            proc.stdin.close()
        err = (proc.stderr.read() or b"").decode("utf-8", errors="replace") if proc.stderr else ""
        return proc.wait(), cmd, err

    rc, cmd, err = _run(video_codec)
    if rc != 0 and video_codec == "h264_videotoolbox":
        rc, cmd, err = _run("libx264")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, stderr=err)
    return cmd


def _probe_video_fps(video_path: Path, fallback: float) -> float:
    """Return actual video stream FPS via PyAV, or *fallback* if unreadable."""
    try:
        with av.open(str(video_path)) as container:
            vstream = container.streams.video[0]
            if vstream.average_rate:
                return float(vstream.average_rate)
            if vstream.guessed_rate:
                return float(vstream.guessed_rate)
    except Exception:
        pass
    return fallback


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
) -> list[str]:
    """Render smooth animated yaw/pitch/fov keyframe pans from an equirectangular MP4."""
    width, height = resolution
    src_fps = _probe_video_fps(equirect_path, fallback=fps)
    yaw_jitter: list[float] = []
    if stabilize_yaw and not deshake:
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
        if deshake:
            cmd.extend(["-vf", "deshake=rx=16:ry=16:edge=mirror"])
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
                    yaw = pose.yaw
                    if frame_idx < len(yaw_jitter):
                        yaw = ((yaw + yaw_jitter[frame_idx] + 180.0) % 360.0) - 180.0
                    frame_idx += 1
                    src_bgr = frame.to_ndarray(format="bgr24")
                    if rotate_180:
                        src_bgr = cv2.rotate(src_bgr, cv2.ROTATE_180)
                    out_bgr = project_equirect_fast(src_bgr, yaw, pose.pitch, pose.fov, width, height)
                    if abs(roll_deg) > 1e-3:
                        M = cv2.getRotationMatrix2D((width * 0.5, height * 0.5), -roll_deg, 1.0)
                        out_bgr = cv2.warpAffine(out_bgr, M, (width, height), borderMode=cv2.BORDER_REFLECT)
                    proc.stdin.write(out_bgr.tobytes())
        finally:
            proc.stdin.close()
        stderr_out = (proc.stderr.read() or b"").decode("utf-8", errors="replace") if proc.stderr else ""
        return proc.wait(), cmd, stderr_out

    rc, cmd, err = _run_with_codec(video_codec)
    if rc != 0 and video_codec == "h264_videotoolbox":
        rc, cmd, err = _run_with_codec("libx264")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, stderr=err)
    return cmd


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
    resolution: tuple[int, int] = (1920, 1080),
) -> list[str]:
    """Build an FFmpeg xfade + acrossfade filtergraph command using exact probed clip durations."""
    cmd = [ffmpeg_bin, "-y"]
    for p in clip_paths:
        cmd.extend(["-i", str(p)])

    raw_durs = [_probe_video_duration(p, sc.duration) for p, sc in zip(clip_paths, scenes)]
    # Snap each clip's duration down to an exact integer number of output frames and trim
    # both video and audio to that exact duration so xfade and acrossfade stay 100% locked
    # with zero cumulative A/V drift across arbitrary numbers of clips.
    actual_durs = [max(1.0 / fps, math.floor(d * fps) / fps) for d in raw_durs]
    v_filters = [
        f"[{i}:v]fps={fps:.3f},format=yuv420p,trim=0:{d:.6f},settb=AVTB,setpts=PTS-STARTPTS[v{i}]"
        for i, d in enumerate(actual_durs)
    ]
    a_filters = [
        f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,apad,atrim=0:{d:.6f},asetpts=PTS-STARTPTS[a{i}]"
        for i, d in enumerate(actual_durs)
    ]

    cur_v, cur_a = "v0", "a0"
    running_dur = actual_durs[0]
    for i in range(1, len(clip_paths)):
        t_mode = scenes[i].transition
        if t_mode == "cut":
            xfade_name, dur = "fade", 0.04
        else:
            xfade_name = "fadeblack" if t_mode == "fade_black" else "fade"
            dur = min(transition_sec, max(0.1, actual_durs[i - 1] * 0.25), max(0.1, actual_durs[i] * 0.25))
        offset = max(0.0, running_dur - dur)
        next_v, next_a = f"xv{i}", f"xa{i}"
        v_filters.append(
            f"[{cur_v}][v{i}]xfade=transition={xfade_name}:duration={dur:.6f}:offset={offset:.6f}[{next_v}]"
        )
        a_filters.append(f"[{cur_a}][a{i}]acrossfade=d={dur:.6f}[{next_a}]")
        cur_v, cur_a = next_v, next_a
        running_dur = offset + actual_durs[i]

    a_filters.append(f"[{cur_a}]loudnorm=I=-16:TP=-1.5:LRA=11[aout]")
    cmd.extend(
        [
            "-filter_complex",
            ";".join(v_filters + a_filters),
            "-map",
            f"[{cur_v}]",
            "-map",
            "[aout]",
            *_encode_args(video_codec, resolution),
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


def render_export_contact_sheets(
    plan: EditPlan,
    clip_paths: list[Path],
    output_dir: Path,
    width: int = 640,
) -> list[Path]:
    """Render paginated contact sheets from actual horizon-leveled exported MP4 clips.

    Each tile shows a Start -> End split frame so post-stabilization pitch, headroom,
    and framing can be audited directly against the final export while `.stitch_cache` is warm.
    """
    res = plan.resolution or (1920, 1080)
    out_h = aspect_height(width, res)
    half_w = max(2, (width // 2) - ((width // 2) % 2))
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
        left = cv2.resize(f_start, (half_w, out_h), interpolation=cv2.INTER_AREA)
        right = cv2.resize(f_end, (width - half_w, out_h), interpolation=cv2.INTER_AREA)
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
) -> Path:
    """Export a high-resolution flat JPEG still for editor canvas placement (dewarping photo_360)."""
    frame = load_photo_bgr(src)
    if media_type == "photo_360":
        frame = project_view(
            frame,
            layout=infer_layout_360(frame),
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
) -> str:
    """Generate a copy-paste Markdown storyboard for assembling the project in a video editor."""
    res_str = (
        f"{plan.aspect_ratio} ({plan.resolution[0]}x{plan.resolution[1]})" if plan.resolution else plan.aspect_ratio
    )
    lines = [
        f"# Editor Storyboard: {plan.project_name}",
        "",
        f"- **Aspect Ratio:** {res_str}",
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
            "1. Import this export folder into your video editor.",
            "2. Drag the numbered `.mp4` clips and `.jpg` still photos onto your scenes/timeline in order (`01_...` through the last scene).",
            "3. Paste any scene titles, captions, or voiceover scripts from the table below.",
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
    res = resolution_override or plan.resolution or (1920, 1080)

    resolved_ffmpeg = resolve_binary(ffmpeg_bin, fallback_dirs=(Path("/opt/homebrew/bin"), Path("/usr/local/bin")))
    if not dry_run and resolved_ffmpeg is None:
        raise RuntimeError(f"`{ffmpeg_bin}` not found on PATH. Install it with `brew install ffmpeg`.")
    ffmpeg_exe = resolved_ffmpeg or ffmpeg_bin

    total_scenes = len(plan.scenes)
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
    _log(
        f"[export] Starting {total_scenes} clip(s) "
        f"(workers={workers}, stab={stitcher.stabilization}, seam={stitcher.stitching_optimization}, width={width_label})"
    )

    def _export_scene_stills(
        idx: int,
        scene: PlannedScene,
        primary_src: Path,
    ) -> tuple[str | None, list[dict]]:
        """Export ready-to-place flat JPEG stills for photo scenes and any attached companion photos."""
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
                    resolution=res,
                    yaw=photo.yaw,
                    pitch=photo.pitch,
                    fov=photo.fov,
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
        needs_deshake = hints.stabilization == "off"
        effective_scene = scene

        if scene.media_type == "photo_360" and has_animated_keyframes(scene) and not dry_run:
            scene_cmds.append(
                _export_animated_photo_clip(
                    scene=scene,
                    photo_path=src,
                    output_path=out_path,
                    resolution=res,
                    fps=plan.fps,
                    ffmpeg_bin=ffmpeg_exe,
                    video_codec=video_codec,
                )
            )
            _log_done(idx, out_name, time.monotonic() - t0)
            return (
                out_path,
                out_name,
                _scene_meta(idx, scene, out_name, still_name=still_name, photos_meta=photos_meta),
                scene_cmds,
            )

        if scene.media_type == "photo_flat" and scene.ken_burns and not dry_run:
            scene_cmds.append(
                _export_animated_photo_clip(
                    scene=scene,
                    photo_path=src,
                    output_path=out_path,
                    resolution=res,
                    fps=plan.fps,
                    ffmpeg_bin=ffmpeg_exe,
                    video_codec=video_codec,
                )
            )
            _log_done(idx, out_name, time.monotonic() - t0)
            return (
                out_path,
                out_name,
                _scene_meta(idx, scene, out_name, still_name=still_name, photos_meta=photos_meta),
                scene_cmds,
            )

        stabilize_yaw = not needs_deshake
        if scene.media_type == "video_360" and src.suffix.lower() == ".insv":
            scene_stitcher = (
                Insta360RsStitcher(
                    binary=stitcher.binary,
                    stabilization=hints.stabilization,
                    rolling_shutter="off" if hints.stabilization == "off" else stitcher.rolling_shutter,
                    stitching_optimization=stitcher.stitching_optimization,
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
            needs_deshake = needs_deshake or used_fallback or (scene_stitcher.stabilization == "off")
            stabilize_yaw = (scene_stitcher.stabilization == "flow-state") and not needs_deshake
        elif scene.media_type == "photo_360" and not dry_run:
            kf = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
            frame = load_photo_bgr(src)
            dewarped = project_view(
                frame,
                layout=infer_layout_360(frame),
                view=ViewSpec(name=scene.id, yaw_deg=kf.yaw, pitch_deg=kf.pitch, fov_deg=kf.fov),
                out_w=res[0],
                out_h=res[1],
            )
            dewarped_png = stitch_cache / f"{idx:02d}_{_safe_slug(scene.id)}_dewarped.png"
            cv2.imwrite(str(dewarped_png), dewarped)
            ffmpeg_input = dewarped_png
            effective_scene = scene.model_copy(update={"media_type": "photo_flat"})

        if effective_scene.media_type == "video_360" and has_animated_keyframes(effective_scene) and not dry_run:
            scene_cmds.append(
                _export_animated_360_clip(
                    scene=effective_scene,
                    equirect_path=ffmpeg_input,
                    output_path=out_path,
                    resolution=res,
                    fps=plan.fps,
                    ffmpeg_bin=ffmpeg_exe,
                    video_codec=video_codec,
                    pre_trimmed=pre_trimmed,
                    rotate_180=rotate_180,
                    roll_deg=roll_deg,
                    deshake=needs_deshake,
                    stabilize_yaw=stabilize_yaw,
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
                )

            if dry_run:
                scene_cmds.append(_build_clip(video_codec))
            else:
                scene_cmds.append(_run_ffmpeg_with_fallback(_build_clip, video_codec))

        _log_done(idx, out_name, time.monotonic() - t0)
        return (
            out_path,
            out_name,
            _scene_meta(idx, scene, out_name, still_name=still_name, photos_meta=photos_meta),
            scene_cmds,
        )

    indexed = list(enumerate(plan.scenes, start=1))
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
            for p, sc in zip(clip_paths, plan.scenes)
            if include_photos_in_stitch or sc.media_type not in ("photo_360", "photo_flat")
        ]
        excluded_photos = len(clip_paths) - len(stitch_pairs)
        if stitch_pairs:
            stitch_clips = [p for p, _ in stitch_pairs]
            stitch_scenes = [sc for _, sc in stitch_pairs]
            stitched_path = output_dir / f"{_safe_slug(plan.project_name)}_stitched.mp4"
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

                def _build_xfade(codec: str) -> list[str]:
                    return build_ffmpeg_xfade_command(
                        clip_paths=stitch_clips,
                        scenes=stitch_scenes,
                        output_path=stitched_path,
                        ffmpeg_bin=ffmpeg_exe,
                        video_codec=codec,
                        fps=plan.fps,
                        resolution=res,
                    )

                if dry_run:
                    commands.append(_build_xfade(video_codec))
                else:
                    commands.append(_run_ffmpeg_with_fallback(_build_xfade, video_codec))
            else:
                concat_list = output_dir / "concat.txt"
                concat_list.write_text("\n".join(f"file '{p.name}'" for p in stitch_clips) + "\n", encoding="utf-8")
                concat_cmd = build_ffmpeg_concat_command(concat_list, stitched_path, ffmpeg_bin=ffmpeg_exe)
                commands.append(concat_cmd)
                if not dry_run:
                    subprocess.run(concat_cmd, check=True)
            _log(f"[stitch] Done {stitched_path.name} ({time.monotonic() - t_stitch:.1f}s)")
        else:
            _log("[stitch] Skipping stitched video (no video scenes to stitch)")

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
        render_editor_storyboard(plan, exported_names, scene_assets=scene_extra_assets), encoding="utf-8"
    )

    if not dry_run and clip_paths:
        sheets = render_export_contact_sheets(plan, clip_paths, output_dir=output_dir)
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
