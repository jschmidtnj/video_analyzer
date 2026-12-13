"""insta360-rs stitching, FFmpeg reframing/stitching, and editor export bundle generation."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import av
import cv2
import numpy as np

from video_analyzer.projection import ViewSpec, project_view
from video_director.framing import (
    apply_headroom_bias,
    has_animated_keyframes,
    infer_layout_360,
    interpolate_camera_pose,
    load_export_hints,
    project_equirect_fast,
    resolve_scene_keyframes,
    synthesize_tracking_keyframes,
)
from video_director.preview import (
    load_photo_bgr,
    render_previews,
    render_proxy_rough_cut,
)
from video_director.preview import safe_slug as _safe_slug
from video_director.schemas import CameraKeyframe, EditPlan, PlannedScene

__all__ = [
    "ExportResult",
    "Insta360RsStitcher",
    "apply_headroom_bias",
    "build_ffmpeg_clip_command",
    "build_ffmpeg_concat_command",
    "build_ffmpeg_v360_filter",
    "build_ffmpeg_xfade_command",
    "export_editor_bundle",
    "has_animated_keyframes",
    "interpolate_camera_pose",
    "load_export_hints",
    "project_equirect_fast",
    "render_editor_storyboard",
    "render_previews",
    "render_proxy_rough_cut",
    "synthesize_tracking_keyframes",
]


def _resolve_binary(name: str, fallback_dirs: tuple[Path, ...] = ()) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for d in fallback_dirs:
        candidate = d / name
        if candidate.exists() and candidate.is_file():
            return str(candidate)
    return None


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


@dataclass
class Insta360RsStitcher:
    """Wrapper around `insta360-rs export-video` with interval trimming & caching."""

    binary: str = "insta360-rs"
    stabilization: str = "direction-lock"
    rolling_shutter: str = "auto"
    stitching_optimization: str = "optical-flow"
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
        mode_tag = f"_{self.stabilization}_{self.stitching_optimization}"
        if self.width is not None:
            mode_tag += f"_w{self.width}"
        cached = cache_dir / f"{source_insv.stem}{suffix}{mode_tag}_equirect.mp4"
        fallback_marker = Path(f"{cached}.unstabilized")
        if cached.exists():
            return cached, None, fallback_marker.exists()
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
            raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)
        return cached, cmd, False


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
        cmd.extend([
            "-i", str(input_path),
            "-vf", vf,
            "-r", f"{fps:.3f}",
            *enc,
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(output_path),
        ])
        return cmd

    scale_pad = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"
    )
    if scene.media_type == "video_flat":
        return [
            ffmpeg_bin, "-y",
            "-ss", f"{scene.start:.3f}", "-to", f"{scene.end:.3f}",
            "-i", str(input_path),
            "-vf", scale_pad,
            "-r", f"{fps:.3f}",
            *enc,
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(output_path),
        ]

    vf = build_ffmpeg_v360_filter(kf, width, height, roll_deg=roll_deg) if scene.media_type == "photo_360" else scale_pad
    return [
        ffmpeg_bin, "-y",
        "-loop", "1", "-t", f"{scene.duration:.3f}", "-i", str(input_path),
        "-f", "lavfi", "-t", f"{scene.duration:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
        "-vf", vf,
        "-r", f"{fps:.3f}",
        *enc,
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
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
            ffmpeg_bin, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "pipe:0",
            "-f", "lavfi", "-t", f"{scene.duration:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
            "-map", "0:v:0", "-map", "1:a:0",
            *_encode_args(codec, resolution),
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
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
) -> list[str]:
    """Render smooth animated yaw/pitch/fov keyframe pans from an equirectangular MP4."""
    width, height = resolution

    def _pipe_cmd(codec: str) -> list[str]:
        cmd = [
            ffmpeg_bin, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "pipe:0",
        ]
        if not pre_trimmed:
            cmd.extend(["-ss", f"{scene.start:.3f}", "-to", f"{scene.end:.3f}"])
        cmd.extend([
            "-i", str(equirect_path),
            "-map", "0:v:0", "-map", "1:a:0?",
        ])
        if deshake:
            cmd.extend(["-vf", "deshake=rx=16:ry=16:edge=mirror"])
        cmd.extend([
            *_encode_args(codec, resolution),
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(output_path),
        ])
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
                    out_bgr = project_equirect_fast(src_bgr, pose.yaw, pose.pitch, pose.fov, width, height)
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

    actual_durs = [_probe_video_duration(p, sc.duration) for p, sc in zip(clip_paths, scenes)]
    v_filters = [f"[{i}:v]fps={fps:.3f},format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[v{i}]" for i in range(len(clip_paths))]
    a_filters = [f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]" for i in range(len(clip_paths))]

    cur_v, cur_a = "v0", "a0"
    running_dur = actual_durs[0]
    for i in range(1, len(clip_paths)):
        t_mode = scenes[i].transition
        if t_mode == "cut":
            xfade_name, dur = "fade", 0.04
        else:
            xfade_name = "fadeblack" if t_mode == "fade_black" else "fade"
            dur = min(transition_sec, max(0.1, actual_durs[i - 1] * 0.25), max(0.1, actual_durs[i] * 0.25))
        offset = max(0.0, running_dur - dur - 0.02)
        next_v, next_a = f"xv{i}", f"xa{i}"
        v_filters.append(f"[{cur_v}][v{i}]xfade=transition={xfade_name}:duration={dur:.3f}:offset={offset:.3f}[{next_v}]")
        a_filters.append(f"[{cur_a}][a{i}]acrossfade=d={dur:.3f}[{next_a}]")
        cur_v, cur_a = next_v, next_a
        running_dur = offset + actual_durs[i]

    a_filters.append(f"[{cur_a}]loudnorm=I=-16:TP=-1.5:LRA=11[aout]")
    cmd.extend([
        "-filter_complex", ";".join(v_filters + a_filters),
        "-map", f"[{cur_v}]", "-map", "[aout]",
        *_encode_args(video_codec, resolution),
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(output_path),
    ])
    return cmd


def build_ffmpeg_concat_command(
    concat_list_path: Path,
    output_path: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build an FFmpeg concat command to stitch exported clips into one final MP4."""
    return [
        ffmpeg_bin, "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_list_path),
        "-c", "copy", "-movflags", "+faststart",
        str(output_path),
    ]


def render_editor_storyboard(plan: EditPlan, exported_files: list[str]) -> str:
    """Generate a copy-paste Markdown storyboard for assembling the project in a video editor."""
    res_str = f"{plan.aspect_ratio} ({plan.resolution[0]}x{plan.resolution[1]})" if plan.resolution else plan.aspect_ratio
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

    lines.extend([
        "",
        "## Import Checklist",
        "1. Import this export folder into your video editor.",
        "2. Drag the numbered `.mp4` clips onto the timeline in order (`01_...` through the last clip).",
        "3. Paste any scene titles, captions, or voiceover scripts from the table below.",
        "",
        "## Scenes",
        "",
        "| # | File | Duration | Transition | Title | Caption / Voiceover |",
        "|---:|---|---:|---|---|---|",
    ])

    for idx, (scene, filename) in enumerate(zip(plan.scenes, exported_files), start=1):
        parts = []
        if scene.caption:
            parts.append(f"**Caption:** {scene.caption}")
        if scene.narration:
            parts.append(f"**VO:** {scene.narration}")
        voice_col = " / ".join(parts) if parts else (scene.notes or "—")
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


def export_editor_bundle(
    plan: EditPlan,
    output_dir: Path,
    stitcher: Optional[Insta360RsStitcher] = None,
    ffmpeg_bin: str = "ffmpeg",
    video_codec: str = "h264_videotoolbox",
    cache_dir: Optional[Path] = None,
    stitch_final: bool = False,
    skip_existing: bool = True,
    workers: int = 2,
    resolution_override: Optional[tuple[int, int]] = None,
    dry_run: bool = False,
) -> ExportResult:
    """Export all planned scenes to numbered editor-ready MP4s + manifest + storyboard."""
    output_dir.mkdir(parents=True, exist_ok=True)
    source_root = Path(plan.source_dir)
    stitch_cache = cache_dir or (output_dir / ".stitch_cache")
    stitch_cache.mkdir(parents=True, exist_ok=True)
    stitcher = stitcher or Insta360RsStitcher()
    res = resolution_override or plan.resolution or (1920, 1080)

    resolved_ffmpeg = _resolve_binary(ffmpeg_bin, fallback_dirs=(Path("/opt/homebrew/bin"), Path("/usr/local/bin")))
    if not dry_run and resolved_ffmpeg is None:
        raise RuntimeError(f"`{ffmpeg_bin}` not found on PATH. Install it with `brew install ffmpeg`.")
    ffmpeg_exe = resolved_ffmpeg or ffmpeg_bin

    total_scenes = len(plan.scenes)
    log_lock = threading.Lock()
    completed_count = 0
    rendered_count = 0
    t_export_start = time.monotonic()

    def _fmt_dur(sec: float) -> str:
        s = max(0, int(round(sec)))
        m, s = divmod(s, 60)
        h, m = divmod(m, 60)
        if h:
            return f"{h}h{m:02d}m{s:02d}s"
        if m:
            return f"{m}m{s:02d}s"
        return f"{s}s"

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
                eta_str = f"ETA ~{_fmt_dur((elapsed / rend_n) * remaining)}"
            else:
                eta_str = "ETA ?"
            action = f"Skipped existing {out_name}" if skipped else f"Done {out_name} ({clip_elapsed:.1f}s)"
            print(
                f"[export {idx:02d}/{total_scenes}] {action} [{done_n}/{total_scenes} | elapsed {_fmt_dur(elapsed)} | {eta_str}]",
                flush=True,
            )

    width_label = str(stitcher.width) if stitcher.width else "native"
    _log(
        f"[export] Starting {total_scenes} clip(s) "
        f"(workers={workers}, stab={stitcher.stabilization}, seam={stitcher.stitching_optimization}, width={width_label})"
    )

    def _scene_meta(idx: int, scene: PlannedScene, out_name: str, skipped: bool = False) -> dict:
        meta = {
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
        if skipped:
            meta["skipped_existing"] = True
        return meta

    def _export_one(idx: int, raw_scene: PlannedScene) -> tuple[Path, str, dict, list[list[str]]]:
        scene = resolve_scene_keyframes(raw_scene, source_root)
        src = scene.resolve_source_path(source_root)
        if not dry_run and not src.exists():
            raise FileNotFoundError(f"Scene '{scene.id}': source file not found: {src}")

        out_name = f"{idx:02d}_{_safe_slug(scene.id)}.mp4"
        out_path = output_dir / out_name
        scene_cmds: list[list[str]] = []

        if skip_existing and not dry_run and out_path.exists() and out_path.stat().st_size > 0:
            _log_done(idx, out_name, 0.0, skipped=True)
            return out_path, out_name, _scene_meta(idx, scene, out_name, skipped=True), scene_cmds

        t0 = time.monotonic()
        _log(f"[export {idx:02d}/{total_scenes}] Starting {out_name} ({scene.source_file} {scene.start:.1f}-{scene.end:.1f}s)")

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
            return out_path, out_name, _scene_meta(idx, scene, out_name), scene_cmds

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
            return out_path, out_name, _scene_meta(idx, scene, out_name), scene_cmds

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
        return out_path, out_name, _scene_meta(idx, scene, out_name), scene_cmds

    indexed = list(enumerate(plan.scenes, start=1))
    if dry_run or workers <= 1 or len(indexed) <= 1:
        results = [_export_one(idx, sc) for idx, sc in indexed]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_export_one, idx, sc) for idx, sc in indexed]
            results = [f.result() for f in futures]

    clip_paths, exported_names, manifest_scenes, commands = [], [], [], []
    for out_path, out_name, meta, scene_cmds in results:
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
        t_stitch = time.monotonic()
        _log(f"[stitch] Stitching {len(clip_paths)} clips ({'xfade' if uses_xfade else 'concat'}) -> {stitched_path.name}")
        if uses_xfade:
            def _build_xfade(codec: str) -> list[str]:
                return build_ffmpeg_xfade_command(
                    clip_paths=clip_paths,
                    scenes=plan.scenes,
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
            concat_list.write_text("\n".join(f"file '{p.name}'" for p in clip_paths) + "\n", encoding="utf-8")
            concat_cmd = build_ffmpeg_concat_command(concat_list, stitched_path, ffmpeg_bin=ffmpeg_exe)
            commands.append(concat_cmd)
            if not dry_run:
                subprocess.run(concat_cmd, check=True)
        _log(f"[stitch] Done {stitched_path.name} ({time.monotonic() - t_stitch:.1f}s)")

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

    storyboard_path = output_dir / "storyboard.md"
    storyboard_path.write_text(render_editor_storyboard(plan, exported_names), encoding="utf-8")

    return ExportResult(
        output_dir=output_dir,
        clip_paths=clip_paths,
        manifest_path=manifest_path,
        storyboard_path=storyboard_path,
        commands=commands,
        stitched_path=stitched_path,
    )
