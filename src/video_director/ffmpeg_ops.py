"""FFmpeg command builders, filter helpers, codec fallback, and PyAV stream probing."""

from __future__ import annotations

import math
import subprocess
from collections.abc import Callable
from pathlib import Path

import av

from video_director.schemas import CameraKeyframe, PlannedScene

UNDERWATER_COLOR_FILTER = (
    "colorbalance=rs=0.14:gs=-0.03:bs=-0.10:rm=0.10:gm=-0.02:bm=-0.08,eq=contrast=1.06:saturation=1.10"
)
BRIGHT_OUTDOOR_COLOR_FILTER = "curves=master='0/0 0.25/0.24 0.5/0.48 0.78/0.70 1/0.94',eq=contrast=1.04:saturation=1.08"
BACKLIT_COLOR_FILTER = (
    "curves=master='0/0 0.15/0.19 0.45/0.44 0.70/0.58 0.88/0.71 1/0.88',vibrance=intensity=0.28,eq=saturation=1.10"
)


def encode_args(video_codec: str, resolution: tuple[int, int] = (1920, 1080)) -> list[str]:
    """Return H.264 video encoding flags tuned for resolution and hardware/software codec."""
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


def run_ffmpeg_with_fallback(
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


def run_piped_with_fallback(
    run_once: Callable[[str], tuple[int, list[str], str]],
    video_codec: str,
) -> list[str]:
    """Run a raw-frame piped FFmpeg encoder, falling back from h264_videotoolbox to libx264."""
    rc, cmd, err = run_once(video_codec)
    if rc != 0 and video_codec == "h264_videotoolbox":
        rc, cmd, err = run_once("libx264")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, stderr=err)
    return cmd


def color_grade_filter(scene: PlannedScene) -> str | None:
    """Return optional FFmpeg color-grade filter string for *scene*."""
    if scene.color_grade == "underwater":
        return UNDERWATER_COLOR_FILTER
    if scene.color_grade == "bright_outdoor":
        return BRIGHT_OUTDOOR_COLOR_FILTER
    if scene.color_grade == "backlit":
        return BACKLIT_COLOR_FILTER
    return None


def probe_video_duration(video_path: Path, fallback: float) -> float:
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


def probe_video_fps(video_path: Path, fallback: float) -> float:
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
    enc = encode_args(video_codec, resolution)

    if scene.media_type == "video_360":
        vf = build_ffmpeg_v360_filter(kf, width, height, roll_deg=roll_deg)
        if rotate_180:
            vf = f"hflip,vflip,{vf}"
        if deshake:
            vf = f"{vf},deshake=rx=16:ry=16:edge=mirror"
        grade_vf = color_grade_filter(scene)
        if grade_vf:
            vf = f"{vf},{grade_vf}"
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
    """Build an FFmpeg xfade + acrossfade filtergraph command with frame-locked A/V durations."""
    cmd = [ffmpeg_bin, "-y"]
    for p in clip_paths:
        cmd.extend(["-i", str(p)])

    raw_durs = [probe_video_duration(p, sc.duration) for p, sc in zip(clip_paths, scenes)]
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
            *encode_args(video_codec, resolution),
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
