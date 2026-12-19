"""Fast .lrv proxy JPEG previews, paginated contact sheets, and 480p rough-cut rendering."""

from __future__ import annotations

import math
import re
import subprocess
import time
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from video_analyzer.projection import ViewSpec, project_view
from video_director.framing import (
    find_proxy_for_media,
    format_duration,
    has_animated_keyframes,
    has_animated_yaw,
    infer_layout_360,
    interpolate_camera_pose,
    project_equirect_fast,
    resolve_scene_keyframes,
    seek_video_stream,
)
from video_director.schemas import CameraKeyframe, EditPlan, PlannedScene


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip()).strip("_")
    return slug or "scene"


def aspect_height(width: int, resolution: tuple[int, int]) -> int:
    res_w, res_h = resolution
    h = int(round(width * (res_h / res_w)))
    return max(2, h - (h % 2))


def extract_video_frame(video_path: Path, timestamp_sec: float) -> np.ndarray:
    """Decode a single BGR frame near *timestamp_sec* using PyAV."""
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        seek_video_stream(container, stream, timestamp_sec)
        chosen: np.ndarray | None = None
        for frame in container.decode(stream):
            t = float(frame.time) if frame.time is not None else 0.0
            chosen = frame.to_ndarray(format="bgr24")
            if t >= timestamp_sec:
                break
        if chosen is None:
            raise RuntimeError(f"Could not decode any video frame from {video_path}")
        return chosen


def load_photo_bgr(photo_path: Path) -> np.ndarray:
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


def _resolve_preview_media(scene: PlannedScene, source_root: Path) -> Path:
    """Resolve the best preview media path for *scene*, auto-discovering sibling `.lrv` proxies."""
    proxy = scene.resolve_proxy_path(source_root)
    src_path = scene.resolve_source_path(source_root)
    if proxy is None or not proxy.exists():
        proxy = find_proxy_for_media(src_path)
    return proxy if (proxy is not None and proxy.exists()) else src_path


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
    is_360_plan = plan.projection == "360"
    res = (1920, 1080) if is_360_plan else (plan.resolution or (1920, 1080))
    out_h = aspect_height(width, res)
    written: list[Path] = []
    sheet_items: list[tuple[int, PlannedScene, np.ndarray]] = []

    for idx, raw_scene in enumerate(plan.scenes, start=1):
        scene = resolve_scene_keyframes(raw_scene, source_root)
        media_path = _resolve_preview_media(scene, source_root)
        if not media_path.exists():
            raise FileNotFoundError(f"Scene '{scene.id}': media not found at {media_path}")

        kf_start = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
        if scene.media_type in ("video_360", "video_flat"):
            frame_start = extract_video_frame(
                media_path, scene.start + min(kf_start.t, max(0.0, scene.duration * 0.25))
            )
        else:
            frame_start = load_photo_bgr(media_path)

        if scene.media_type in ("video_360", "photo_360"):
            layout = infer_layout_360(frame_start)
            start_pitch = 0.0 if is_360_plan else kf_start.pitch
            start_fov = 100.0 if is_360_plan else kf_start.fov
            rendered = project_view(
                frame_start,
                layout=layout,
                view=ViewSpec(name=scene.id, yaw_deg=kf_start.yaw, pitch_deg=start_pitch, fov_deg=start_fov),
                out_w=width,
                out_h=out_h,
            )
            tile_img = rendered
            show_split = has_animated_yaw(scene) if is_360_plan else has_animated_keyframes(scene)
            if scene.media_type == "video_360" and show_split:
                kf_end = scene.keyframes[-1]
                frame_end = extract_video_frame(media_path, max(scene.start, scene.end - 0.1))
                end_pitch = 0.0 if is_360_plan else kf_end.pitch
                end_fov = 100.0 if is_360_plan else kf_end.fov
                rendered_end = project_view(
                    frame_end,
                    layout=infer_layout_360(frame_end),
                    view=ViewSpec(name=f"{scene.id}_end", yaw_deg=kf_end.yaw, pitch_deg=end_pitch, fov_deg=end_fov),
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

        out_path = output_dir / f"{idx:02d}_{safe_slug(scene.id)}_preview.jpg"
        cv2.imwrite(str(out_path), rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        written.append(out_path)
        sheet_items.append((idx, scene, tile_img))

    if sheet_items:
        for stale_sheet in output_dir.glob("contact_sheet*.jpg"):
            stale_sheet.unlink(missing_ok=True)
        written.extend(_build_contact_sheets(sheet_items, output_dir))

    return written


def _resolve_ffmpeg(ffmpeg_bin: str) -> str:
    from video_director.stitcher import resolve_binary

    found = resolve_binary(ffmpeg_bin, fallback_dirs=(Path("/opt/homebrew/bin"), Path("/usr/local/bin")))
    if found:
        return found
    raise RuntimeError(f"`{ffmpeg_bin}` not found on PATH. Install it with `brew install ffmpeg`.")


def render_proxy_rough_cut(
    plan: EditPlan,
    output_path: Path,
    width: int = 854,
    fps: float = 24.0,
    ffmpeg_bin: str = "ffmpeg",
    video_codec: str = "h264_videotoolbox",
    include_photos: bool = False,
) -> Path:
    """Render a fast low-res stitched rough-cut MP4 directly from .lrv proxies (no insta360-rs).

    Skips static photo scenes (`photo_360` / `photo_flat`) by default so video playback flows
    smoothly; photo scenes still appear in contact sheets and individual exported clips.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_root = Path(plan.source_dir)
    is_360_plan = plan.projection == "360"
    res = (1920, 1080) if is_360_plan else (plan.resolution or (1920, 1080))
    out_w = width - (width % 2)
    out_h = aspect_height(out_w, res)
    resolved_ffmpeg = _resolve_ffmpeg(ffmpeg_bin)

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
        scenes_to_render = [
            sc for sc in plan.scenes if include_photos or sc.media_type not in ("photo_360", "photo_flat")
        ] or list(plan.scenes)
        total = len(scenes_to_render)
        t_start = time.monotonic()

        def _log_scene(idx: int, scene_id: str) -> None:
            elapsed = time.monotonic() - t_start
            rem = total - idx
            eta = "ETA 0s" if rem <= 0 else f"ETA ~{format_duration((elapsed / idx) * rem)}"
            print(f"[rough-cut {idx:02d}/{total} | elapsed {format_duration(elapsed)} | {eta}] {scene_id}", flush=True)

        try:
            for idx, raw_scene in enumerate(scenes_to_render, start=1):
                scene = resolve_scene_keyframes(raw_scene, source_root)
                media_path = _resolve_preview_media(scene, source_root)
                if not media_path.exists():
                    raise FileNotFoundError(f"Scene '{scene.id}': media not found at {media_path}")

                n_frames = max(1, int(round(scene.duration * fps)))
                if scene.media_type in ("photo_360", "photo_flat"):
                    frame = load_photo_bgr(media_path)
                    kf = scene.keyframes[0] if scene.keyframes else CameraKeyframe(t=0.0)
                    rendered = (
                        project_view(
                            frame,
                            layout=infer_layout_360(frame),
                            view=ViewSpec(
                                name=scene.id,
                                yaw_deg=kf.yaw,
                                pitch_deg=0.0 if is_360_plan else kf.pitch,
                                fov_deg=100.0 if is_360_plan else kf.fov,
                            ),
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
                    _log_scene(idx, scene.id)
                    continue

                with av.open(str(media_path)) as container:
                    stream = container.streams.video[0]
                    seek_video_stream(container, stream, scene.start)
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
                        pose = interpolate_camera_pose(scene.keyframes, max(0.0, ft - scene.start))
                        if scene.media_type == "video_360":
                            layout = infer_layout_360(src_bgr)
                            p_pitch = 0.0 if is_360_plan else pose.pitch
                            p_fov = 100.0 if is_360_plan else pose.fov
                            rendered = (
                                project_equirect_fast(src_bgr, pose.yaw, p_pitch, p_fov, out_w, out_h)
                                if layout == "equirectangular"
                                else project_view(
                                    src_bgr,
                                    layout=layout,
                                    view=ViewSpec(name=scene.id, yaw_deg=pose.yaw, pitch_deg=p_pitch, fov_deg=p_fov),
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
                _log_scene(idx, scene.id)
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


def render_clip_compass(
    media_path: Path,
    timestamp_sec: float,
    output_path: Path,
    tile_width: int = 480,
) -> Path:
    """Render a 2x2 labeled 360-degree compass grid (0 / +90 / 180 / -90 deg) from a video or photo.

    Automatically uses the sibling `.lrv` proxy when given a `.insv` file for instant rendering.
    """
    resolved = find_proxy_for_media(media_path) or media_path
    if not resolved.exists():
        raise FileNotFoundError(f"Media file not found (and no sibling .lrv proxy): {media_path}")

    is_photo = resolved.suffix.lower() in {".jpg", ".jpeg", ".png", ".insp", ".heic", ".webp"}
    frame_bgr = load_photo_bgr(resolved) if is_photo else extract_video_frame(resolved, max(0.0, timestamp_sec))
    layout = infer_layout_360(frame_bgr)
    tile_h = int(round(tile_width * 9 / 16))

    views = [
        ("FRONT (yaw=0)", 0.0),
        ("RIGHT (yaw=+90)", 90.0),
        ("BACK (yaw=180)", 180.0),
        ("LEFT (yaw=-90)", -90.0),
    ]
    tiles: list[np.ndarray] = []
    for label, yaw in views:
        tile = project_view(
            frame_bgr,
            layout=layout,
            view=ViewSpec(name=label, yaw_deg=yaw, pitch_deg=0.0, fov_deg=100.0),
            out_w=tile_width,
            out_h=tile_h,
        )
        # Draw top banner + left/center/right yaw degree guides (-45, center, +45)
        cv2.rectangle(tile, (0, 0), (tile_width, 28), (0, 0, 0), -1)
        left_yaw = ((yaw - 45.0 + 180.0) % 360.0) - 180.0
        right_yaw = ((yaw + 45.0 + 180.0) % 360.0) - 180.0
        cv2.putText(tile, f"{left_yaw:+.0f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(
            tile,
            label,
            (tile_width // 2 - 75, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            f"{right_yaw:+.0f}",
            (tile_width - 48, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 220, 255),
            1,
            cv2.LINE_AA,
        )
        # Subtle center vertical crosshair
        cv2.line(tile, (tile_width // 2, 28), (tile_width // 2, tile_h), (255, 255, 255), 1)
        tiles.append(tile)

    top_row = np.hstack([tiles[0], tiles[1]])
    bot_row = np.hstack([tiles[2], tiles[3]])
    grid = np.vstack([top_row, bot_row])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return output_path
