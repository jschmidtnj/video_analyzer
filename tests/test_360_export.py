"""Tests for 360-degree equirectangular video export, yaw recentering, HEVC, and Spatial Media V1 metadata."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from video_director.catalog import build_catalog, filter_catalog_360
from video_director.cli import (
    _default_export_dir,
    _parse_chat_export_options,
    _resolve_export_cache_dir,
    app,
)
from video_director.director import build_director_prompt
from video_director.exporter import (
    build_ffmpeg_v360_equirect_filter,
    export_editor_bundle,
)
from video_director.ffmpeg_ops import (
    build_ffmpeg_clip_command,
    encode_args,
    select_video_codec,
)
from video_director.framing import (
    dual_fisheye_to_equirect,
    has_animated_yaw,
    shift_equirect_yaw,
)
from video_director.schemas import (
    DEFAULT_360_RESOLUTION,
    CameraKeyframe,
    EditPlan,
    PlannedScene,
    resolve_resolution,
)
from video_director.spatial_metadata import has_spherical_metadata, inject_spherical_metadata
from video_director.stitcher import Insta360RsStitcher


def _make_equirect_video(path: Path, width: int = 360, height: int = 180, duration: float = 1.0, fps: int = 15) -> None:
    """Create a synthetic equirectangular MP4 with distinct color bands at yaw=-90 (blue), 0 (green), +90 (red)."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, int(width * 0.20) : int(width * 0.30)] = (255, 0, 0)  # Blue at -90 deg
    frame[:, int(width * 0.45) : int(width * 0.55)] = (0, 255, 0)  # Green at 0 deg
    frame[:, int(width * 0.70) : int(width * 0.80)] = (0, 0, 255)  # Red at +90 deg
    img_path = path.with_suffix(".png")
    cv2.imwrite(str(img_path), frame)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-t",
            f"{duration:.2f}",
            "-i",
            str(img_path),
            "-f",
            "lavfi",
            "-t",
            f"{duration:.2f}",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration:.2f}",
            "-af",
            "aformat=channel_layouts=stereo,volume=0.1",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            "-movflags",
            "+faststart",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    img_path.unlink(missing_ok=True)


def test_edit_plan_360_defaults_and_resolution_presets() -> None:
    plan = EditPlan(
        project_name="vr_recap",
        source_dir="/tmp/media",
        projection="360",
        scenes=[
            PlannedScene(
                id="scene_a",
                source_file="VID_001.insv",
                start=0.0,
                end=5.0,
                keyframes=[CameraKeyframe(t=0.0, yaw=45.0, pitch=0.0, fov=90.0)],
            )
        ],
    )
    assert plan.projection == "360"
    assert plan.aspect_ratio == "2:1"
    assert plan.resolution == DEFAULT_360_RESOLUTION == (3840, 1920)

    # Flat scenes are rejected in 360° edit plans
    with pytest.raises(ValidationError, match="360° edit plans only support 360° media"):
        EditPlan(
            project_name="bad_360",
            source_dir="/tmp/media",
            projection="360",
            scenes=[
                PlannedScene(id="flat_vid", source_file="CLIP.mp4", media_type="video_flat", start=0.0, end=4.0),
            ],
        )

    assert resolve_resolution("16:9", "4k", projection="360") == (3840, 1920)
    assert resolve_resolution("16:9", "5.7k", projection="360") == (5760, 2880)
    assert resolve_resolution("2:1", "8k", projection="360") == (7680, 3840)
    assert resolve_resolution("16:9", "1080p", projection="360") == (1920, 960)
    with pytest.raises(ValueError, match="Unsupported 360"):
        resolve_resolution("2:1", "16k", projection="360")


def test_shift_equirect_yaw_and_dual_fisheye_to_equirect() -> None:
    src = np.zeros((180, 360, 3), dtype=np.uint8)
    src[:, 265:275] = (0, 0, 255)  # Red at yaw=+90 deg (x=270)
    src[:, 85:95] = (255, 0, 0)  # Blue at yaw=-90 deg (x=90)
    src[:, 175:185] = (0, 255, 0)  # Green at yaw=0 deg (x=180)

    shifted_right = shift_equirect_yaw(src, yaw_deg=90.0, out_w=360, out_h=180)
    assert tuple(int(c) for c in shifted_right[90, 180]) == (0, 0, 255)

    shifted_left = shift_equirect_yaw(src, yaw_deg=-90.0, out_w=360, out_h=180)
    assert tuple(int(c) for c in shifted_left[90, 180]) == (255, 0, 0)

    # Sub-pixel fractional yaw + downscale works smoothly without errors
    shifted_frac = shift_equirect_yaw(src, yaw_deg=90.35, out_w=240, out_h=120)
    assert shifted_frac.shape == (120, 240, 3)
    assert int(shifted_frac[60, 120, 2]) > 200

    # Dual-fisheye SBS -> equirectangular maps front lens (left half) to yaw=0 and back lens (right half) to yaw=180
    sbs = np.zeros((200, 400, 3), dtype=np.uint8)
    sbs[:, :200] = (0, 220, 0)  # Front lens green
    sbs[:, 200:] = (0, 0, 220)  # Back lens red
    eq_front = dual_fisheye_to_equirect(sbs, out_w=240, out_h=120, yaw_deg=0.0)
    assert eq_front.shape == (120, 240, 3)
    assert int(eq_front[60, 120, 1]) > 180
    eq_back = dual_fisheye_to_equirect(sbs, out_w=240, out_h=120, yaw_deg=180.0)
    assert int(eq_back[60, 120, 2]) > 180


def test_has_animated_yaw_ignores_pitch_fov_and_seam_noise() -> None:
    pitch_only = PlannedScene(
        id="p",
        source_file="a.insv",
        start=0.0,
        end=4.0,
        keyframes=[
            CameraKeyframe(t=0.0, yaw=15.0, pitch=0.0, fov=90.0),
            CameraKeyframe(t=4.0, yaw=15.0, pitch=15.0, fov=105.0),
        ],
    )
    assert not has_animated_yaw(pitch_only)

    seam_tiny = PlannedScene(
        id="s",
        source_file="a.insv",
        start=0.0,
        end=4.0,
        keyframes=[
            CameraKeyframe(t=0.0, yaw=179.95, pitch=0.0, fov=90.0),
            CameraKeyframe(t=4.0, yaw=-179.95, pitch=0.0, fov=90.0),
        ],
    )
    assert not has_animated_yaw(seam_tiny)

    real_pan = PlannedScene(
        id="pan",
        source_file="a.insv",
        start=0.0,
        end=4.0,
        keyframes=[
            CameraKeyframe(t=0.0, yaw=-20.0, pitch=0.0, fov=90.0),
            CameraKeyframe(t=4.0, yaw=40.0, pitch=0.0, fov=90.0),
        ],
    )
    assert has_animated_yaw(real_pan)


def test_codec_selection_and_equirect_ffmpeg_filters(tmp_path: Path) -> None:
    assert select_video_codec("h264_videotoolbox", (3840, 1920)) == "h264_videotoolbox"
    assert select_video_codec("h264_videotoolbox", (5760, 2880)) == "hevc_videotoolbox"
    assert select_video_codec("libx264", (7680, 3840)) == "libx265"

    hevc_hw = encode_args("hevc_videotoolbox", (5760, 2880))
    assert "hevc_videotoolbox" in hevc_hw
    assert "-tag:v" in hevc_hw and "hvc1" in hevc_hw
    assert "65M" in hevc_hw

    hevc_sw = encode_args("libx265", (5760, 2880))
    assert "libx265" in hevc_sw
    assert "-tag:v" in hevc_sw and "hvc1" in hevc_sw

    kf = CameraKeyframe(t=0.0, yaw=35.0, pitch=-20.0, fov=105.0)
    flt = build_ffmpeg_v360_equirect_filter(kf, 3840, 1920)
    assert flt == "v360=input=e:output=e:interp=cubic:w=3840:h=1920:yaw=35.00:pitch=0.00"

    scene_360 = PlannedScene(
        id="s360",
        source_file="VID_1.insv",
        start=1.0,
        end=5.0,
        keyframes=[kf],
        color_grade="underwater",
    )
    cmd = build_ffmpeg_clip_command(
        scene=scene_360,
        input_path=tmp_path / "eq.mp4",
        output_path=tmp_path / "out.mp4",
        resolution=(3840, 1920),
        fps=30.0,
        pre_trimmed=True,
        video_codec="libx264",
        rotate_180=True,
        deshake=True,
        projection="360",
    )
    vf = cmd[cmd.index("-vf") + 1]
    assert "v360=input=e:output=e" in vf
    assert "hflip,vflip," in vf
    assert "deshake" not in vf
    assert "colorbalance" in vf

    scene_flat = PlannedScene(id="sflat", source_file="clip.mp4", media_type="video_flat", start=0.0, end=3.0)
    with pytest.raises(ValueError, match="unsupported in 360° export"):
        build_ffmpeg_clip_command(
            scene=scene_flat,
            input_path=tmp_path / "clip.mp4",
            output_path=tmp_path / "out_flat.mp4",
            resolution=(3840, 1920),
            fps=30.0,
            projection="360",
        )


def test_spatial_metadata_injection_faststart_and_non_faststart(tmp_path: Path) -> None:
    for name, extra_flags in [
        ("faststart.mp4", ["-movflags", "+faststart"]),
        ("moov_end.mp4", []),
    ]:
        mp4 = tmp_path / name
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=320x160:rate=15:duration=0.6",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo:d=0.6",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                *extra_flags,
                str(mp4),
            ],
            check=True,
            capture_output=True,
        )
        assert not has_spherical_metadata(mp4)

        inject_spherical_metadata(mp4)
        assert has_spherical_metadata(mp4)
        size_after_first = mp4.stat().st_size

        # Idempotent re-injection
        inject_spherical_metadata(mp4)
        assert mp4.stat().st_size == size_after_first
        assert has_spherical_metadata(mp4)

        # ffprobe recognizes Spherical Mapping equirectangular side data
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(mp4)],
            check=True,
            capture_output=True,
            text=True,
        )
        streams = json.loads(probe.stdout)["streams"]
        video_stream = next(s for s in streams if s["codec_type"] == "video")
        side_data = video_stream.get("side_data_list") or []
        assert any(
            sd.get("side_data_type") == "Spherical Mapping" and sd.get("projection") == "equirectangular"
            for sd in side_data
        )

        # Full A/V decode succeeds with zero errors (validates stco/co64 offset patching)
        dec = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(mp4), "-f", "null", "-"],
            capture_output=True,
            text=True,
        )
        assert dec.returncode == 0
        assert dec.stderr == ""


def test_export_360_bundle_end_to_end_recenter_and_stitch(tmp_path: Path) -> None:
    src_dir = tmp_path / "media"
    src_dir.mkdir()
    out_dir = tmp_path / "exports_360"

    eq_src = src_dir / "VID_EQ.mp4"
    _make_equirect_video(eq_src, width=360, height=180, duration=1.2, fps=15)

    plan = EditPlan(
        project_name="reef_360",
        source_dir=str(src_dir),
        projection="360",
        resolution=(360, 180),
        fps=15.0,
        scenes=[
            PlannedScene(
                id="static_right",
                source_file="VID_EQ.mp4",
                media_type="video_360",
                start=0.0,
                end=0.8,
                keyframes=[CameraKeyframe(t=0.0, yaw=90.0, pitch=-15.0, fov=95.0)],
                title="Look Right",
            ),
            PlannedScene(
                id="pan_left",
                source_file="VID_EQ.mp4",
                media_type="video_360",
                start=0.0,
                end=0.8,
                keyframes=[
                    CameraKeyframe(t=0.0, yaw=0.0, pitch=0.0, fov=95.0),
                    CameraKeyframe(t=0.8, yaw=-90.0, pitch=0.0, fov=95.0),
                ],
                transition="crossfade",
                title="Guide Left",
            ),
        ],
    )

    result = export_editor_bundle(
        plan=plan,
        output_dir=out_dir,
        video_codec="libx264",
        stitch_final=True,
        workers=1,
    )

    assert len(result.clip_paths) == 2
    for cp in result.clip_paths:
        assert cp.exists()
        assert has_spherical_metadata(cp)

    assert result.stitched_path is not None
    assert result.stitched_path.name == "reef_360_360_stitched.mp4"
    assert result.stitched_path.exists()
    assert has_spherical_metadata(result.stitched_path)

    # Verify Scene 1 (yaw=+90 -> red stripe) is now recentered at forward center (x=180, y=90)
    cap = cv2.VideoCapture(str(result.clip_paths[0]))
    ok, f0 = cap.read()
    cap.release()
    assert ok and f0.shape == (180, 360, 3)
    b, g, r = (int(v) for v in f0[90, 180])
    assert r > 180 and g < 60 and b < 60

    # Verify Scene 2 (animated yaw 0 -> -90) ends centered on blue stripe (-90)
    cap2 = cv2.VideoCapture(str(result.clip_paths[1]))
    frames2 = []
    while True:
        ok2, fr = cap2.read()
        if not ok2:
            break
        frames2.append(fr)
    cap2.release()
    assert frames2
    b_start, g_start, _ = (int(v) for v in frames2[0][90, 180])
    assert g_start > 180 and b_start < 60
    b_end, g_end, _ = (int(v) for v in frames2[-1][90, 180])
    assert b_end > 180 and g_end < 60

    # Manifest & storyboard carry 360° metadata and planned yaw keyframes for downstream agents
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["projection"] == "360"
    assert manifest["spherical_metadata"] is True
    assert manifest["aspect_ratio"] == "2:1"
    assert manifest["resolution"] == [360, 180]
    assert manifest["scenes"][0]["primary_yaw"] == 90.0
    assert len(manifest["scenes"][1]["keyframes"]) == 2

    storyboard = result.storyboard_path.read_text(encoding="utf-8")
    assert "360° equirectangular" in storyboard

    # Post-export contact sheet was generated from forward views
    assert list(out_dir.glob("export_contact_sheet*.jpg"))


def test_export_360_auto_skips_flat_scenes_when_overriding_flat_plan(tmp_path: Path) -> None:
    src_dir = tmp_path / "media"
    src_dir.mkdir()
    plan = EditPlan(
        project_name="mixed_plan",
        source_dir=str(src_dir),
        aspect_ratio="16:9",
        scenes=[
            PlannedScene(id="s360", source_file="VID_001.insv", start=0.0, end=4.0),
            PlannedScene(id="sflat", source_file="CLIP.mp4", media_type="video_flat", start=0.0, end=3.0),
            PlannedScene(id="pflat", source_file="PIC.jpg", media_type="photo_flat", start=0.0, end=2.5),
        ],
    )
    out_dir = tmp_path / "exports" / "360"
    res = export_editor_bundle(
        plan=plan,
        output_dir=out_dir,
        stitcher=Insta360RsStitcher(binary="insta360-rs"),
        projection_override="360",
        dry_run=True,
    )
    assert [p.name for p in res.clip_paths] == ["01_s360.mp4"]
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["projection"] == "360"
    assert manifest["skipped_flat_scenes"] == ["sflat", "pflat"]
    assert len(manifest["scenes"]) == 1
    assert manifest["total_duration"] == 4.0

    # If ALL scenes are flat, 360° export raises a clear ValueError
    all_flat = EditPlan(
        project_name="flat_only",
        source_dir=str(src_dir),
        aspect_ratio="16:9",
        scenes=[PlannedScene(id="only_flat", source_file="CLIP.mp4", media_type="video_flat", start=0.0, end=3.0)],
    )
    with pytest.raises(ValueError, match="requires at least one 360° scene"):
        export_editor_bundle(
            plan=all_flat,
            output_dir=tmp_path / "out_err",
            projection_override="360",
            dry_run=True,
        )


def test_export_360_lock_scene_yaw_override_on_flat_plan(tmp_path: Path) -> None:
    src_dir = tmp_path / "media"
    src_dir.mkdir()
    out_dir = tmp_path / "exports_override"

    plan = EditPlan(
        project_name="flat_to_360",
        source_dir=str(src_dir),
        aspect_ratio="16:9",
        scenes=[
            PlannedScene(
                id="pan_shot",
                source_file="VID_001.insv",
                start=1.0,
                end=5.0,
                keyframes=[
                    CameraKeyframe(t=0.0, yaw=45.0, pitch=10.0, fov=95.0),
                    CameraKeyframe(t=4.0, yaw=120.0, pitch=10.0, fov=95.0),
                ],
            )
        ],
    )
    result = export_editor_bundle(
        plan=plan,
        output_dir=out_dir,
        stitcher=Insta360RsStitcher(binary="insta360-rs"),
        projection_override="360",
        lock_scene_yaw=True,
        resolution_override=(5760, 2880),
        dry_run=True,
    )
    ffmpeg_cmd = result.commands[1]
    assert "hevc_videotoolbox" in ffmpeg_cmd
    assert "hvc1" in ffmpeg_cmd
    vf = ffmpeg_cmd[ffmpeg_cmd.index("-vf") + 1]
    assert vf == "v360=input=e:output=e:interp=cubic:w=5760:h=2880:yaw=45.00:pitch=0.00"

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["projection"] == "360"
    assert manifest["aspect_ratio"] == "2:1"
    assert manifest["resolution"] == [5760, 2880]


def test_director_prompt_360_and_cli_options(tmp_path: Path) -> None:
    schema_file = tmp_path / "schema.json"
    prompt = build_director_prompt(
        catalog_path=tmp_path / "catalog.json",
        output_plan_path=tmp_path / "edit_plan.json",
        creative_prompt="Immersive 360 tour",
        projection="360",
        schema_path=schema_file,
    )
    assert '"projection": "360"' in prompt
    assert '"aspect_ratio": "2:1"' in prompt
    assert "pitch: 0.0" in prompt

    assert _parse_chat_export_options("fast 360", "16:9") == ("dynamic", 5760, None, "360")
    assert _parse_chat_export_options("high 360 5.7k", "16:9") == ("ai", None, (5760, 2880), "360")
    assert _parse_chat_export_options("high 8k", "2:1", default_projection="360") == ("ai", None, (7680, 3840), None)
    assert _parse_chat_export_options("fast flat 1080p", "16:9") == ("dynamic", 5760, (1920, 1080), "flat")

    # CLI export-clips --projection 360 without -o defaults to <plan_dir>/exports/360 and shares exports/.stitch_cache
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    plan_file = run_dir / "edit_plan.json"
    plan = EditPlan(
        project_name="cli_360",
        source_dir=str(src_dir),
        scenes=[
            PlannedScene(id="s1", source_file="VID_1.insv", start=0.0, end=4.0),
            PlannedScene(id="flat_ignored", source_file="CLIP.mp4", media_type="video_flat", start=0.0, end=2.0),
        ],
    )
    plan_file.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    assert _default_export_dir(plan_file, "flat") == run_dir / "exports"
    assert _default_export_dir(plan_file, "360") == run_dir / "exports" / "360"
    assert (
        _resolve_export_cache_dir(plan_file, run_dir / "exports" / "360", "360", None)
        == run_dir / "exports" / ".stitch_cache"
    )

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "export-clips",
            str(plan_file),
            "--projection",
            "360",
            "--resolution",
            "5.7k",
            "--dry-run",
            "--no-audit",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "v360=input=e:output=e" in res.output
    assert "5760" in res.output
    assert "--seam-blend single-band" in res.output
    assert (run_dir / "exports" / "360" / "manifest.json").exists()
    assert (run_dir / "exports" / ".stitch_cache").exists()
    assert not (run_dir / "exports" / "360" / ".stitch_cache").exists()

    # Stitch cache keys differentiate seam_blend modes
    st_single = Insta360RsStitcher()
    st_two = Insta360RsStitcher(seam_blend="two-band")
    assert st_single.seam_blend == "single-band"
    p1, c1, _ = st_single.ensure_stitched(src_dir / "VID_1.insv", tmp_path / "c", start=0.0, duration=4.0, dry_run=True)
    p2, c2, _ = st_two.ensure_stitched(src_dir / "VID_1.insv", tmp_path / "c", start=0.0, duration=4.0, dry_run=True)
    assert p1 != p2
    assert c1 is not None and "--seam-blend" in c1 and "single-band" in c1
    assert c2 is not None and "--seam-blend" in c2 and "two-band" in c2


def test_catalog_360_filtering_and_cli_flag(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    samples = [
        {"file": "VID_360.insv", "type": "video_360", "duration": 10.0, "summary": "360 video."},
        {"file": "IMG_360.insp", "type": "photo_360", "summary": "360 photo."},
        {"file": "CLIP_FLAT.mp4", "type": "video_flat", "duration": 8.0, "summary": "Flat video."},
        {"file": "PIC_FLAT.jpg", "type": "photo_flat", "summary": "Flat photo."},
    ]
    for s in samples:
        stem = Path(s["file"]).stem
        (media_dir / f"{stem}_analysis.json").write_text(json.dumps(s), encoding="utf-8")

    full_cat = build_catalog(media_dir)
    assert full_cat.clip_count == 4
    assert full_cat.total_duration_sec == 18.0

    only_360 = build_catalog(media_dir, only_360=True)
    assert only_360.clip_count == 2
    assert only_360.total_duration_sec == 10.0
    assert {e.file for e in only_360.entries} == {"VID_360.insv", "IMG_360.insp"}

    filtered = filter_catalog_360(full_cat)
    assert filtered.clip_count == 2
    assert filtered.total_duration_sec == 10.0
    assert {e.file for e in filtered.entries} == {"VID_360.insv", "IMG_360.insp"}

    out_cat = tmp_path / "cat360.json"
    runner = CliRunner()
    res = runner.invoke(app, ["build-catalog", str(media_dir), "-o", str(out_cat), "--only-360"])
    assert res.exit_code == 0, res.output
    loaded = json.loads(out_cat.read_text(encoding="utf-8"))
    assert loaded["clip_count"] == 2
    assert {e["file"] for e in loaded["entries"]} == {"VID_360.insv", "IMG_360.insp"}
