"""Unit tests for the separated video_director package."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from video_director.catalog import build_catalog, build_catalog_index, inspect_catalog_clips
from video_director.director import build_director_prompt, build_director_tools
from video_director.exporter import (
    build_ffmpeg_v360_filter,
    build_ffmpeg_xfade_command,
    export_editor_bundle,
)
from video_director.framing import (
    apply_headroom_bias,
    has_animated_keyframes,
    interpolate_camera_pose,
    load_export_hints,
    synthesize_tracking_keyframes,
)
from video_director.schemas import CameraKeyframe, EditPlan, PlannedScene
from video_director.stitcher import Insta360RsStitcher


def test_edit_plan_defaults_and_validation() -> None:
    plan = EditPlan(
        project_name="trip_recap",
        source_dir="/tmp/videos",
        aspect_ratio="16:9",
        scenes=[
            PlannedScene(
                id="opening_beach",
                source_file="VID_001.insv",
                start=2.0,
                end=8.5,
                keyframes=[
                    CameraKeyframe(t=4.0, yaw=30.0, pitch=-5.0, fov=95.0),
                    CameraKeyframe(t=0.0, yaw=10.0, pitch=0.0, fov=90.0),
                ],
                title="Coastline",
            ),
            PlannedScene(
                id="sunset_photo",
                source_file="IMG_001.insp",
                media_type="photo_360",
                start=0.0,
                end=4.0,
            ),
        ],
    )
    assert plan.resolution == (1920, 1080)
    assert plan.total_duration == 10.5
    # Keyframes are automatically sorted by timestamp
    assert [k.t for k in plan.scenes[0].keyframes] == [0.0, 4.0]

    with pytest.raises(ValidationError):
        PlannedScene(id="bad", source_file="VID_001.insv", start=10.0, end=5.0)


def test_build_catalog_sorts_and_summarizes(tmp_path: Path) -> None:
    sample_b = {
        "file": "VID_B.insv",
        "proxy_file": "LRV_B.lrv",
        "type": "video_360",
        "captured_at": "2026-12-05T10:00:00Z",
        "resolution": [1664, 832],
        "duration": 20.0,
        "fps": 29.97,
        "summary": "Beach walk.",
        "tags": ["beach"],
        "segments": [
            {
                "start": 0.0,
                "end": 10.0,
                "description": "Walking along shore.",
                "motion": 0.3,
                "stability": 0.8,
                "sharpness": 0.7,
                "brightness": 0.6,
                "objects": [
                    {
                        "label": "palm tree",
                        "positions": [{"start": 0.0, "end": 5.0, "yaw": -80.0, "pitch": 15.0, "w": 20.0, "h": 40.0}],
                    },
                    {
                        "label": "person",
                        "facing_camera": True,
                        "positions": [{"start": 0.0, "end": 10.0, "yaw": 12.5, "pitch": -4.0, "w": 35.0, "h": 60.0}],
                    },
                ],
            }
        ],
    }
    sample_a = {
        "file": "VID_A.insv",
        "type": "video_360",
        "captured_at": "2026-12-04T08:00:00Z",
        "resolution": [1664, 832],
        "duration": 15.0,
        "summary": "Airport arrival.",
        "tags": ["airport"],
    }
    (tmp_path / "VID_B_analysis.json").write_text(json.dumps(sample_b), encoding="utf-8")
    (tmp_path / "VID_A_analysis.json").write_text(json.dumps(sample_a), encoding="utf-8")

    catalog = build_catalog(tmp_path)
    assert catalog.clip_count == 2
    assert catalog.total_duration_sec == 35.0
    assert [e.file for e in catalog.entries] == ["VID_A.insv", "VID_B.insv"]
    # Person facing camera is prioritized first
    seg_objs = catalog.entries[1].segments[0].key_objects
    assert seg_objs[0].label == "person"
    assert seg_objs[0].yaw == 12.5


def test_director_prompt_includes_schema_and_brief(tmp_path: Path) -> None:
    schema_file = tmp_path / "edit_plan_schema.json"
    prompt = build_director_prompt(
        catalog_path=tmp_path / "catalog.json",
        catalog_index_path=tmp_path / "catalog_index.json",
        output_plan_path=tmp_path / "edit_plan.json",
        creative_prompt="Upbeat 90s travel highlight reel",
        target_duration_sec=90,
        aspect_ratio="16:9",
        project_name="trip_recap",
        schema_path=schema_file,
    )
    assert "Upbeat 90s travel highlight reel" in prompt
    assert "catalog_index.json" in prompt
    assert str(schema_file) in prompt
    assert schema_file.exists()
    assert "PlannedScene" in schema_file.read_text(encoding="utf-8")


def test_export_editor_bundle_dry_run_and_stitch_cache(tmp_path: Path) -> None:
    src_dir = tmp_path / "media"
    src_dir.mkdir()
    out_dir = tmp_path / "exports"

    plan = EditPlan(
        project_name="demo_recap",
        prompt="Short trip recap",
        source_dir=str(src_dir),
        aspect_ratio="16:9",
        music_mood="upbeat tropical acoustic",
        scenes=[
            PlannedScene(
                id="car_intro",
                source_file="VID_001.insv",
                start=1.0,
                end=6.0,
                keyframes=[CameraKeyframe(t=0.0, yaw=15.0, pitch=-10.0, fov=95.0)],
                title="Arrival",
                narration="Arriving at dusk.",
            ),
            PlannedScene(
                id="flat_clip",
                source_file="CLIP_002.mp4",
                media_type="video_flat",
                start=0.0,
                end=4.0,
                transition="crossfade",
            ),
        ],
    )

    result = export_editor_bundle(
        plan=plan,
        output_dir=out_dir,
        stitcher=Insta360RsStitcher(binary="insta360-rs"),
        dry_run=True,
    )

    assert len(result.clip_paths) == 2
    assert result.clip_paths[0].name == "01_car_intro.mp4"
    assert result.clip_paths[1].name == "02_flat_clip.mp4"
    assert result.manifest_path.exists()
    assert result.storyboard_path.exists()

    # Command 0: insta360-rs export-video (interval-trimmed), Command 1: ffmpeg v360 reframe, Command 2: ffmpeg flat trim
    assert Path(result.commands[0][0]).name == "insta360-rs"
    assert "export-video" in result.commands[0]
    assert "--start" in result.commands[0]
    assert "--duration" in result.commands[0]
    assert Path(result.commands[1][0]).name == "ffmpeg"
    assert build_ffmpeg_v360_filter(plan.scenes[0].keyframes[0], 1920, 1080) in result.commands[1]
    assert Path(result.commands[2][0]).name == "ffmpeg"

    storyboard = result.storyboard_path.read_text(encoding="utf-8")
    assert "01_car_intro.mp4" in storyboard
    assert "Arriving at dusk." in storyboard


def test_catalog_index_and_inspect_clips(tmp_path: Path) -> None:
    sample = {
        "file": "VID_001.insv",
        "type": "video_360",
        "captured_at": "2026-12-05T10:00:00Z",
        "resolution": [1664, 832],
        "duration": 12.0,
        "summary": "Coastal overlook.",
        "tags": ["ocean"],
        "segments": [
            {
                "start": 0.0,
                "end": 6.0,
                "description": "Wide ocean view.",
                "motion": 0.2,
                "stability": 0.9,
                "sharpness": 0.85,
                "brightness": 0.7,
                "objects": [],
            }
        ],
    }
    (tmp_path / "VID_001_analysis.json").write_text(json.dumps(sample), encoding="utf-8")
    cat = build_catalog(tmp_path)
    idx = build_catalog_index(cat)
    assert idx.clip_count == 1
    assert idx.entries[0].max_sharpness == 0.85
    assert idx.entries[0].avg_stability == 0.9
    matched = inspect_catalog_clips(cat, ["VID_001"])
    assert len(matched) == 1
    assert matched[0].file == "VID_001.insv"


def test_keyframe_interpolation_and_xfade_command(tmp_path: Path) -> None:
    # Shortest-arc yaw wrap across +/-180 boundary
    kfs = [
        CameraKeyframe(t=0.0, yaw=170.0, pitch=0.0, fov=90.0),
        CameraKeyframe(t=4.0, yaw=-170.0, pitch=-10.0, fov=100.0),
    ]
    mid = interpolate_camera_pose(kfs, 2.0)
    assert abs(abs(mid.yaw) - 180.0) < 1e-3
    assert abs(mid.pitch - (-5.0)) < 1e-3
    assert abs(mid.fov - 95.0) < 1e-3

    scene = PlannedScene(id="pan_shot", source_file="VID_1.insv", start=0.0, end=4.0, keyframes=kfs)
    assert has_animated_keyframes(scene)

    cmd = build_ffmpeg_xfade_command(
        clip_paths=[tmp_path / "01.mp4", tmp_path / "02.mp4"],
        scenes=[
            PlannedScene(id="s1", source_file="a.insv", start=0.0, end=4.0, transition="cut"),
            PlannedScene(id="s2", source_file="b.insv", start=0.0, end=4.0, transition="crossfade"),
        ],
        output_path=tmp_path / "stitched.mp4",
    )
    assert "-filter_complex" in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "xfade=transition=fade" in fc
    assert "acrossfade" in fc
    assert "loudnorm" in fc


def test_headroom_bias_and_auto_tracking_keyframes(tmp_path: Path) -> None:
    p, f = apply_headroom_bias(pitch=-10.0, fov=95.0, obj_height_deg=70.0, label="person")
    assert p > -10.0
    assert f >= 95.0

    # Non-person objects are untouched
    p2, f2 = apply_headroom_bias(pitch=-10.0, fov=95.0, obj_height_deg=70.0, label="car")
    assert (p2, f2) == (-10.0, 95.0)

    analysis = {
        "file": "VID_TRACK.insv",
        "type": "video_360",
        "resolution": [1664, 832],
        "duration": 10.0,
        "summary": "Walking.",
        "segments": [
            {
                "start": 0.0,
                "end": 10.0,
                "description": "Person walking.",
                "motion": 0.2,
                "stability": 0.9,
                "sharpness": 0.8,
                "brightness": 0.6,
                "objects": [
                    {
                        "label": "person",
                        "positions": [
                            {"start": 1.0, "end": 2.0, "yaw": 10.0, "pitch": -12.0, "w": 40.0, "h": 65.0},
                            {"start": 3.0, "end": 4.0, "yaw": 20.0, "pitch": -10.0, "w": 40.0, "h": 65.0},
                            {"start": 5.0, "end": 6.0, "yaw": 30.0, "pitch": -8.0, "w": 40.0, "h": 65.0},
                        ],
                    }
                ],
            }
        ],
    }
    (tmp_path / "VID_TRACK_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    scene = PlannedScene(
        id="track_test",
        source_file="VID_TRACK.insv",
        start=1.0,
        end=6.0,
        track_object="person",
    )
    kfs = synthesize_tracking_keyframes(scene, tmp_path)
    assert len(kfs) == 2
    assert kfs[0].yaw < kfs[-1].yaw
    assert kfs[0].pitch > -12.0  # headroom bias applied


def test_native_director_tools(tmp_path: Path) -> None:
    sample = {
        "file": "VID_BEACH.insv",
        "type": "video_360",
        "resolution": [1664, 832],
        "duration": 15.0,
        "summary": "Golden hour sunset on the beach.",
        "tags": ["beach", "sunset"],
        "segments": [
            {
                "start": 0.0,
                "end": 10.0,
                "description": "Waves rolling onto sand.",
                "motion": 0.2,
                "stability": 0.92,
                "sharpness": 0.88,
                "brightness": 0.7,
                "objects": [],
            }
        ],
    }
    (tmp_path / "VID_BEACH_analysis.json").write_text(json.dumps(sample), encoding="utf-8")
    (tmp_path / "VID_BEACH.insv").write_bytes(b"stub")
    catalog = build_catalog(tmp_path)
    plan_out = tmp_path / "edit_plan.json"
    search_catalog, inspect_clips, save_edit_plan = build_director_tools(catalog, plan_out, check_files=True)

    found = json.loads(search_catalog(query="sunset beach", min_sharpness=0.8))
    assert len(found) == 1
    assert found[0]["file"] == "VID_BEACH.insv"

    inspected = json.loads(inspect_clips(["VID_BEACH.insv"]))
    assert len(inspected) == 1
    assert inspected[0]["segments"][0]["sharpness"] == 0.88

    # Bad JSON returns validation error cleanly
    err_msg = save_edit_plan('{"project_name": "x", "source_dir": ".", "scenes": []}')
    assert "VALIDATION ERROR" in err_msg

    # Valid plan writes to disk
    valid_plan = EditPlan(
        project_name="beach_cut",
        source_dir=str(tmp_path),
        scenes=[PlannedScene(id="s1", source_file="VID_BEACH.insv", start=0.0, end=5.0)],
    )
    ok_msg = save_edit_plan(valid_plan.model_dump_json())
    assert ok_msg.startswith("OK:")
    assert plan_out.exists()


def test_export_hints_from_analysis_json(tmp_path: Path) -> None:
    analysis = {
        "file": "VID_LONG.insv",
        "type": "video_360",
        "resolution": [1664, 832],
        "duration": 900.0,
        "summary": "Long bumpy vehicle ride.",
        "export_hints": {
            "stabilization": "off",
            "rotate_180": True,
            "roll_deg": -5.0,
            "reason": "Long vehicle recording gyro drift",
        },
        "segments": [],
    }
    (tmp_path / "VID_LONG_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    scene = PlannedScene(id="ride", source_file="VID_LONG.insv", start=300.0, end=306.0)
    hints = load_export_hints(scene, tmp_path)
    assert hints.stabilization == "off"
    assert hints.rotate_180 is True
    assert hints.roll_deg == -5.0

    plan = EditPlan(project_name="hints_test", source_dir=str(tmp_path), scenes=[scene])
    res = export_editor_bundle(plan, tmp_path / "out", dry_run=True)
    # Stitch command uses stabilization=off from export_hints
    assert "--stabilization" in res.commands[0]
    assert res.commands[0][res.commands[0].index("--stabilization") + 1] == "off"
    # FFmpeg command includes hflip,vflip and roll=-5.00
    vf_idx = res.commands[1].index("-vf")
    assert "hflip,vflip," in res.commands[1][vf_idx + 1]
    assert "roll=-5.00" in res.commands[1][vf_idx + 1]


def test_single_subject_track_lock_and_clean_range(tmp_path: Path) -> None:
    from video_analyzer.segments import SegmentAccumulator, compute_clean_range

    # Multiple people in the same segment: tracker must lock onto the primary facing_camera person
    # and NOT jump to the background passerby at yaw=-150.
    analysis = {
        "file": "VID_MULTI.insv",
        "type": "video_360",
        "resolution": [1664, 832],
        "duration": 10.0,
        "summary": "Walk with passerby.",
        "segments": [
            {
                "start": 0.0,
                "end": 10.0,
                "description": "Walking.",
                "motion": 0.2,
                "stability": 0.9,
                "sharpness": 0.8,
                "brightness": 0.6,
                "clean_range": [2.0, 8.0],
                "objects": [
                    {
                        "label": "person",
                        "prominence": "background",
                        "facing_camera": False,
                        "positions": [
                            {"start": 1.0, "end": 5.0, "yaw": -150.0, "pitch": 0.0, "w": 20.0, "h": 30.0},
                        ],
                    },
                    {
                        "label": "person",
                        "prominence": "primary",
                        "facing_camera": True,
                        "positions": [
                            {"start": 1.0, "end": 3.0, "yaw": 12.0, "pitch": -8.0, "w": 45.0, "h": 65.0},
                            {"start": 3.0, "end": 6.0, "yaw": 18.0, "pitch": -8.0, "w": 45.0, "h": 65.0},
                        ],
                    },
                ],
            }
        ],
    }
    (tmp_path / "VID_MULTI_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    scene = PlannedScene(id="multi", source_file="VID_MULTI.insv", start=1.0, end=6.0, track_object="person")
    kfs = synthesize_tracking_keyframes(scene, tmp_path)
    assert all(0.0 <= k.yaw <= 30.0 for k in kfs)

    # compute_clean_range trims blurry/high-motion edges
    acc = SegmentAccumulator(index=0, start_sec=0.0, end_sec=10.0)
    acc.sub_windows = [
        (0.0, 2.0, 0.85, 0.2),  # blurry handoff start
        (2.0, 4.0, 0.20, 0.8),
        (4.0, 6.0, 0.22, 0.82),
        (6.0, 8.0, 0.18, 0.78),
        (8.0, 10.0, 0.90, 0.15),  # blurry end
    ]
    assert compute_clean_range(acc) == [2.0, 8.0]


def test_ken_burns_frame_and_schema() -> None:
    import numpy as np

    from video_director.exporter import render_ken_burns_frame

    scene = PlannedScene(
        id="still_kb",
        source_file="IMG_001.jpg",
        media_type="photo_flat",
        start=0.0,
        end=4.0,
        ken_burns="zoom_in",
    )
    assert scene.ken_burns == "zoom_in"

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[200:500, 400:900] = (40, 120, 220)
    for mode in ("zoom_in", "zoom_out", "pan_left", "pan_right"):
        f0 = render_ken_burns_frame(img, 640, 360, mode, 0.0)
        f1 = render_ken_burns_frame(img, 640, 360, mode, 1.0)
        assert f0.shape == (360, 640, 3)
        assert f1.shape == (360, 640, 3)
        assert not np.array_equal(f0, f1)


def test_format_agy_stream_event_tool_details() -> None:
    from video_director.director import _format_agy_stream_event

    init_line = json.dumps(
        {
            "event": "init",
            "conversation_id": "abc-123",
            "init": {"model": "gemini-4-neon"},
        }
    )
    assert _format_agy_stream_event(init_line) == "[agy init] conversation=abc-123 model=gemini-4-neon"

    read_active = json.dumps(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "read_file",
                "tool_info": {
                    "name": "read_file",
                    "parameters": {"Path": "/tmp/catalog_index.json", "StartLine": 1, "EndLine": 800},
                },
            },
        }
    )
    assert (
        _format_agy_stream_event(read_active) == "[agy #2] tool [ACTIVE] — read_file /tmp/catalog_index.json (L1-800)"
    )

    read_done = json.dumps(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "read_file",
                "duration_seconds": 0.42,
                "tool_info": {
                    "name": "read_file",
                    "parameters": {"Path": "/tmp/catalog_index.json", "StartLine": 1, "EndLine": 800},
                    "output": "800 lines, 42100 bytes",
                },
            },
        }
    )
    assert _format_agy_stream_event(read_done) == (
        "[agy #2] tool [DONE] (0.4s) — read_file /tmp/catalog_index.json (L1-800) -> 800 lines, 42100 bytes"
    )

    cmd_active = json.dumps(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 5,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {
                    "name": "run_command",
                    "parameters": {"CommandLine": "poetry run video-director inspect-clips cat.json VID_001.insv"},
                },
            },
        }
    )
    assert _format_agy_stream_event(cmd_active) == (
        "[agy #5] tool [ACTIVE] — run_command: poetry run video-director inspect-clips cat.json VID_001.insv"
    )

    think_done = json.dumps(
        {
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "DONE",
                "step_type": "agent_response",
                "duration_seconds": 2.54,
                "usage": {"thinking_tokens": 63, "output_tokens": 106},
            },
        }
    )
    assert _format_agy_stream_event(think_done) == "[agy #1] model [DONE] (2.5s) — 63 think, 106 out tok"

    from video_director.director import _parse_agy_stream_event

    delta_line = json.dumps(
        {
            "event": "step_update",
            "step_update": {"step_index": 3, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "Hello "},
        }
    )
    assert _parse_agy_stream_event(delta_line) == ("Hello ", True)


def test_v360_explicit_vfov_and_high_quality_defaults(tmp_path: Path) -> None:
    from video_director.exporter import Insta360RsStitcher, build_ffmpeg_v360_filter

    # 16:9 with h_fov=104 must compute v_fov ~71.50 (NOT default to 90!)
    vf = build_ffmpeg_v360_filter(CameraKeyframe(t=0.0, yaw=10.0, pitch=-5.0, fov=104.0), 1920, 1080)
    assert "h_fov=104.00:v_fov=71.51:" in vf

    # Highest-quality export defaults (flow-state keeps yaw aligned 1:1 with .lrv previews)
    st = Insta360RsStitcher()
    assert st.stabilization == "flow-state"
    assert st.stitching_optimization == "ai"
    assert st.width is None

    # Export hints stabilization=off automatically enables FFmpeg deshake
    analysis = {
        "file": "VID_SHAKE.insv",
        "type": "video_360",
        "resolution": [1664, 832],
        "duration": 20.0,
        "summary": "Bumpy ride.",
        "export_hints": {"stabilization": "off", "rotate_180": True},
        "segments": [],
    }
    (tmp_path / "VID_SHAKE_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    scene = PlannedScene(id="bumpy", source_file="VID_SHAKE.insv", start=2.0, end=8.0)
    plan = EditPlan(project_name="deshake_test", source_dir=str(tmp_path), scenes=[scene])
    res = export_editor_bundle(plan, tmp_path / "out", dry_run=True)
    vf_idx = res.commands[1].index("-vf")
    assert "deshake=rx=16:ry=16:edge=mirror" in res.commands[1][vf_idx + 1]


def test_tracking_deadzone_and_rate_limit(tmp_path: Path) -> None:
    # Tiny jitter (<=12 deg yaw, <=8 deg pitch) should collapse to a single rock-steady keyframe
    analysis = {
        "file": "VID_JITTER.insv",
        "type": "video_360",
        "resolution": [1664, 832],
        "duration": 10.0,
        "summary": "Standing person.",
        "segments": [
            {
                "start": 0.0,
                "end": 10.0,
                "description": "Standing.",
                "motion": 0.1,
                "sharpness": 0.9,
                "objects": [
                    {
                        "label": "person",
                        "prominence": "primary",
                        "facing_camera": True,
                        "positions": [
                            {"start": 0.0, "end": 2.0, "yaw": 10.0, "pitch": 0.0, "w": 20.0, "h": 30.0},
                            {"start": 2.0, "end": 4.0, "yaw": 14.0, "pitch": 2.0, "w": 20.0, "h": 30.0},
                            {"start": 4.0, "end": 6.0, "yaw": 11.0, "pitch": -1.0, "w": 20.0, "h": 30.0},
                        ],
                    }
                ],
            }
        ],
    }
    (tmp_path / "VID_JITTER_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    scene = PlannedScene(id="steady", source_file="VID_JITTER.insv", start=0.0, end=6.0, track_object="person")
    kfs = synthesize_tracking_keyframes(scene, tmp_path)
    assert len(kfs) == 1
    assert 10.0 <= kfs[0].yaw <= 14.0


def test_resolution_presets_and_bitrate_scaling(tmp_path: Path) -> None:
    from video_director.schemas import resolve_resolution

    assert resolve_resolution("16:9", "720p") == (1280, 720)
    assert resolve_resolution("16:9", "1080p") == (1920, 1080)
    assert resolve_resolution("16:9", "1440p") == (2560, 1440)
    assert resolve_resolution("16:9", "4k") == (3840, 2160)
    assert resolve_resolution("9:16", "4k") == (2160, 3840)
    assert resolve_resolution("1:1", "1440p") == (1440, 1440)

    scene = PlannedScene(id="uhd", source_file="VID_UHD.insv", start=0.0, end=5.0)
    plan = EditPlan(project_name="uhd_test", source_dir=str(tmp_path), scenes=[scene])
    res = export_editor_bundle(
        plan, tmp_path / "out", resolution_override=(3840, 2160), video_codec="h264_videotoolbox", dry_run=True
    )
    ff_cmd = res.commands[1]
    assert "w=3840:h=2160" in ff_cmd[ff_cmd.index("-vf") + 1]
    assert ff_cmd[ff_cmd.index("-b:v") + 1] == "40M"


def test_director_cli_smoke_and_validation(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from video_director.cli import app

    runner = CliRunner()

    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    assert "export-clips" in help_res.output
    assert "plan-edit" in help_res.output

    # Create a minimal plan and verify validate-plan + export-clips --dry-run + invalid --resolution
    media = tmp_path / "VID_CLI.insv"
    media.write_bytes(b"stub")
    plan = EditPlan(
        project_name="cli_smoke",
        source_dir=str(tmp_path),
        scenes=[PlannedScene(id="clip_a", source_file="VID_CLI.insv", start=0.0, end=4.0)],
    )
    plan_file = tmp_path / "edit_plan.json"
    plan_file.write_text(plan.model_dump_json(indent=2), encoding="utf-8")

    val_res = runner.invoke(app, ["validate-plan", str(plan_file)])
    assert val_res.exit_code == 0
    assert "Plan is valid." in val_res.output

    dry_res = runner.invoke(
        app,
        ["export-clips", str(plan_file), "-o", str(tmp_path / "exp"), "--resolution", "4k", "--dry-run"],
    )
    assert dry_res.exit_code == 0
    assert "w=3840:h=2160" in dry_res.output

    bad_res = runner.invoke(
        app,
        ["export-clips", str(plan_file), "-o", str(tmp_path / "exp"), "--resolution", "8k", "--dry-run"],
    )
    assert bad_res.exit_code == 2
    assert "Unsupported resolution preset" in bad_res.output


def test_chat_command_help_and_export_parser(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from video_director.cli import _parse_chat_export_args, app

    assert _parse_chat_export_args("", "16:9") == ("dynamic", 5760, None)
    assert _parse_chat_export_args("fast", "16:9") == ("dynamic", 5760, None)
    assert _parse_chat_export_args("low 1440p", "16:9") == ("dynamic", 5760, (2560, 1440))
    assert _parse_chat_export_args("high", "16:9") == ("ai", None, None)
    assert _parse_chat_export_args("full 4k", "9:16") == ("ai", None, (2160, 3840))
    with pytest.raises(ValueError, match="Unknown export option"):
        _parse_chat_export_args("ultra", "16:9")

    # Smoke test interactive loop: load existing plan, run /scenes, then /quit
    media = tmp_path / "VID_CHAT.insv"
    media.write_bytes(b"stub")
    cat_file = tmp_path / "catalog.json"
    cat_file.write_text(build_catalog(tmp_path).model_dump_json(indent=2), encoding="utf-8")
    plan_file = tmp_path / "edit_plan.json"
    plan_file.write_text(
        EditPlan(
            project_name="chat_test",
            source_dir=str(tmp_path),
            scenes=[PlannedScene(id="intro", source_file="VID_CHAT.insv", start=0.0, end=5.0)],
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["chat", str(tmp_path), "--name", "chat_test", "--catalog", str(cat_file), "--plan", str(plan_file)],
        input="/scenes\n/quit\n",
    )
    assert res.exit_code == 0, res.output
    assert "intro" in res.output
    assert "Goodbye!" in res.output


def test_compact_catalog_index_and_inspect_formatting(tmp_path: Path) -> None:
    from video_director.catalog import MediaCatalogIndex, format_inspected_clips, serialize_catalog_index

    analysis = {
        "file": "VID_COMPACT.insv",
        "type": "video_360",
        "duration": 10.0,
        "summary": "Beach walk.",
        "segments": [
            {
                "start": 0.0,
                "end": 10.0,
                "description": "Walking.",
                "sharpness": 0.85,
                "clean_range": [1.0, 9.0],
                "objects": [
                    {
                        "label": "person",
                        "prominence": "primary",
                        "positions": [{"start": 1.0, "end": 5.0, "yaw": 10.0, "pitch": 0.0}],
                    },
                    {
                        "label": "car",
                        "prominence": "background",
                        "positions": [{"start": 1.0, "end": 5.0, "yaw": -90.0, "pitch": 0.0}],
                    },
                ],
            }
        ],
    }
    (tmp_path / "VID_COMPACT_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    cat = build_catalog(tmp_path)
    idx = build_catalog_index(cat)
    compact_idx = serialize_catalog_index(idx)
    # Valid JSON and compact (under 10 lines for 1 clip)
    assert len(compact_idx.splitlines()) <= 10
    parsed_idx = MediaCatalogIndex.model_validate_json(compact_idx)
    assert parsed_idx.clip_count == 1

    # Compact inspect omits background objects by default, includes them with include_background=True
    compact_insp = format_inspected_clips(cat.entries)
    assert '"prominence":"primary"' in compact_insp
    assert '"prominence":"background"' not in compact_insp
    assert '"prominence":"background"' in format_inspected_clips(cat.entries, include_background=True)

    # max_segments caps long clips to top-scoring segments in chronological order
    long_analysis = {
        "file": "VID_LONG2.insv",
        "type": "video_360",
        "duration": 40.0,
        "summary": "Long clip.",
        "segments": [
            {"start": float(i * 4), "end": float((i + 1) * 4), "description": f"Seg {i}", "sharpness": 0.5 + 0.04 * i}
            for i in range(10)
        ],
    }
    (tmp_path / "VID_LONG2_analysis.json").write_text(json.dumps(long_analysis), encoding="utf-8")
    cat2 = build_catalog(tmp_path)
    capped = json.loads(format_inspected_clips(inspect_catalog_clips(cat2, ["VID_LONG2.insv"]), max_segments=3))
    assert capped[0]["segments_omitted"] == 7
    assert len(capped[0]["segments"]) == 3
    assert [s["start"] for s in capped[0]["segments"]] == sorted(s["start"] for s in capped[0]["segments"])

    # Auto-budgeting caps segments per clip when inspecting large batches so tool output doesn't truncate
    batch_parsed = json.loads(format_inspected_clips([cat2.entries[-1]] * 9))
    assert all(len(c["segments"]) == 2 for c in batch_parsed)


def test_start_end_object_trajectory_and_peek_compass(tmp_path: Path) -> None:
    import cv2
    import numpy as np
    from typer.testing import CliRunner

    from video_director.cli import app
    from video_director.preview import render_clip_compass

    # Moving subject across a segment must populate start_yaw/end_yaw alongside median yaw
    analysis = {
        "file": "VID_MOVE.insv",
        "type": "video_360",
        "duration": 10.0,
        "summary": "Person walking across.",
        "segments": [
            {
                "start": 0.0,
                "end": 10.0,
                "description": "Walking.",
                "sharpness": 0.9,
                "objects": [
                    {
                        "label": "person",
                        "prominence": "primary",
                        "positions": [
                            {"start": 0.0, "end": 3.0, "yaw": -20.0, "pitch": -4.0, "w": 30.0, "h": 50.0},
                            {"start": 3.0, "end": 6.0, "yaw": 10.0, "pitch": -2.0, "w": 30.0, "h": 50.0},
                            {"start": 6.0, "end": 10.0, "yaw": 45.0, "pitch": 2.0, "w": 30.0, "h": 50.0},
                        ],
                    }
                ],
            }
        ],
    }
    (tmp_path / "VID_MOVE_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    cat = build_catalog(tmp_path)
    hint = cat.entries[0].segments[0].key_objects[0]
    assert hint.yaw == 10.0
    assert hint.start_yaw == -20.0
    assert hint.end_yaw == 45.0
    assert hint.start_pitch == -4.0
    assert hint.end_pitch == 2.0

    # render_clip_compass + peek-clip CLI on a synthetic equirectangular 360 photo
    photo = tmp_path / "IMG_360.jpg"
    equirect = np.full((256, 512, 3), (80, 140, 200), dtype=np.uint8)
    cv2.imwrite(str(photo), equirect)
    out_jpg = tmp_path / "compass.jpg"
    res_path = render_clip_compass(photo, timestamp_sec=0.0, output_path=out_jpg, tile_width=240)
    assert res_path.exists()
    grid = cv2.imread(str(res_path))
    assert grid is not None
    assert grid.shape == (2 * int(round(240 * 9 / 16)), 480, 3)

    runner = CliRunner()
    cli_out = tmp_path / "cli_compass.jpg"
    cli_res = runner.invoke(app, ["peek-clip", str(photo), "-o", str(cli_out), "--width", "240"])
    assert cli_res.exit_code == 0, cli_res.output
    assert cli_out.exists()

    # Batch peek-clip with @timestamp specs writes one JPEG per spec into output dir
    batch_dir = tmp_path / "peeks"
    batch_res = runner.invoke(
        app,
        ["peek-clip", f"{photo}@0", f"{photo}@1.5", "-o", str(batch_dir), "--width", "240"],
    )
    assert batch_res.exit_code == 0, batch_res.output
    assert (batch_dir / "peek_IMG_360_t0.jpg").exists()
    assert (batch_dir / "peek_IMG_360_t2.jpg").exists()

    # _resolve_preview_media must auto-discover sibling LRV proxy when scene.proxy_file is omitted
    from video_director.preview import _resolve_preview_media

    insv = tmp_path / "VID_20261205_150428_00_003.insv"
    lrv = tmp_path / "LRV_20261205_150428_11_003.lrv"
    insv.write_bytes(b"insv")
    lrv.write_bytes(b"lrv")
    sc = PlannedScene(id="s", source_file=insv.name, start=0.0, end=5.0)
    assert _resolve_preview_media(sc, tmp_path) == lrv


def test_smooth_tracking_eliminates_oscillation_and_catmull_rom() -> None:
    from video_director.framing import _smooth_and_rate_limit_keyframes

    # 21 oscillating 3-fps samples drifting from yaw=0 -> 30 with +/-5 deg jitter
    noisy = [(i * 0.33, i * 1.5 + (5.0 if i % 2 == 0 else -5.0), -4.0, 95.0) for i in range(21)]
    fitted = _smooth_and_rate_limit_keyframes(noisy)
    assert len(fitted) == 2
    assert fitted[0].yaw < fitted[1].yaw

    # 3-keyframe Catmull-Rom interpolation passes cleanly through midpoint without wrap glitches
    kfs = [
        CameraKeyframe(t=0.0, yaw=170.0, pitch=0.0, fov=90.0),
        CameraKeyframe(t=3.0, yaw=-175.0, pitch=5.0, fov=95.0),
        CameraKeyframe(t=6.0, yaw=-160.0, pitch=0.0, fov=90.0),
    ]
    mid = interpolate_camera_pose(kfs, 3.0)
    assert abs(mid.yaw - (-175.0)) < 0.01
    assert abs(mid.pitch - 5.0) < 0.01


def test_stitch_excludes_static_photos_while_keeping_export_bundle(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    from video_director.schemas import ScenePhoto

    # Create real synthetic photos so non-dry-run JPEG still export is also exercised
    p_flat = tmp_path / "flat.jpg"
    p_360 = tmp_path / "pano.jpg"
    cv2.imwrite(str(p_flat), np.full((120, 160, 3), (40, 120, 200), dtype=np.uint8))
    cv2.imwrite(str(p_360), np.full((128, 256, 3), (80, 160, 220), dtype=np.uint8))

    plan = EditPlan(
        project_name="no_photo_stitch",
        source_dir=str(tmp_path),
        scenes=[
            PlannedScene(
                id="clip_a",
                source_file="a.mp4",
                media_type="video_flat",
                start=0.0,
                end=4.0,
                photos=[
                    ScenePhoto(source_file="flat.jpg", media_type="photo_flat", caption="Overlay 1"),
                    ScenePhoto(source_file="pano.jpg", media_type="photo_360", yaw=30.0, pitch=0.0, fov=95.0),
                ],
            ),
            PlannedScene(id="still_b", source_file="flat.jpg", media_type="photo_flat", start=0.0, end=5.0),
            PlannedScene(id="clip_c", source_file="c.mp4", media_type="video_flat", start=0.0, end=4.0),
        ],
    )
    out_dir = tmp_path / "exports"
    res = export_editor_bundle(plan, out_dir, stitch_final=True, dry_run=True)

    # All 3 scenes + companion photos appear in manifest & storyboard
    assert len(res.clip_paths) == 3
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert [s["id"] for s in manifest["scenes"]] == ["clip_a", "still_b", "clip_c"]
    assert [p["file"] for p in manifest["scenes"][0]["photos"]] == [
        "01_clip_a_photo01.jpg",
        "01_clip_a_photo02.jpg",
    ]
    assert manifest["scenes"][1]["still_image"] == "02_still_b.jpg"

    sb = res.storyboard_path.read_text(encoding="utf-8")
    assert "01_clip_a_photo01.jpg" in sb
    assert "02_still_b.jpg" in sb

    # Stitched video concat.txt excludes the photo scene by default
    concat_text = (out_dir / "concat.txt").read_text(encoding="utf-8")
    assert "01_clip_a.mp4" in concat_text
    assert "03_clip_c.mp4" in concat_text
    assert "02_still_b.mp4" not in concat_text


def test_smooth_yaw_jitter_series_cancels_oscillation_and_preserves_turn() -> None:
    import math

    from video_director.framing import smooth_yaw_jitter_series

    # 90 frames @ 30fps: steady +0.5 deg/frame slow turn + +/-3 deg high-freq walking wobble
    n = 90
    cum_true = [0.5 * i + 3.0 * math.sin(2.0 * math.pi * i / 6.0) for i in range(n)]
    dxs = [0.0] + [cum_true[i] - cum_true[i - 1] for i in range(1, n)]
    jitter = smooth_yaw_jitter_series(dxs, fps=30.0, sigma_sec=0.45, max_offset_deg=25.0)
    assert len(jitter) == n

    # Subtracting jitter from the raw cumulative trajectory should recover the smooth linear turn
    # (away from >2*sigma boundary padding) with drastically reduced oscillation.
    interior_err = [abs((cum_true[i] - jitter[i]) - 0.5 * i) for i in range(30, n - 30)]
    assert max(interior_err) < 0.25

    # Very short sequences return zeros safely
    assert smooth_yaw_jitter_series([0.0, 1.0, -1.0]) == [0.0, 0.0, 0.0]


def test_xfade_filtergraph_locks_video_and_audio_durations(tmp_path: Path) -> None:
    from video_director.exporter import build_ffmpeg_xfade_command

    scenes = [
        PlannedScene(id="s1", source_file="a.mp4", start=0.0, end=5.0, transition="cut"),
        PlannedScene(id="s2", source_file="b.mp4", start=0.0, end=6.0, transition="crossfade"),
        PlannedScene(id="s3", source_file="c.mp4", start=0.0, end=4.0, transition="cut"),
    ]
    clips = [tmp_path / f"0{i}_s{i}.mp4" for i in range(1, 4)]
    cmd = build_ffmpeg_xfade_command(clips, scenes, tmp_path / "stitched.mp4", fps=30.0)
    fc = cmd[cmd.index("-filter_complex") + 1]
    # Both video and audio must be trimmed to exact matching frame-aligned durations
    assert "trim=0:5.000000" in fc
    assert "apad,atrim=0:5.000000" in fc
    # Offset must equal running_dur - dur (no -0.02s video drift)
    assert "xfade=transition=fade:duration=0.500000:offset=4.500000" in fc
    assert "acrossfade=d=0.500000" in fc


def test_find_speech_boundary_issues_and_underwater_color_grade(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from video_director.cli import app
    from video_director.exporter import (
        BACKLIT_COLOR_FILTER,
        BRIGHT_OUTDOOR_COLOR_FILTER,
        UNDERWATER_COLOR_FILTER,
        build_ffmpeg_clip_command,
    )
    from video_director.framing import find_speech_boundary_issues

    # Create dummy source video + sibling analysis JSON with inline [start-end] speech timings
    vid = tmp_path / "VID_clip.insv"
    vid.write_bytes(b"fake")
    analysis = {
        "file": vid.name,
        "type": "video_360",
        "resolution": [1920, 960],
        "summary": "test",
        "segments": [
            {
                "start": 0.0,
                "end": 15.0,
                "description": "talking",
                "audio": {
                    "energy": 0.5,
                    "has_speech": True,
                    "transcript": "[2.0-5.0] Hello everyone. [7.0-11.0] See you on the other side.",
                },
            }
        ],
    }
    (tmp_path / "VID_clip_analysis.json").write_text(json.dumps(analysis), encoding="utf-8")

    # Scene cuts right inside [2.0-5.0] at start=3.0 and inside [7.0-11.0] at end=9.0
    scene_cut = PlannedScene(
        id="mid_cut",
        source_file=vid.name,
        media_type="video_360",
        start=3.0,
        end=9.0,
        color_grade="underwater",
    )
    plan = EditPlan(project_name="speech_test", source_dir=str(tmp_path), scenes=[scene_cut])
    issues = find_speech_boundary_issues(plan)
    assert [(i.edge, i.phrase_start, i.phrase_end) for i in issues] == [
        ("start", 2.0, 5.0),
        ("end", 7.0, 11.0),
    ]

    # validate-plan warns by default and exits 1 with --strict-speech
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    runner = CliRunner()
    res_warn = runner.invoke(app, ["validate-plan", str(plan_file), "--no-check-files"])
    assert res_warn.exit_code == 0, res_warn.output
    assert "Speech boundary warning" in res_warn.output

    res_strict = runner.invoke(app, ["validate-plan", str(plan_file), "--no-check-files", "--strict-speech"])
    assert res_strict.exit_code == 1

    # color_grade="underwater" injects the subtle underwater color balance filter
    cmd = build_ffmpeg_clip_command(scene_cut, vid, tmp_path / "out.mp4", (1920, 1080), 30.0)
    vf = cmd[cmd.index("-vf") + 1]
    assert UNDERWATER_COLOR_FILTER in vf

    # color_grade="bright_outdoor" injects the highlight-roll-off filter
    scene_bright = scene_cut.model_copy(update={"color_grade": "bright_outdoor"})
    cmd_bright = build_ffmpeg_clip_command(scene_bright, vid, tmp_path / "out_bright.mp4", (1920, 1080), 30.0)
    vf_bright = cmd_bright[cmd_bright.index("-vf") + 1]
    assert BRIGHT_OUTDOOR_COLOR_FILTER in vf_bright

    # color_grade="backlit" injects the strong backlit highlight-recovery + shadow-lift filter
    scene_backlit = scene_cut.model_copy(update={"color_grade": "backlit"})
    cmd_backlit = build_ffmpeg_clip_command(scene_backlit, vid, tmp_path / "out_backlit.mp4", (1920, 1080), 30.0)
    vf_backlit = cmd_backlit[cmd_backlit.index("-vf") + 1]
    assert BACKLIT_COLOR_FILTER in vf_backlit


def test_agy_cli_autonomous_single_session_and_fallback_preview(tmp_path: Path, monkeypatch) -> None:
    from video_director import director
    from video_director.catalog import CatalogEntry, MediaCatalog

    cat = MediaCatalog(
        source_dir=str(tmp_path),
        clip_count=1,
        total_duration_sec=10.0,
        entries=[CatalogEntry(file="a.insv", type="video_360", duration=10.0, summary="360 clip")],
    )
    cat_path = tmp_path / "catalog.json"
    cat_path.write_text(cat.model_dump_json(), encoding="utf-8")
    plan_path = tmp_path / "edit_plan.json"
    previews_dir = tmp_path / "previews"
    previews_dir.mkdir()

    valid_plan = EditPlan(
        project_name="autonomous_test",
        source_dir=str(tmp_path),
        scenes=[PlannedScene(id="s1", source_file="a.mp4", media_type="video_flat", start=1.0, end=6.0)],
    )

    calls: list[tuple[str, bool]] = []
    fallback_renders: list[Path] = []

    def fake_run_agy(cmd: list[str], stream_output: bool = True) -> None:
        prompt_text = cmd[cmd.index("-p") + 1]
        calls.append((prompt_text, "-c" in cmd))
        if len(calls) == 1:
            # First attempt writes invalid JSON to exercise the lightweight validation safety net
            plan_path.write_text("{not valid json", encoding="utf-8")
        else:
            plan_path.write_text(valid_plan.model_dump_json(indent=2), encoding="utf-8")

    def fake_render_previews(plan: EditPlan, output_dir: Path, width: int = 640) -> list[Path]:
        sheet = output_dir / "contact_sheet.jpg"
        sheet.write_bytes(b"jpg")
        fallback_renders.append(sheet)
        return [sheet]

    monkeypatch.setattr(director, "resolve_agy_bin", lambda *a, **kw: "/usr/local/bin/agy")
    monkeypatch.setattr(director, "run_agy_subprocess", fake_run_agy)
    monkeypatch.setattr(director, "render_previews", fake_render_previews)

    out_plan = director._run_agy_cli_session(
        catalog_path=cat_path,
        output_plan_path=plan_path,
        initial_prompt="draft plan",
        previews_dir=previews_dir,
        enable_preview_qa=True,
        check_files=False,
    )

    # 1 initial autonomous call + 1 validation retry (no forced external QA rounds)
    assert len(calls) == 2
    assert calls[0][1] is False
    assert calls[1][1] is True
    assert "validate-plan" in calls[0][0]
    assert "preview-edit" in calls[0][0]
    assert "peek-clip" in calls[0][0]
    assert "inspect-clips" in calls[0][0]
    assert "Validation error" in calls[1][0]
    # Agent didn't leave fresh contact sheets -> fallback rendered once
    assert len(fallback_renders) == 1
    assert out_plan.scenes[0].start == 1.0

    # Flat-only catalog omits 360-only peek-clip; fresh contact sheet skips fallback render
    flat_cat = MediaCatalog(
        source_dir=str(tmp_path),
        clip_count=1,
        total_duration_sec=10.0,
        entries=[CatalogEntry(file="a.mp4", type="video_flat", duration=10.0, summary="flat clip")],
    )
    cat_path.write_text(flat_cat.model_dump_json(), encoding="utf-8")
    calls.clear()
    fallback_renders.clear()

    def fake_run_agy_with_preview(cmd: list[str], stream_output: bool = True) -> None:
        calls.append((cmd[cmd.index("-p") + 1], "-c" in cmd))
        plan_path.write_text(valid_plan.model_dump_json(indent=2), encoding="utf-8")
        (previews_dir / "contact_sheet.jpg").write_bytes(b"fresh")

    monkeypatch.setattr(director, "run_agy_subprocess", fake_run_agy_with_preview)
    director._run_agy_cli_session(
        catalog_path=cat_path,
        output_plan_path=plan_path,
        initial_prompt="draft plan",
        previews_dir=previews_dir,
        enable_preview_qa=True,
        check_files=False,
    )
    assert len(calls) == 1
    assert "peek-clip" not in calls[0][0]
    assert len(fallback_renders) == 0


def test_build_catalog_respects_denylist(tmp_path: Path) -> None:
    from video_director.catalog import build_catalog

    for fname in ("VID_keep.insv", "VID_skip_exact.insv", "VID_skip_stem.insv", "VID_skip_glob_99.insv"):
        payload = {"file": fname, "type": "video_360", "duration": 10.0, "summary": fname, "segments": []}
        (tmp_path / f"{Path(fname).stem}_analysis.json").write_text(json.dumps(payload), encoding="utf-8")

    (tmp_path / "denylist.txt").write_text(
        "# Oversized or unwanted clips\nVID_skip_exact.insv\nVID_skip_stem  # inline comment\n*_glob_*.insv\n",
        encoding="utf-8",
    )

    cat = build_catalog(tmp_path)
    assert [e.file for e in cat.entries] == ["VID_keep.insv"]
