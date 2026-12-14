"""Unit tests for VLM object merging, segment dedup, JSON serialization, and pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from video_analyzer.detectors import TranscriptChunk
from video_analyzer.media import MediaItem
from video_analyzer.pipeline import (
    MediaAnalyzerPipeline,
    PipelineConfig,
    _dedup_segment_objects,
    _transcript_for_window,
)
from video_analyzer.schemas import DetectedObject, MediaAnalysis, ObjectPosition
from video_analyzer.vlm import (
    VlmObject360,
    VlmObjectFlat,
    VlmPhotoFlat,
    merge_360_objects,
    merge_flat_objects,
)


def test_merge_360_objects_enriches_and_corrects_false_positives():
    yolo_objs = [
        DetectedObject(
            label="person",
            confidence=0.92,
            positions=[ObjectPosition(start=0.0, end=4.0, yaw=2.0, pitch=-8.0, w=50.0, h=70.0)],
        ),
        # YOLO misclassified a distant pedestrian as "horse"
        DetectedObject(
            label="horse",
            confidence=0.50,
            positions=[ObjectPosition(start=0.0, end=2.0, yaw=114.2, pitch=1.1, w=5.6, h=12.9)],
        ),
    ]
    vlm_objs = [
        # Direct yid=0 reference (omits coordinates!)
        VlmObject360(
            yid=0,
            lbl="person",
            desc="Man in black shirt",
            face=True,
        ),
        # Direct yid=1 reference corrects YOLO false-positive "horse" -> "person"
        VlmObject360(
            yid=1,
            lbl="person",
            desc="Distant pedestrian on path",
            face=False,
        ),
        # Non-YOLO landmark added by VLM with coordinates
        VlmObject360(
            lbl="city skyline",
            desc="Lit buildings across the bay",
            yaw=-90.0,
            pitch=0.0,
            w=60.0,
            h=15.0,
        ),
    ]

    merged = merge_360_objects(yolo_objs, vlm_objs, seg_window=(0.0, 4.0))
    assert len(merged) == 3
    labels = [o.label for o in merged]
    assert "horse" not in labels
    assert labels == ["person", "person", "city skyline"]
    # First person should retain YOLO's tracked position spans
    assert merged[0].positions is not None
    assert merged[0].positions[0].yaw == 2.0
    assert (merged[0].positions[0].start, merged[0].positions[0].end) == (0.0, 4.0)
    assert merged[0].description == "Man in black shirt"
    # VLM-only landmark gets a position span covering the segment
    assert merged[2].positions is not None
    assert (merged[2].positions[0].start, merged[2].positions[0].end) == (0.0, 4.0)


def test_merge_flat_objects_matches_and_preserves_boxes():
    yolo_objs = [
        DetectedObject(
            label="dog",
            confidence=0.88,
            positions=[ObjectPosition(start=0.0, end=2.0, bbox=[0.1, 0.2, 0.3, 0.5])],
        ),
    ]
    vlm_objs = [
        VlmObjectFlat(yid=0, lbl="dog", desc="Golden retriever running"),
        VlmObjectFlat(lbl="ocean", desc="Blue waves in background", box=[0.0, 0.0, 1.0, 0.4]),
    ]

    merged = merge_flat_objects(yolo_objs, vlm_objs, seg_window=(0.0, 4.0))
    assert len(merged) == 2
    assert merged[0].positions is not None
    assert merged[0].positions[0].bbox == [0.1, 0.2, 0.3, 0.5]
    assert merged[0].description == "Golden retriever running"
    assert merged[1].label == "ocean"
    assert merged[1].positions is not None


def test_dedup_segment_objects_tracks_and_compresses_positions():
    # Person stays near yaw=10 for t=0..1, then walks to yaw=30 for t=2..3
    o0 = DetectedObject(label="person", yaw=10.0, pitch=0.0, w=20.0, h=40.0, confidence=0.7)
    o1 = DetectedObject(label="person", yaw=13.0, pitch=1.0, w=22.0, h=42.0, confidence=0.9)
    o2 = DetectedObject(label="person", yaw=30.0, pitch=0.0, w=20.0, h=40.0, confidence=0.85)
    o3 = DetectedObject(label="person", yaw=32.0, pitch=0.0, w=20.0, h=40.0, confidence=0.88)
    car = DetectedObject(label="car", yaw=-90.0, pitch=-5.0, w=30.0, h=20.0, confidence=0.8)

    deduped = _dedup_segment_objects([(0.0, o0), (1.0, o1), (2.0, o2), (3.0, o3), (2.0, car)], is_360=True)
    assert len(deduped) == 2
    person = next(o for o in deduped if o.label == "person")
    assert person.positions is not None
    # Two compressed time-location spans for the moving person
    assert len(person.positions) == 2
    assert (person.positions[0].start, person.positions[0].end) == (0.0, 1.0)
    assert (person.positions[1].start, person.positions[1].end) == (2.0, 3.0)
    assert person.positions[0].yaw is not None and 10.0 <= person.positions[0].yaw <= 13.0
    assert person.positions[1].yaw is not None and 30.0 <= person.positions[1].yaw <= 32.0


def test_transcript_for_window():
    chunks = [
        TranscriptChunk(start_sec=0.5, end_sec=2.0, text="Hello"),
        TranscriptChunk(start_sec=2.5, end_sec=5.0, text="world"),
        TranscriptChunk(start_sec=6.0, end_sec=8.0, text="later"),
    ]
    assert _transcript_for_window(chunks, 0.0, 4.0) == "[0.5-2.0] Hello [2.5-5.0] world"
    assert _transcript_for_window(chunks, 5.5, 9.0) == "[6.0-8.0] later"
    assert _transcript_for_window(chunks, 9.0, 12.0) == ""


def test_split_whisper_words_to_chunks():
    from video_analyzer.detectors import split_whisper_words_to_chunks

    words = [
        (1.0, 1.3, " All"),
        (1.32, 1.6, " right."),
        (1.7, 2.0, " See"),
        (2.05, 2.3, " you"),
        (2.8, 3.2, " later!"),
    ]
    chunks = split_whisper_words_to_chunks(words, pause_sec=0.35)
    assert [(c.start_sec, c.end_sec, c.text) for c in chunks] == [
        (1.0, 1.6, "All right."),
        (1.7, 2.3, "See you"),
        (2.8, 3.2, "later!"),
    ]


def test_simplified_json_excludes_none_and_confidence():
    analysis = MediaAnalysis(
        file="photo.jpg",
        type="photo_flat",
        resolution=[1920, 1080],
        summary="A dog on a beach.",
        tags=["dog", "beach"],
        sharpness=0.85,
        objects=[
            DetectedObject(
                label="dog",
                description="Brown dog",
                bbox=[0.2, 0.3, 0.5, 0.7],
                confidence=0.95,
            )
        ],
    )
    raw = json.loads(analysis.model_dump_json(exclude_none=True))
    assert raw["file"] == "photo.jpg"
    assert "schema_version" not in raw
    assert "clip_id" not in raw
    assert "segments" not in raw
    assert "proxy_file" not in raw
    assert "confidence" not in raw["objects"][0]
    assert "yaw" not in raw["objects"][0]
    assert raw["objects"][0]["bbox"] == [0.2, 0.3, 0.5, 0.7]


def test_pipeline_flat_photo_with_mocked_yolo_and_vlm(tmp_path: Path):
    img_path = tmp_path / "sunset.jpg"
    arr = np.full((120, 160, 3), 100, dtype=np.uint8)
    Image.fromarray(arr).save(img_path)

    cfg = PipelineConfig(skip_vlm=True, skip_whisper=True)
    pipeline = MediaAnalyzerPipeline(cfg)

    pipeline.yolo = MagicMock()
    pipeline.yolo.detect_flat.return_value = [DetectedObject(label="person", bbox=[0.2, 0.2, 0.4, 0.8], confidence=0.9)]
    pipeline.gemini = MagicMock()
    pipeline.gemini.describe_photo_flat.return_value = VlmPhotoFlat(
        summary="A person standing at sunset.",
        activity="watching sunset",
        mount="handheld",
        env="Beach",
        light="sunset",
        tags=["sunset", "beach"],
        objs=[
            VlmObjectFlat(
                yid=0,
                lbl="person",
                desc="Person in silhouette",
                face=True,
            )
        ],
    )

    item = MediaItem(
        clip_id="sunset",
        media_type="photo_flat",
        source_path=img_path,
        analysis_path=img_path,
    )
    res = pipeline.analyze(item)
    assert res.file == "sunset.jpg"
    assert res.type == "photo_flat"
    assert res.resolution == [160, 120]
    assert res.summary == "A person standing at sunset."
    assert res.activity == "watching sunset"
    assert res.camera_mount == "handheld"
    assert res.brightness is not None
    assert res.objects is not None and len(res.objects) == 1
    assert res.objects[0].description == "Person in silhouette"
    assert res.objects[0].facing_camera is True


def test_cli_defaults_to_same_folder_and_skips_existing(tmp_path: Path, monkeypatch):
    from typer.testing import CliRunner

    from video_analyzer.cli import app, output_path_for

    img_path = tmp_path / "beach.jpg"
    Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(img_path)

    expected = output_path_for(img_path, None)
    assert expected == tmp_path / "beach_analysis.json"
    assert output_path_for(img_path, tmp_path / "custom") == tmp_path / "custom" / "beach_analysis.json"

    analyze_mock = MagicMock(
        return_value=MediaAnalysis(
            file="beach.jpg",
            type="photo_flat",
            resolution=[64, 64],
            summary="A beach.",
            sharpness=0.5,
            objects=[],
        )
    )
    monkeypatch.setattr("video_analyzer.cli.MediaAnalyzerPipeline.analyze", analyze_mock)

    runner = CliRunner()
    # First run writes beach_analysis.json in the same folder
    res1 = runner.invoke(app, [str(tmp_path), "--skip-vlm", "--skip-whisper"])
    assert res1.exit_code == 0, res1.output
    assert expected.exists()
    assert "\n" in expected.read_text(encoding="utf-8")  # readable indented JSON by default
    assert analyze_mock.call_count == 1

    # Second run skips because beach_analysis.json already exists
    res2 = runner.invoke(app, [str(tmp_path), "--skip-vlm", "--skip-whisper"])
    assert res2.exit_code == 0, res2.output
    assert analyze_mock.call_count == 1

    # With --overwrite it runs again
    res3 = runner.invoke(app, [str(tmp_path), "--skip-vlm", "--skip-whisper", "--overwrite"])
    assert res3.exit_code == 0, res3.output
    assert analyze_mock.call_count == 2


def test_cli_skip_and_limit_batching(tmp_path: Path, monkeypatch):
    from typer.testing import CliRunner

    from video_analyzer.cli import app

    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        Image.fromarray(np.full((32, 32, 3), 80, dtype=np.uint8)).save(tmp_path / name)

    seen: list[str] = []

    def fake_analyze(self, item: MediaItem) -> MediaAnalysis:
        seen.append(item.source_path.name)
        return MediaAnalysis(
            file=item.source_path.name,
            type="photo_flat",
            resolution=[32, 32],
            summary="Test.",
            sharpness=0.5,
            objects=[],
        )

    monkeypatch.setattr("video_analyzer.cli.MediaAnalyzerPipeline.analyze", fake_analyze)

    runner = CliRunner()
    res = runner.invoke(app, [str(tmp_path), "--skip", "1", "--limit", "2", "--skip-vlm", "--skip-whisper"])
    assert res.exit_code == 0, res.output
    assert seen == ["b.jpg", "c.jpg"]
    assert not (tmp_path / "a_analysis.json").exists()
    assert (tmp_path / "b_analysis.json").exists()
    assert (tmp_path / "c_analysis.json").exists()
    assert not (tmp_path / "d_analysis.json").exists()


def test_token_usage_recording_and_cost_estimate():
    from types import SimpleNamespace

    import pytest

    from video_analyzer.vlm import TokenUsage

    usage = TokenUsage()
    resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=100_000,
            candidates_token_count=10_000,
            thoughts_token_count=10_000,
        )
    )
    usage.record_response(resp)
    assert usage.calls == 1
    assert usage.input_tokens == 100_000
    assert usage.output_tokens == 10_000
    assert usage.thought_tokens == 10_000
    # 0.1M * $1.50 + 0.02M * $7.50 = $0.15 + $0.15 = $0.30
    assert usage.estimate_cost_usd("gemini-4-hydrogen") == pytest.approx(0.30, abs=1e-6)
    assert usage.estimate_cost_usd("unknown-model") is None


def test_merge_similar_segments_collapses_steady_and_splits_changes():
    from video_analyzer.pipeline import _SegmentAccumulator, merge_similar_segments

    blue = np.full((120, 160, 3), (20, 80, 220), dtype=np.uint8)
    red = np.full((120, 160, 3), (220, 30, 20), dtype=np.uint8)
    person = DetectedObject(label="person", yaw=0.0, pitch=0.0, w=20.0, h=40.0, confidence=0.9)
    car = DetectedObject(label="car", yaw=90.0, pitch=0.0, w=30.0, h=20.0, confidence=0.8)

    accs = [
        _SegmentAccumulator(0, 0.0, 2.0, [0.1], [0.5], 0.5, blue, [(0.0, person)]),
        # Visually + YOLO identical -> should merge into [0.0, 4.0]
        _SegmentAccumulator(1, 2.0, 4.0, [0.2], [0.7], 0.7, blue, [(2.0, person)]),
        # Visually same, but new YOLO class ("car") appears -> should split
        _SegmentAccumulator(2, 4.0, 6.0, [0.2], [0.6], 0.6, blue, [(4.0, person), (4.0, car)]),
        # Visual scene completely changes (red) -> should split
        _SegmentAccumulator(3, 6.0, 8.0, [0.5], [0.8], 0.8, red, [(6.0, person), (6.0, car)]),
    ]

    merged = merge_similar_segments(
        accs, transcript_chunks=[], is_360=True, max_segment_sec=24.0, similarity_threshold=0.85
    )
    assert len(merged) == 3
    assert (merged[0].start_sec, merged[0].end_sec) == (0.0, 4.0)
    assert (merged[1].start_sec, merged[1].end_sec) == (4.0, 6.0)
    assert (merged[2].start_sec, merged[2].end_sec) == (6.0, 8.0)


def test_gemini_call_with_retry_recovers_from_transient_error():
    from types import SimpleNamespace

    from video_analyzer.vlm import GeminiAnalyzer, VlmPhotoFlat

    analyzer = GeminiAnalyzer(api_key="test-key")
    ok_resp = SimpleNamespace(
        text="{}",
        usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=0),
    )
    analyzer.client = MagicMock()
    analyzer.client.models.generate_content.side_effect = [
        ConnectionError("transient network error"),
        ok_resp,
    ]

    resp = analyzer._call_with_retry(["hello"], VlmPhotoFlat, max_retries=2, base_delay_sec=0.0)
    assert resp is ok_resp
    assert analyzer.client.models.generate_content.call_count == 2
    assert analyzer.total_usage.calls == 1


def test_format_yolo_anchors_concise_and_lossless():
    from video_analyzer.vlm import format_yolo_anchors

    obj_360 = DetectedObject(
        label="person",
        positions=[
            ObjectPosition(start=0.0, end=4.0, yaw=10.5, pitch=-5.0, w=40.0, h=60.0),
            ObjectPosition(start=5.0, end=8.0, yaw=30.0, pitch=-4.0, w=38.0, h=58.0),
        ],
    )
    out_360 = format_yolo_anchors([obj_360], is_360=True)
    assert out_360 == "#0 person@(10.5,-5.0 40.0x60.0 [0.0-4.0s])->(30.0,-4.0 38.0x58.0 [5.0-8.0s])"

    obj_flat = DetectedObject(label="dog", bbox=[0.1, 0.2, 0.3, 0.5])
    assert format_yolo_anchors([obj_flat], is_360=False) == "#0 dog@[0.1, 0.2, 0.3, 0.5]"
    assert format_yolo_anchors([], is_360=True) == "none"


def test_batch_jsonl_prepare_parse_and_finalize(tmp_path: Path):
    import io

    import pytest

    from video_analyzer.vlm import GeminiAnalyzer, parse_batch_output_jsonl

    img_path = tmp_path / "flower.jpg"
    Image.fromarray(np.full((64, 80, 3), 140, dtype=np.uint8)).save(img_path)

    cfg = PipelineConfig(skip_vlm=True, skip_whisper=True, thinking_level="MINIMAL")
    pipeline = MediaAnalyzerPipeline(cfg)
    pipeline.yolo = MagicMock()
    pipeline.yolo.detect_flat.return_value = [
        DetectedObject(label="potted plant", bbox=[0.2, 0.2, 0.6, 0.8], confidence=0.9)
    ]
    pipeline.gemini = GeminiAnalyzer(api_key="test-key", thinking_level="MINIMAL")

    item = MediaItem(clip_id="flower", media_type="photo_flat", source_path=img_path, analysis_path=img_path)
    out_file = tmp_path / "flower_analysis.json"
    buf = io.StringIO()
    prepared = pipeline.prepare_batch_item(item, out_file, buf)

    # Verify serialized JSONL request entry
    req_entry = json.loads(buf.getvalue().strip())
    assert req_entry["key"] == "flower::photo"
    gen_cfg = req_entry["request"]["generation_config"]
    assert gen_cfg["thinking_config"] == {"thinking_level": "MINIMAL"}
    assert gen_cfg["media_resolution"] == "MEDIA_RESOLUTION_MEDIUM"
    assert gen_cfg["response_mime_type"] == "application/json"
    assert "response_schema" in gen_cfg

    # Simulate Batch API JSONL response output
    fake_model_json = json.dumps(
        {
            "summary": "A red flower in a pot.",
            "activity": "still life",
            "mount": "handheld",
            "env": "Indoor table",
            "light": "daylight",
            "tags": ["flower", "indoor"],
            "objs": [
                {
                    "yid": 0,
                    "lbl": "potted plant",
                    "desc": "Red blooming flower in terracotta pot",
                }
            ],
        }
    )
    batch_out_line = json.dumps(
        {
            "key": "flower::photo",
            "response": {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": fake_model_json},
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1000,
                    "candidatesTokenCount": 200,
                    "thoughtsTokenCount": 50,
                },
            },
        }
    ).encode("utf-8")

    raw_responses, usage = parse_batch_output_jsonl(batch_out_line)
    assert usage.input_tokens == 1000
    assert usage.output_tokens == 200
    assert usage.thought_tokens == 50
    # Batch API is 50% off standard pricing
    assert usage.estimate_cost_usd("gemini-4-hydrogen", batch=True) == pytest.approx(
        0.5 * usage.estimate_cost_usd("gemini-4-hydrogen", batch=False), abs=1e-9
    )

    final = pipeline.finalize_batch_item(prepared, raw_responses)
    assert final.file == "flower.jpg"
    assert final.summary == "A red flower in a pot."
    assert final.objects is not None and final.objects[0].description == "Red blooming flower in terracotta pot"


def test_cli_resume_batch_writes_outputs_and_cleans_checkpoint(tmp_path: Path, monkeypatch):
    from typer.testing import CliRunner

    from video_analyzer.cli import app
    from video_analyzer.pipeline import BatchJobState, PreparedBatchItem
    from video_analyzer.vlm import TokenUsage

    out_file = tmp_path / "flower_analysis.json"
    state_file = tmp_path / "batches_test123.json"
    state = BatchJobState(
        job_name="batches/test123",
        model="gemini-4-hydrogen",
        items=[
            PreparedBatchItem(
                clip_id="flower",
                media_type="photo_flat",
                source_path=str(tmp_path / "flower.jpg"),
                out_file=str(out_file),
                is_360=False,
                is_photo=True,
                resolution=[80, 64],
                request_keys=["flower::photo"],
                captured_at="2026-12-06T12:00:00",
                photo_sharpness=0.8,
                photo_brightness=0.6,
                photo_yolo=[],
            )
        ],
    )
    state_file.write_text(state.model_dump_json(indent=2), encoding="utf-8")

    fake_json = json.dumps(
        {
            "summary": "A blooming hibiscus flower.",
            "activity": "nature photography",
            "mount": "handheld",
            "env": "Garden",
            "light": "daylight",
            "tags": ["hibiscus"],
            "objs": [],
        }
    )

    class FakeGemini:
        def __init__(self, *args, **kwargs):
            pass

        def poll_and_download_batch(self, job_name, poll_interval_sec=15.0, on_poll=None):
            assert job_name == "batches/test123"
            if on_poll:
                on_poll(job_name, "JOB_STATE_SUCCEEDED")
            return ({"flower::photo": fake_json}, TokenUsage(input_tokens=500, output_tokens=100, calls=1))

    monkeypatch.setattr("video_analyzer.cli.GeminiAnalyzer", FakeGemini)

    runner = CliRunner()
    res = runner.invoke(app, ["--resume-batch", str(state_file)])
    assert res.exit_code == 0, res.output
    assert out_file.exists()
    assert not state_file.exists()  # checkpoint cleaned up after success
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["file"] == "flower.jpg"
    assert written["captured_at"] == "2026-12-06T12:00:00"
    assert written["activity"] == "nature photography"


def test_write_analysis_preserves_existing_export_hints(tmp_path: Path):
    from video_analyzer.cli import _write_analysis_preserving_hints

    out_file = tmp_path / "VID_041_analysis.json"
    out_file.write_text(
        json.dumps(
            {
                "file": "VID_041.insv",
                "type": "video_360",
                "resolution": [1664, 832],
                "summary": "Old summary.",
                "export_hints": {"stabilization": "off", "rotate_180": True, "reason": "Gyro drift"},
            }
        ),
        encoding="utf-8",
    )
    fresh = MediaAnalysis(
        file="VID_041.insv",
        type="video_360",
        resolution=[1664, 832],
        summary="Fresh summary with prominence and clean_range.",
    )
    _write_analysis_preserving_hints(out_file, fresh)
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["summary"] == "Fresh summary with prominence and clean_range."
    assert written["export_hints"]["stabilization"] == "off"
    assert written["export_hints"]["rotate_180"] is True
