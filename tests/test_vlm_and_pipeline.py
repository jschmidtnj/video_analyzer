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
from video_analyzer.schemas import DetectedObject, MediaAnalysis
from video_analyzer.vlm import (
    VlmObject360,
    VlmObjectFlat,
    VlmPhotoFlat,
    merge_360_objects,
    merge_flat_objects,
)


def test_merge_360_objects_enriches_and_corrects_false_positives():
    yolo_objs = [
        DetectedObject(label="person", yaw=2.0, pitch=-8.0, w=50.0, h=70.0, confidence=0.92, times=[0.0, 1.0]),
        # YOLO misclassified a distant pedestrian as "horse"
        DetectedObject(label="horse", yaw=114.2, pitch=1.1, w=5.6, h=12.9, confidence=0.50),
    ]
    vlm_objs = [
        VlmObject360(
            label="person",
            description="Man in black shirt",
            yaw_deg=5.0,
            pitch_deg=-10.0,
            angular_width_deg=52.0,
            angular_height_deg=68.0,
        ),
        # Gemini corrects "horse" -> "person" at the exact same angle (< 8 deg)
        VlmObject360(
            label="person",
            description="Distant pedestrian on path",
            yaw_deg=114.2,
            pitch_deg=1.1,
            angular_width_deg=5.6,
            angular_height_deg=12.9,
        ),
        # Non-YOLO landmark added by VLM
        VlmObject360(
            label="city skyline",
            description="Lit buildings across the bay",
            yaw_deg=-90.0,
            pitch_deg=0.0,
            angular_width_deg=60.0,
            angular_height_deg=15.0,
        ),
    ]

    merged = merge_360_objects(yolo_objs, vlm_objs)
    assert len(merged) == 3
    labels = [o.label for o in merged]
    assert "horse" not in labels
    assert labels == ["person", "person", "city skyline"]
    # First person should retain YOLO's tight coordinates and timestamps
    assert merged[0].yaw == 2.0
    assert merged[0].times == [0.0, 1.0]
    assert merged[0].description == "Man in black shirt"


def test_merge_flat_objects_matches_and_preserves_boxes():
    yolo_objs = [
        DetectedObject(label="dog", bbox=[0.1, 0.2, 0.3, 0.5], confidence=0.88, times=[1.0]),
    ]
    vlm_objs = [
        VlmObjectFlat(label="dog", description="Golden retriever running", x_min=0.11, y_min=0.21, x_max=0.31, y_max=0.49),
        VlmObjectFlat(label="ocean", description="Blue waves in background", x_min=0.0, y_min=0.0, x_max=1.0, y_max=0.4),
    ]

    merged = merge_flat_objects(yolo_objs, vlm_objs)
    assert len(merged) == 2
    assert merged[0].bbox == [0.1, 0.2, 0.3, 0.5]
    assert merged[0].description == "Golden retriever running"
    assert merged[0].times == [1.0]
    assert merged[1].label == "ocean"


def test_dedup_segment_objects_collects_timestamps():
    o1 = DetectedObject(label="person", yaw=10.0, pitch=0.0, w=20.0, h=40.0, confidence=0.7)
    o2 = DetectedObject(label="person", yaw=14.0, pitch=1.0, w=22.0, h=42.0, confidence=0.9)
    o3 = DetectedObject(label="car", yaw=-90.0, pitch=-5.0, w=30.0, h=20.0, confidence=0.8)

    deduped = _dedup_segment_objects([(0.0, o1), (1.0, o2), (2.0, o3)], is_360=True)
    assert len(deduped) == 2
    person = next(o for o in deduped if o.label == "person")
    assert person.yaw == 14.0  # kept higher confidence detection
    assert person.times == [0.0, 1.0]


def test_transcript_for_window():
    chunks = [
        TranscriptChunk(start_sec=0.5, end_sec=2.0, text="Hello"),
        TranscriptChunk(start_sec=2.5, end_sec=5.0, text="world"),
        TranscriptChunk(start_sec=6.0, end_sec=8.0, text="later"),
    ]
    assert _transcript_for_window(chunks, 0.0, 4.0) == "Hello world"
    assert _transcript_for_window(chunks, 5.5, 9.0) == "later"
    assert _transcript_for_window(chunks, 9.0, 12.0) == ""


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
    pipeline.yolo.detect_flat.return_value = [
        DetectedObject(label="person", bbox=[0.2, 0.2, 0.4, 0.8], confidence=0.9)
    ]
    pipeline.gemini = MagicMock()
    pipeline.gemini.describe_photo_flat.return_value = VlmPhotoFlat(
        overall_description="A person standing at sunset.",
        environment="Beach",
        lighting="sunset",
        tags=["sunset", "beach"],
        objects=[
            VlmObjectFlat(
                label="person",
                description="Person in silhouette",
                x_min=0.2,
                y_min=0.2,
                x_max=0.4,
                y_max=0.8,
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
    assert res.objects is not None and len(res.objects) == 1
    assert res.objects[0].description == "Person in silhouette"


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


