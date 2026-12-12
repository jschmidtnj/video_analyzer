"""Unit tests for local sharpness, motion, audio energy, and YOLO 360 deduplication."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from video_analyzer.detectors import (
    YoloDetector,
    compute_brightness,
    compute_motion,
    compute_rms_energy,
    compute_sharpness,
    compute_stability,
)
from video_analyzer.projection import DEFAULT_360_VIEWS


def test_compute_sharpness_distinguishes_blur_and_edges():
    flat = np.full((240, 320, 3), 128, dtype=np.uint8)
    checker = np.zeros((240, 320, 3), dtype=np.uint8)
    checker[::4, ::4] = 255
    checker[2::4, 2::4] = 255

    assert compute_sharpness(flat) == 0.0
    assert compute_sharpness(checker) > 0.7


def test_compute_motion_behavior():
    frame_a = np.zeros((180, 320, 3), dtype=np.uint8)
    frame_b = np.full((180, 320, 3), 100, dtype=np.uint8)

    assert compute_motion(None, frame_a) == 0.0
    assert compute_motion(frame_a, frame_a) == 0.0
    assert compute_motion(frame_a, frame_b) > 0.9


def test_compute_brightness_and_stability():
    dark = np.zeros((64, 64, 3), dtype=np.uint8)
    bright = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert compute_brightness(dark) == 0.0
    assert compute_brightness(bright) == 1.0

    # Smooth constant motion should score high stability; oscillating jitter should score low
    assert compute_stability([0.4, 0.4, 0.4, 0.4]) == 1.0
    assert compute_stability([0.05, 0.85, 0.1, 0.9, 0.05]) < 0.25


def test_whisper_skips_silent_audio_without_loading_model():
    from video_analyzer.detectors import WhisperTranscriber

    tr = WhisperTranscriber()
    silent = np.zeros(16000 * 3, dtype=np.float32)
    assert tr.transcribe(silent) == []
    assert tr._model is None


def test_compute_rms_energy():
    sr = 16000
    assert compute_rms_energy(None, 0.0, 1.0) == 0.0
    silence = np.zeros(sr * 2, dtype=np.float32)
    assert compute_rms_energy(silence, 0.0, 2.0) == 0.0

    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    loud = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    assert compute_rms_energy(loud, 0.0, 2.0) > 0.7


def _fake_yolo_result(detections: list[tuple[int, float, list[float]]], names: dict[int, str]):
    boxes = []
    for cls_id, conf, xyxy in detections:
        box = SimpleNamespace(
            cls=[SimpleNamespace(item=lambda c=cls_id: c)],
            conf=[SimpleNamespace(item=lambda s=conf: s)],
            xyxy=[SimpleNamespace(tolist=lambda b=xyxy: b)],
        )
        boxes.append(box)
    return SimpleNamespace(names=names, boxes=boxes)


def test_yolo_detect_360_deduplicates_across_adjacent_views():
    detector = YoloDetector()
    fake_model = MagicMock()
    names = {0: "person"}

    # Place the same person near the right edge of FRONT (+45 deg) and left edge of RIGHT (+45 deg)
    # For 100-deg FOV on 640px wide tile, x=600 on FRONT is ~+46 deg, x=40 on RIGHT is ~+44 deg.
    res_front = _fake_yolo_result([(0, 0.90, [580, 180, 630, 300])], names)
    res_right = _fake_yolo_result([(0, 0.75, [10, 180, 60, 300])], names)
    res_empty = _fake_yolo_result([], names)
    fake_model.predict.return_value = [res_front, res_right, res_empty, res_empty]
    detector._model = fake_model

    dummy_tile = np.zeros((480, 640, 3), dtype=np.uint8)
    views_and_frames = [(v, dummy_tile) for v in DEFAULT_360_VIEWS]

    objs = detector.detect_360(views_and_frames, dedup_angle_deg=18.0)
    assert len(objs) == 1
    assert objs[0].label == "person"
    assert objs[0].confidence == 0.90
    assert objs[0].yaw is not None and 35.0 < objs[0].yaw < 55.0
