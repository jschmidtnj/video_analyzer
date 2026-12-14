"""Local computer vision & audio analyzers: YOLO, faster-whisper, motion, and sharpness."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from video_analyzer.projection import ViewSpec, angular_distance_deg, bbox_to_spherical
from video_analyzer.schemas import DetectedObject


@dataclass
class TranscriptChunk:
    """A timestamped speech segment from faster-whisper."""

    start_sec: float
    end_sec: float
    text: str


class YoloDetector:
    """Lazy-loaded Ultralytics YOLO detector for both flat and 360-degree multi-view frames."""

    def __init__(self, model_name: str = "yolo11n.pt", conf: float = 0.35) -> None:
        self.model_name = model_name
        self.conf = conf
        self._model = None
        self._device: str = "cpu"
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            import torch
            from ultralytics import YOLO

            self._device = "mps" if torch.backends.mps.is_available() else "cpu"
            self._model = YOLO(self.model_name)
        return self._model

    def detect_flat(self, rgb_frame: np.ndarray) -> list[DetectedObject]:
        """Run YOLO on a flat 2D RGB frame and return normalized 2D bounding boxes."""
        h, w = rgb_frame.shape[:2]
        bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        with self._lock:
            model = self._load()
            results = model.predict(bgr, conf=self.conf, device=self._device, verbose=False)
        objects: list[DetectedObject] = []

        if not results:
            return objects

        res = results[0]
        names = res.names
        if res.boxes is None:
            return objects

        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            objects.append(
                DetectedObject(
                    label=str(names.get(cls_id, cls_id)),
                    confidence=round(score, 3),
                    bbox=[
                        round(max(0.0, min(1.0, x1 / w)), 4),
                        round(max(0.0, min(1.0, y1 / h)), 4),
                        round(max(0.0, min(1.0, x2 / w)), 4),
                        round(max(0.0, min(1.0, y2 / h)), 4),
                    ],
                )
            )
        return objects

    def detect_360(
        self,
        views_and_frames: list[tuple[ViewSpec, np.ndarray]],
        dedup_angle_deg: float = 18.0,
    ) -> list[DetectedObject]:
        """Run YOLO on all projected 360-degree views and map detections to spherical boxes."""
        raw_objs: list[DetectedObject] = []

        bgr_batch = [cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) for _, frame in views_and_frames]
        with self._lock:
            model = self._load()
            results = model.predict(bgr_batch, conf=self.conf, device=self._device, verbose=False)

        for (view, frame), res in zip(views_and_frames, results):
            tile_h, tile_w = frame.shape[:2]
            if res.boxes is None:
                continue
            names = res.names
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                score = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                yaw, pitch, ang_w, ang_h = bbox_to_spherical(x1, y1, x2, y2, tile_w, tile_h, view)
                raw_objs.append(
                    DetectedObject(
                        label=str(names.get(cls_id, cls_id)),
                        confidence=round(score, 3),
                        yaw=yaw,
                        pitch=pitch,
                        w=ang_w,
                        h=ang_h,
                    )
                )

        # Deduplicate overlapping detections across adjacent views
        raw_objs.sort(key=lambda o: o.confidence or 0.0, reverse=True)
        kept: list[DetectedObject] = []
        for obj in raw_objs:
            if obj.yaw is None or obj.pitch is None:
                continue
            is_dup = False
            for existing in kept:
                if (
                    existing.label == obj.label
                    and existing.yaw is not None
                    and existing.pitch is not None
                    and angular_distance_deg(existing.yaw, existing.pitch, obj.yaw, obj.pitch) < dedup_angle_deg
                ):
                    is_dup = True
                    break
            if not is_dup:
                kept.append(obj)

        return kept


def split_whisper_words_to_chunks(
    words: list[tuple[float, float, str]],
    pause_sec: float = 0.35,
) -> list[TranscriptChunk]:
    """Group timestamped Whisper words into utterance/clause chunks split on pauses or sentence punctuation."""
    chunks: list[TranscriptChunk] = []
    buf_words: list[str] = []
    chunk_start: float | None = None
    prev_end: float | None = None

    def _flush() -> None:
        nonlocal buf_words, chunk_start, prev_end
        if buf_words and chunk_start is not None and prev_end is not None:
            text = " ".join(w.strip() for w in buf_words if w.strip()).strip()
            if text:
                chunks.append(
                    TranscriptChunk(
                        start_sec=round(chunk_start, 2),
                        end_sec=round(prev_end, 2),
                        text=text,
                    )
                )
        buf_words = []
        chunk_start = None
        prev_end = None

    for w_start, w_end, raw_word in words:
        word = raw_word.strip()
        if not word:
            continue
        if prev_end is not None and (w_start - prev_end) >= pause_sec:
            _flush()
        if chunk_start is None:
            chunk_start = float(w_start)
        buf_words.append(word)
        prev_end = max(float(w_end), float(w_start))
        if word[-1] in ".!?":
            _flush()

    _flush()
    return chunks


class WhisperTranscriber:
    """Lazy-loaded faster-whisper transcriber operating directly on 16kHz float32 audio."""

    def __init__(self, model_size: str = "base", silence_rms_threshold: float = 0.005) -> None:
        self.model_size = model_size
        self.silence_rms_threshold = silence_rms_threshold
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            try:
                self._model = WhisperModel(self.model_size, device="mps", compute_type="float16")
            except Exception:
                self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, audio_16k: np.ndarray) -> list[TranscriptChunk]:
        """Transcribe a 16kHz mono float32 waveform into clause-level timestamped chunks."""
        if audio_16k.size < 1600:
            return []
        overall_rms = float(np.sqrt(np.mean(audio_16k * audio_16k)))
        if overall_rms < self.silence_rms_threshold:
            return []
        with self._lock:
            model = self._load()
            segments, _info = model.transcribe(audio_16k, vad_filter=True, beam_size=3, word_timestamps=True)
            chunks: list[TranscriptChunk] = []
            for seg in segments:
                seg_words = getattr(seg, "words", None) or []
                if seg_words:
                    word_tuples = [
                        (float(w.start), float(w.end), str(w.word)) for w in seg_words if getattr(w, "word", None)
                    ]
                    sub_chunks = split_whisper_words_to_chunks(word_tuples)
                    if sub_chunks:
                        chunks.extend(sub_chunks)
                        continue
                text = seg.text.strip()
                if text:
                    chunks.append(
                        TranscriptChunk(
                            start_sec=round(float(seg.start), 2),
                            end_sec=round(float(seg.end), 2),
                            text=text,
                        )
                    )
        return chunks


def compute_sharpness(rgb_frame: np.ndarray) -> float:
    """Normalized Laplacian variance sharpness score in [0.0, 1.0]."""
    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
    # Resize for consistent sharpness scaling across resolutions
    gray_small = cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(gray_small, cv2.CV_64F).var())
    # Map typical video Laplacian variance (0..600+) smoothly to [0, 1]
    score = 1.0 - float(np.exp(-lap_var / 250.0))
    return round(max(0.0, min(1.0, score)), 3)


def compute_motion(prev_rgb: np.ndarray | None, curr_rgb: np.ndarray) -> float:
    """Normalized frame-to-frame motion magnitude in [0.0, 1.0]."""
    if prev_rgb is None:
        return 0.0
    g1 = cv2.resize(cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY), (320, 180))
    g2 = cv2.resize(cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY), (320, 180))
    diff = np.abs(g2.astype(np.float32) - g1.astype(np.float32))
    mean_diff = float(np.mean(diff))
    # Typical mean abs pixel diff for moderate-to-high motion is 5..40
    score = 1.0 - float(np.exp(-mean_diff / 18.0))
    return round(max(0.0, min(1.0, score)), 3)


def compute_brightness(rgb_frame: np.ndarray) -> float:
    """Normalized mean luminance in [0.0, 1.0] (0=pitch black, 1=pure white)."""
    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
    return round(max(0.0, min(1.0, float(np.mean(gray)) / 255.0)), 3)


def compute_stability(motion_values: list[float]) -> float:
    """Camera stability score in [0.0, 1.0] (1.0=steady/smooth, 0.0=jerky/shaky).

    Measures high-frequency motion jitter (mean absolute change between consecutive
    motion readings) rather than steady motion, so smooth cruising stays high.
    """
    if len(motion_values) <= 1:
        return 1.0
    diffs = np.abs(np.diff(np.asarray(motion_values, dtype=np.float32)))
    jitter = float(np.mean(diffs))
    score = float(np.exp(-jitter / 0.25))
    return round(max(0.0, min(1.0, score)), 3)


def compute_rms_energy(
    audio_16k: np.ndarray | None,
    start_sec: float,
    end_sec: float,
    sample_rate: int = 16000,
) -> float:
    """Compute normalized RMS loudness in [0.0, 1.0] for an audio slice."""
    if audio_16k is None or audio_16k.size == 0:
        return 0.0
    i0 = max(0, int(start_sec * sample_rate))
    i1 = min(audio_16k.size, int(end_sec * sample_rate))
    if i1 <= i0:
        return 0.0
    seg = audio_16k[i0:i1]
    rms = float(np.sqrt(np.mean(seg * seg)))
    # Smoothly map typical speech/outdoor RMS (0..0.35) to [0, 1]
    score = 1.0 - float(np.exp(-rms / 0.12))
    return round(max(0.0, min(1.0, score)), 3)
