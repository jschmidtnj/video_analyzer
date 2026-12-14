"""Object tracking, trajectory compression, and adaptive video segment merging."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from video_analyzer.detectors import TranscriptChunk
from video_analyzer.projection import angular_distance_deg
from video_analyzer.schemas import DetectedObject, ObjectPosition


@dataclass
class SegmentAccumulator:
    """Collects per-frame local metrics and YOLO detections for one base time window."""

    index: int
    start_sec: float
    end_sec: float
    motions: list[float] = field(default_factory=list)
    sharpnesses: list[float] = field(default_factory=list)
    best_sharpness: float = -1.0
    best_visual: np.ndarray | None = None
    raw_objects: list[tuple[float, DetectedObject]] = field(default_factory=list)
    brightnesses: list[float] = field(default_factory=list)
    sub_windows: list[tuple[float, float, float, float]] = field(default_factory=list)


def _acc_window_summary(acc: SegmentAccumulator) -> tuple[float, float, float, float]:
    mean_mot = float(np.mean(acc.motions)) if acc.motions else 0.0
    mean_shp = float(np.mean(acc.sharpnesses)) if acc.sharpnesses else 0.0
    return (acc.start_sec, acc.end_sec, mean_mot, mean_shp)


def compute_clean_range(acc: SegmentAccumulator) -> list[float] | None:
    """Return [start, end] excluding blurry or high-motion edge sub-windows, if tighter than the full segment."""
    wins = acc.sub_windows
    if len(wins) < 3:
        return None
    median_shp = float(np.median([w[3] for w in wins]))
    shp_floor = median_shp * 0.55

    def _is_clean(w: tuple[float, float, float, float]) -> bool:
        _, _, mot, shp = w
        return mot <= 0.65 and shp >= shp_floor

    lo = 0
    while lo < len(wins) and not _is_clean(wins[lo]):
        lo += 1
    hi = len(wins) - 1
    while hi >= lo and not _is_clean(wins[hi]):
        hi -= 1
    if lo > hi or (lo == 0 and hi == len(wins) - 1):
        return None
    c_start, c_end = wins[lo][0], wins[hi][1]
    if (c_end - c_start) < 2.0:
        return None
    return [round(c_start, 2), round(c_end, 2)]


def _mean_yaw_deg(yaws: list[float]) -> float:
    """Circular mean of yaw angles in degrees [-180, 180]."""
    rads = np.deg2rad(yaws)
    return round(float(np.rad2deg(np.arctan2(np.mean(np.sin(rads)), np.mean(np.cos(rads))))), 1)


def _flat_center_dist(box_a: list[float], box_b: list[float]) -> float:
    ax, ay = 0.5 * (box_a[0] + box_a[2]), 0.5 * (box_a[1] + box_a[3])
    bx, by = 0.5 * (box_b[0] + box_b[2]), 0.5 * (box_b[1] + box_b[3])
    return float(np.hypot(ax - bx, ay - by))


def _objects_distance(a: DetectedObject, b: DetectedObject, is_360: bool) -> float | None:
    if is_360:
        if a.yaw is None or a.pitch is None or b.yaw is None or b.pitch is None:
            return None
        return angular_distance_deg(a.yaw, a.pitch, b.yaw, b.pitch)
    if a.bbox is None or b.bbox is None:
        return None
    return _flat_center_dist(a.bbox, b.bbox)


def _span_to_position(span: list[tuple[float, DetectedObject]], is_360: bool) -> ObjectPosition:
    t_start = round(span[0][0], 2)
    t_end = round(span[-1][0], 2)
    if is_360:
        yaws = [o.yaw for _, o in span if o.yaw is not None]
        pitches = [o.pitch for _, o in span if o.pitch is not None]
        ws = [o.w for _, o in span if o.w is not None]
        hs = [o.h for _, o in span if o.h is not None]
        return ObjectPosition(
            start=t_start,
            end=t_end,
            yaw=_mean_yaw_deg(yaws),
            pitch=round(float(np.mean(pitches)), 1),
            w=round(float(np.mean(ws)), 1),
            h=round(float(np.mean(hs)), 1),
        )
    boxes = np.array([o.bbox for _, o in span if o.bbox is not None], dtype=np.float32)
    mean_box = [round(float(v), 4) for v in np.mean(boxes, axis=0)]
    return ObjectPosition(start=t_start, end=t_end, bbox=mean_box)


def compress_track_positions(
    samples: list[tuple[float, DetectedObject]],
    is_360: bool,
    move_thresh_deg: float = 12.0,
    move_thresh_flat: float = 0.08,
) -> list[ObjectPosition]:
    """Compress a chronological sequence of (timestamp, obj) into [start, end] position spans."""
    thresh = move_thresh_deg if is_360 else move_thresh_flat
    spans: list[list[tuple[float, DetectedObject]]] = []

    for ts, obj in sorted(samples, key=lambda x: x[0]):
        if not spans:
            spans.append([(ts, obj)])
            continue
        dist = _objects_distance(spans[-1][0][1], obj, is_360=is_360)
        if dist is not None and dist < thresh:
            spans[-1].append((ts, obj))
        else:
            spans.append([(ts, obj)])

    return [_span_to_position(sp, is_360=is_360) for sp in spans]


def _find_matching_track(
    tracks: list[list[tuple[float, DetectedObject]]],
    obj: DetectedObject,
    is_360: bool,
) -> int | None:
    best_idx: int | None = None
    best_dist = 35.0 if is_360 else 0.25

    for idx, track in enumerate(tracks):
        last_obj = track[-1][1]
        if last_obj.label != obj.label:
            continue
        dist = _objects_distance(last_obj, obj, is_360=is_360)
        if dist is not None and dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


def track_segment_objects(
    timestamped_objs: list[tuple[float, DetectedObject]],
    is_360: bool,
) -> list[DetectedObject]:
    """Track objects across frames within a segment and group their time spans & locations."""
    tracks: list[list[tuple[float, DetectedObject]]] = []

    for ts, obj in sorted(timestamped_objs, key=lambda x: x[0]):
        match = _find_matching_track(tracks, obj, is_360=is_360)
        if match is not None:
            tracks[match].append((ts, obj))
        else:
            tracks.append([(ts, obj)])

    result = [
        DetectedObject(
            label=track[0][1].label,
            confidence=round(max((o.confidence or 0.0) for _, o in track), 3),
            positions=compress_track_positions(track, is_360=is_360),
        )
        for track in tracks
    ]
    result.sort(key=lambda o: o.confidence or 0.0, reverse=True)
    return result


def transcript_for_window(chunks: list[TranscriptChunk], start_sec: float, end_sec: float) -> str:
    """Return Whisper transcript chunks overlapping [start_sec, end_sec] with inline [start-end] timings."""
    parts = [
        f"[{c.start_sec:.1f}-{c.end_sec:.1f}] {c.text.strip()}"
        for c in chunks
        if c.end_sec > start_sec and c.start_sec < end_sec and c.text.strip()
    ]
    return " ".join(parts).strip()


def compute_visual_similarity(img_a: np.ndarray | None, img_b: np.ndarray | None) -> float:
    """Compute HSV color-histogram correlation in [0.0, 1.0] between two RGB images."""
    if img_a is None or img_b is None:
        return 0.0
    a = img_a[28:] if img_a.shape[0] > 60 else img_a
    b = img_b[28:] if img_b.shape[0] > 60 else img_b
    hsv_a = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    hsv_b = cv2.cvtColor(b, cv2.COLOR_RGB2HSV)
    hist_a = cv2.calcHist([hsv_a], [0, 1], None, [24, 16], [0, 180, 0, 256])
    hist_b = cv2.calcHist([hsv_b], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist_a, hist_a, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist_b, hist_b, 0, 1, cv2.NORM_MINMAX)
    corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
    return max(0.0, min(1.0, corr))


def _major_subjects(objs: list[DetectedObject], is_360: bool) -> set[str]:
    """Return high-confidence, prominent object labels (ignores tiny/fleeting background flicker)."""
    major: set[str] = set()
    for o in objs:
        if (o.confidence or 0.0) < 0.65:
            continue
        if is_360:
            width = o.w if o.w is not None else max((p.w or 0.0 for p in (o.positions or [])), default=0.0)
            if width >= 18.0:
                major.add(o.label)
            continue
        boxes = [o.bbox] if o.bbox is not None else [p.bbox for p in (o.positions or []) if p.bbox is not None]
        if any((b[2] - b[0]) >= 0.15 for b in boxes):
            major.add(o.label)
    return major


def merge_similar_segments(
    accs: list[SegmentAccumulator],
    transcript_chunks: list[TranscriptChunk],
    is_360: bool,
    max_segment_sec: float = 24.0,
    similarity_threshold: float = 0.72,
) -> list[SegmentAccumulator]:
    """Merge consecutive visually- and YOLO-similar base windows up to max_segment_sec."""
    if len(accs) <= 1 or max_segment_sec <= 0 or similarity_threshold >= 1.0:
        return accs

    for acc in accs:
        if not acc.sub_windows:
            acc.sub_windows = [_acc_window_summary(acc)]

    merged: list[SegmentAccumulator] = [accs[0]]
    prev_major = _major_subjects(track_segment_objects(accs[0].raw_objects, is_360), is_360)
    prev_has_speech = bool(transcript_for_window(transcript_chunks, accs[0].start_sec, accs[0].end_sec))

    for curr in accs[1:]:
        prev = merged[-1]
        curr_major = _major_subjects(track_segment_objects(curr.raw_objects, is_360), is_360)
        curr_has_speech = bool(transcript_for_window(transcript_chunks, curr.start_sec, curr.end_sec))

        can_merge = (
            (curr.end_sec - prev.start_sec) <= max_segment_sec + 1e-6
            and compute_visual_similarity(prev.best_visual, curr.best_visual) >= similarity_threshold
            and prev_major == curr_major
            and not (not prev_has_speech and curr_has_speech)
        )
        if not can_merge:
            merged.append(curr)
            prev_major = curr_major
            prev_has_speech = curr_has_speech
            continue

        prev.end_sec = curr.end_sec
        prev.motions.extend(curr.motions)
        prev.sharpnesses.extend(curr.sharpnesses)
        prev.brightnesses.extend(curr.brightnesses)
        prev.raw_objects.extend(curr.raw_objects)
        prev.sub_windows.extend(curr.sub_windows)
        if curr.best_sharpness > prev.best_sharpness and curr.best_visual is not None:
            prev.best_sharpness = curr.best_sharpness
            prev.best_visual = curr.best_visual
        prev_major = _major_subjects(track_segment_objects(prev.raw_objects, is_360), is_360)
        prev_has_speech = prev_has_speech or curr_has_speech

    for new_idx, acc in enumerate(merged):
        acc.index = new_idx
    return merged
