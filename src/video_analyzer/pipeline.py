"""End-to-end hybrid analysis pipeline for 360-degree and flat videos and photos."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from video_analyzer.detectors import (
    TranscriptChunk,
    WhisperTranscriber,
    YoloDetector,
    compute_motion,
    compute_rms_energy,
    compute_sharpness,
)
from video_analyzer.media import (
    MediaItem,
    extract_audio_mono_16k,
    load_photo,
    probe_video,
    sample_video_frames,
)
from video_analyzer.projection import (
    Layout360,
    angular_distance_deg,
    make_contact_sheet,
    project_all_views,
)
from video_analyzer.schemas import (
    AudioInfo,
    DetectedObject,
    MediaAnalysis,
    ObjectPosition,
    VideoSegment,
)
from video_analyzer.vlm import GeminiAnalyzer, merge_360_objects, merge_flat_objects


@dataclass
class PipelineConfig:
    """Runtime options for the analyzer pipeline."""

    model: str = "gemini-4-hydrogen"
    thinking_level: str = "LOW"
    sample_fps: float = 1.0
    segment_sec: float = 2.0
    max_segment_sec: float = 24.0
    merge_similarity: float = 0.72
    max_yolo_per_segment: int = 8
    batch_segments: int = 12
    yolo_model: str = "yolo11n.pt"
    yolo_conf: float = 0.35
    whisper_model: str = "base"
    skip_vlm: bool = False
    skip_whisper: bool = False
    save_debug_sheets: Optional[Path] = None
    layout_360_override: Optional[Layout360] = None


@dataclass
class _SegmentAccumulator:
    index: int
    start_sec: float
    end_sec: float
    motions: list[float] = field(default_factory=list)
    sharpnesses: list[float] = field(default_factory=list)
    best_sharpness: float = -1.0
    best_visual: Optional[np.ndarray] = None
    raw_objects: list[tuple[float, DetectedObject]] = field(default_factory=list)


def _resize_max_width(rgb: np.ndarray, max_w: int = 1024) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w <= max_w:
        return rgb
    scale = max_w / float(w)
    return cv2.resize(rgb, (max_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _mean_yaw_deg(yaws: list[float]) -> float:
    """Circular mean of yaw angles in degrees [-180, 180]."""
    rads = np.deg2rad(yaws)
    return round(float(np.rad2deg(np.arctan2(np.mean(np.sin(rads)), np.mean(np.cos(rads))))), 1)


def _compress_track_positions(
    samples: list[tuple[float, DetectedObject]],
    is_360: bool,
    move_thresh_deg: float = 12.0,
    move_thresh_flat: float = 0.08,
) -> list[ObjectPosition]:
    """Compress a chronological sequence of (timestamp, obj) into [start, end] position spans."""
    samples_sorted = sorted(samples, key=lambda x: x[0])
    spans: list[list[tuple[float, DetectedObject]]] = []

    for ts, obj in samples_sorted:
        if not spans:
            spans.append([(ts, obj)])
            continue

        cur_span = spans[-1]
        ref_obj = cur_span[0][1]
        stationary = False
        if is_360 and ref_obj.yaw is not None and ref_obj.pitch is not None and obj.yaw is not None and obj.pitch is not None:
            stationary = angular_distance_deg(ref_obj.yaw, ref_obj.pitch, obj.yaw, obj.pitch) < move_thresh_deg
        elif not is_360 and ref_obj.bbox and obj.bbox:
            rcx = 0.5 * (ref_obj.bbox[0] + ref_obj.bbox[2])
            rcy = 0.5 * (ref_obj.bbox[1] + ref_obj.bbox[3])
            ocx = 0.5 * (obj.bbox[0] + obj.bbox[2])
            ocy = 0.5 * (obj.bbox[1] + obj.bbox[3])
            stationary = float(np.hypot(rcx - ocx, rcy - ocy)) < move_thresh_flat

        if stationary:
            cur_span.append((ts, obj))
        else:
            spans.append([(ts, obj)])

    result: list[ObjectPosition] = []
    for sp in spans:
        t_start = round(sp[0][0], 2)
        t_end = round(sp[-1][0], 2)
        if is_360:
            yaws = [o.yaw for _, o in sp if o.yaw is not None]
            pitches = [o.pitch for _, o in sp if o.pitch is not None]
            ws = [o.w for _, o in sp if o.w is not None]
            hs = [o.h for _, o in sp if o.h is not None]
            result.append(
                ObjectPosition(
                    start=t_start,
                    end=t_end,
                    yaw=_mean_yaw_deg(yaws),
                    pitch=round(float(np.mean(pitches)), 1),
                    w=round(float(np.mean(ws)), 1),
                    h=round(float(np.mean(hs)), 1),
                )
            )
        else:
            boxes = np.array([o.bbox for _, o in sp if o.bbox is not None], dtype=np.float32)
            mean_box = [round(float(v), 4) for v in np.mean(boxes, axis=0)]
            result.append(ObjectPosition(start=t_start, end=t_end, bbox=mean_box))
    return result


def _dedup_segment_objects(
    timestamped_objs: list[tuple[float, DetectedObject]],
    is_360: bool,
) -> list[DetectedObject]:
    """Track objects across frames within a segment and group their time spans & locations."""
    # Each track stores list of (timestamp, DetectedObject)
    tracks: list[list[tuple[float, DetectedObject]]] = []

    for ts, obj in sorted(timestamped_objs, key=lambda x: x[0]):
        best_idx = None
        best_dist = 35.0 if is_360 else 0.25

        for idx, track in enumerate(tracks):
            last_obj = track[-1][1]
            if last_obj.label != obj.label:
                continue
            if is_360 and last_obj.yaw is not None and last_obj.pitch is not None and obj.yaw is not None and obj.pitch is not None:
                d = angular_distance_deg(last_obj.yaw, last_obj.pitch, obj.yaw, obj.pitch)
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
            elif not is_360 and last_obj.bbox and obj.bbox:
                rcx = 0.5 * (last_obj.bbox[0] + last_obj.bbox[2])
                rcy = 0.5 * (last_obj.bbox[1] + last_obj.bbox[3])
                ocx = 0.5 * (obj.bbox[0] + obj.bbox[2])
                ocy = 0.5 * (obj.bbox[1] + obj.bbox[3])
                d = float(np.hypot(rcx - ocx, rcy - ocy))
                if d < best_dist:
                    best_dist = d
                    best_idx = idx

        if best_idx is not None:
            tracks[best_idx].append((ts, obj))
        else:
            tracks.append([(ts, obj)])

    result: list[DetectedObject] = []
    for track in tracks:
        best_conf = max((o.confidence or 0.0) for _, o in track)
        positions = _compress_track_positions(track, is_360=is_360)
        result.append(
            DetectedObject(
                label=track[0][1].label,
                confidence=round(best_conf, 3),
                positions=positions,
            )
        )
    result.sort(key=lambda o: o.confidence or 0.0, reverse=True)
    return result


def _transcript_for_window(chunks: list[TranscriptChunk], start_sec: float, end_sec: float) -> str:
    texts = [c.text for c in chunks if c.end_sec > start_sec and c.start_sec < end_sec]
    return " ".join(texts).strip()


def compute_visual_similarity(img_a: Optional[np.ndarray], img_b: Optional[np.ndarray]) -> float:
    """Compute HSV color-histogram correlation in [0.0, 1.0] between two RGB images."""
    if img_a is None or img_b is None:
        return 0.0
    # Crop off top 28px header bar if present so timestamp text doesn't affect similarity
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
            w = o.w if o.w is not None else max((p.w or 0.0 for p in (o.positions or [])), default=0.0)
            if w >= 18.0:
                major.add(o.label)
        else:
            boxes = [o.bbox] if o.bbox is not None else [p.bbox for p in (o.positions or []) if p.bbox is not None]
            if any((b[2] - b[0]) >= 0.15 for b in boxes):
                major.add(o.label)
    return major


def _yolo_sets_similar(
    objs_a: list[DetectedObject], objs_b: list[DetectedObject], is_360: bool = True
) -> bool:
    """Return True if prominent subjects did not change between two adjacent windows."""
    return _major_subjects(objs_a, is_360=is_360) == _major_subjects(objs_b, is_360=is_360)


def merge_similar_segments(
    accs: list[_SegmentAccumulator],
    transcript_chunks: list[TranscriptChunk],
    is_360: bool,
    max_segment_sec: float = 24.0,
    similarity_threshold: float = 0.72,
) -> list[_SegmentAccumulator]:
    """Merge consecutive visually- and YOLO-similar base windows up to max_segment_sec."""
    if len(accs) <= 1 or max_segment_sec <= 0 or similarity_threshold >= 1.0:
        return accs

    merged: list[_SegmentAccumulator] = [accs[0]]
    prev_objs = _dedup_segment_objects(accs[0].raw_objects, is_360=is_360)
    prev_has_speech = bool(_transcript_for_window(transcript_chunks, accs[0].start_sec, accs[0].end_sec))

    for curr in accs[1:]:
        prev = merged[-1]
        curr_objs = _dedup_segment_objects(curr.raw_objects, is_360=is_360)
        curr_has_speech = bool(_transcript_for_window(transcript_chunks, curr.start_sec, curr.end_sec))

        within_max = (curr.end_sec - prev.start_sec) <= max_segment_sec + 1e-6
        vis_sim = compute_visual_similarity(prev.best_visual, curr.best_visual)
        objs_same = _yolo_sets_similar(prev_objs, curr_objs, is_360=is_360)
        speech_started = (not prev_has_speech) and curr_has_speech

        if within_max and vis_sim >= similarity_threshold and objs_same and not speech_started:
            prev.end_sec = curr.end_sec
            prev.motions.extend(curr.motions)
            prev.sharpnesses.extend(curr.sharpnesses)
            prev.raw_objects.extend(curr.raw_objects)
            if curr.best_sharpness > prev.best_sharpness and curr.best_visual is not None:
                prev.best_sharpness = curr.best_sharpness
                prev.best_visual = curr.best_visual
            prev_objs = _dedup_segment_objects(prev.raw_objects, is_360=is_360)
            prev_has_speech = prev_has_speech or curr_has_speech
        else:
            merged.append(curr)
            prev_objs = curr_objs
            prev_has_speech = curr_has_speech

    for new_idx, acc in enumerate(merged):
        acc.index = new_idx
    return merged


class MediaAnalyzerPipeline:
    """Orchestrates local YOLO/Whisper/metrics + Gemini 4 Hydrogen for any supported media file."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.yolo = YoloDetector(model_name=config.yolo_model, conf=config.yolo_conf)
        self.whisper = None if config.skip_whisper else WhisperTranscriber(model_size=config.whisper_model)
        self.gemini = (
            None
            if config.skip_vlm
            else GeminiAnalyzer(model=config.model, thinking_level=config.thinking_level)
        )

    def analyze(self, item: MediaItem) -> MediaAnalysis:
        if self.gemini is not None:
            self.gemini.reset_last_usage()
        if item.media_type in ("photo_360", "photo_flat"):
            return self._analyze_photo(item)
        return self._analyze_video(item)

    def _analyze_photo(self, item: MediaItem) -> MediaAnalysis:
        is_360 = item.media_type == "photo_360"
        rgb = load_photo(item.analysis_path)
        h, w = rgb.shape[:2]

        if is_360:
            layout: Layout360 = self.config.layout_360_override or "dual_fisheye_sbs"
            views_and_frames = project_all_views(rgb, layout=layout, out_w=640, out_h=480)
            yolo_objs = self.yolo.detect_360(views_and_frames)
            sharpness = float(np.mean([compute_sharpness(f) for _, f in views_and_frames]))
            sheet = make_contact_sheet(views_and_frames, header_text=f"{item.clip_id} (360 photo)")

            if self.config.save_debug_sheets:
                self.config.save_debug_sheets.mkdir(parents=True, exist_ok=True)
                Image.fromarray(sheet).save(self.config.save_debug_sheets / f"{item.clip_id}_sheet.jpg")

            if self.gemini is not None:
                vlm_res = self.gemini.describe_photo_360(sheet, yolo_objs)
                objects = merge_360_objects(yolo_objs, vlm_res.objects)
                overall = vlm_res.overall_description
                env = vlm_res.environment
                tags = vlm_res.tags
            else:
                objects = yolo_objs
                overall = "VLM skipped (local-only YOLO analysis)."
                env = ""
                tags = []

            return MediaAnalysis(
                file=item.source_path.name,
                type="photo_360",
                resolution=[w, h],
                summary=overall,
                environment=env or None,
                tags=tags,
                sharpness=round(sharpness, 3),
                objects=objects,
            )

        # Flat photo
        yolo_objs = self.yolo.detect_flat(rgb)
        sharpness = compute_sharpness(rgb)
        vlm_img = _resize_max_width(rgb, max_w=1280)

        if self.gemini is not None:
            vlm_res = self.gemini.describe_photo_flat(vlm_img, yolo_objs)
            objects = merge_flat_objects(yolo_objs, vlm_res.objects)
            overall = vlm_res.overall_description
            env = vlm_res.environment
            tags = vlm_res.tags
        else:
            objects = yolo_objs
            overall = "VLM skipped (local-only YOLO analysis)."
            env = ""
            tags = []

        return MediaAnalysis(
            file=item.source_path.name,
            type="photo_flat",
            resolution=[w, h],
            summary=overall,
            environment=env or None,
            tags=tags,
            sharpness=round(sharpness, 3),
            objects=objects,
        )

    def _analyze_video(self, item: MediaItem) -> MediaAnalysis:
        is_360 = item.media_type == "video_360"
        meta = probe_video(item.analysis_path, is_360=is_360)
        layout: Layout360 = self.config.layout_360_override or meta.layout_360 or "dual_fisheye_sbs"

        # 1. Audio extraction + Whisper transcription
        audio_16k = extract_audio_mono_16k(item.analysis_path) if meta.has_audio else None
        transcript_chunks: list[TranscriptChunk] = []
        if audio_16k is not None and self.whisper is not None:
            transcript_chunks = self.whisper.transcribe(audio_16k)

        # 2. Sample frames, dewarp (if 360), run YOLO + motion/sharpness, group into segments
        seg_len = max(1.0, self.config.segment_sec)
        accumulators: dict[int, _SegmentAccumulator] = {}
        prev_rgb: Optional[np.ndarray] = None

        for ts, rgb in sample_video_frames(
            item.analysis_path, sample_fps=self.config.sample_fps, is_360=is_360
        ):
            seg_idx = int(ts // seg_len)
            acc = accumulators.get(seg_idx)
            if acc is None:
                start_s = round(seg_idx * seg_len, 2)
                end_s = round(min(meta.duration_sec or (start_s + seg_len), start_s + seg_len), 2)
                acc = _SegmentAccumulator(index=seg_idx, start_sec=start_s, end_sec=end_s)
                accumulators[seg_idx] = acc

            motion = compute_motion(prev_rgb, rgb)
            prev_rgb = rgb
            acc.motions.append(motion)

            if is_360:
                views_and_frames = project_all_views(rgb, layout=layout, out_w=640, out_h=480)
                sharp = float(np.mean([compute_sharpness(f) for _, f in views_and_frames]))
                objs = self.yolo.detect_360(views_and_frames)
                acc.sharpnesses.append(sharp)
                for o in objs:
                    acc.raw_objects.append((ts, o))
                if sharp > acc.best_sharpness:
                    acc.best_sharpness = sharp
                    acc.best_visual = make_contact_sheet(
                        views_and_frames,
                        header_text=f"{item.clip_id} | {acc.start_sec:.1f}s - {acc.end_sec:.1f}s (t={ts:.1f}s)",
                    )
            else:
                sharp = compute_sharpness(rgb)
                objs = self.yolo.detect_flat(rgb)
                acc.sharpnesses.append(sharp)
                for o in objs:
                    acc.raw_objects.append((ts, o))
                if sharp > acc.best_sharpness:
                    acc.best_sharpness = sharp
                    acc.best_visual = _resize_max_width(rgb, max_w=1024)

        ordered_accs = [accumulators[k] for k in sorted(accumulators.keys())]
        ordered_accs = merge_similar_segments(
            ordered_accs,
            transcript_chunks=transcript_chunks,
            is_360=is_360,
            max_segment_sec=self.config.max_segment_sec,
            similarity_threshold=self.config.merge_similarity,
        )

        if self.config.save_debug_sheets and is_360:
            self.config.save_debug_sheets.mkdir(parents=True, exist_ok=True)
            for acc in ordered_accs:
                if acc.best_visual is not None:
                    Image.fromarray(acc.best_visual).save(
                        self.config.save_debug_sheets / f"{item.clip_id}_seg{acc.index:03d}.jpg"
                    )

        # Prepare per-segment local data
        seg_yolo: dict[int, list[DetectedObject]] = {}
        seg_audio: dict[int, AudioInfo] = {}
        seg_motion: dict[int, tuple[float, float]] = {}

        for acc in ordered_accs:
            seg_yolo[acc.index] = _dedup_segment_objects(acc.raw_objects, is_360=is_360)[
                : self.config.max_yolo_per_segment
            ]
            seg_motion[acc.index] = (
                round(float(np.mean(acc.motions)) if acc.motions else 0.0, 3),
                round(float(np.mean(acc.sharpnesses)) if acc.sharpnesses else 0.0, 3),
            )
            if meta.has_audio:
                transcript = _transcript_for_window(transcript_chunks, acc.start_sec, acc.end_sec)
                seg_audio[acc.index] = AudioInfo(
                    energy=compute_rms_energy(audio_16k, acc.start_sec, acc.end_sec),
                    transcript=transcript or None,
                    sounds=None,
                )

        # 3. Run Gemini 4 Hydrogen in batches across segments
        vlm_seg_map: dict[int, object] = {}
        overall_descriptions: list[str] = []
        environments: list[str] = []
        all_tags: list[str] = []

        if self.gemini is not None and ordered_accs:
            batch_size = max(1, self.config.batch_segments)
            for start in range(0, len(ordered_accs), batch_size):
                batch = ordered_accs[start : start + batch_size]
                payloads: list[dict] = []
                images: list[np.ndarray] = []

                for acc in batch:
                    if acc.best_visual is None:
                        continue
                    mot, shp = seg_motion[acc.index]
                    payloads.append(
                        {
                            "segment_index": acc.index,
                            "start_sec": acc.start_sec,
                            "end_sec": acc.end_sec,
                            "motion_score": mot,
                            "sharpness_score": shp,
                            "transcript": (seg_audio[acc.index].transcript or "") if acc.index in seg_audio else "",
                            "audio_rms_energy": seg_audio[acc.index].energy if acc.index in seg_audio else 0.0,
                            "yolo_detections": [
                                o.model_dump(exclude_none=True) for o in seg_yolo[acc.index]
                            ],
                        }
                    )
                    images.append(acc.best_visual)

                if not payloads:
                    continue

                if is_360:
                    res = self.gemini.describe_video_360(payloads, images)
                else:
                    res = self.gemini.describe_video_flat(payloads, images)

                if res.overall_description:
                    overall_descriptions.append(res.overall_description)
                if res.environment:
                    environments.append(res.environment)
                all_tags.extend(res.tags)
                for vseg in res.segments:
                    vlm_seg_map[vseg.segment_index] = vseg

        # 4. Assemble final VideoSegment list
        final_segments: list[VideoSegment] = []
        for acc in ordered_accs:
            vseg = vlm_seg_map.get(acc.index)
            audio_info = seg_audio.get(acc.index)
            mot, shp = seg_motion[acc.index]
            if vseg is not None:
                if audio_info is not None and vseg.sound_events:
                    audio_info = audio_info.model_copy(update={"sounds": vseg.sound_events})
                merged_objs = (
                    merge_360_objects(
                        seg_yolo[acc.index],
                        vseg.objects,
                        seg_window=(acc.start_sec, acc.end_sec),
                    )
                    if is_360
                    else merge_flat_objects(
                        seg_yolo[acc.index],
                        vseg.objects,
                        seg_window=(acc.start_sec, acc.end_sec),
                    )
                )
                final_segments.append(
                    VideoSegment(
                        start=acc.start_sec,
                        end=acc.end_sec,
                        description=vseg.scene_description,
                        environment=vseg.environment or None,
                        lighting=vseg.lighting or None,
                        motion=mot,
                        sharpness=shp,
                        audio=audio_info,
                        objects=merged_objs,
                    )
                )
            else:
                final_segments.append(
                    VideoSegment(
                        start=acc.start_sec,
                        end=acc.end_sec,
                        description="VLM skipped (local-only analysis).",
                        motion=mot,
                        sharpness=shp,
                        audio=audio_info,
                        objects=seg_yolo[acc.index],
                    )
                )

        dedup_tags = list(dict.fromkeys(t.strip().lower() for t in all_tags if t.strip()))
        overall_desc = (
            " ".join(overall_descriptions)
            if overall_descriptions
            else "VLM skipped (local-only analysis)."
        )
        overall_env = environments[0] if environments else None

        return MediaAnalysis(
            file=item.source_path.name,
            proxy_file=item.proxy_path.name if item.proxy_path else None,
            type=item.media_type,
            resolution=[meta.width, meta.height],
            duration=meta.duration_sec,
            fps=meta.fps,
            summary=overall_desc,
            environment=overall_env,
            tags=dedup_tags,
            segments=final_segments,
        )
