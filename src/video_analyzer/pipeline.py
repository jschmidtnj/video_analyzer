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
    VideoSegment,
)
from video_analyzer.vlm import GeminiAnalyzer, merge_360_objects, merge_flat_objects


@dataclass
class PipelineConfig:
    """Runtime options for the analyzer pipeline."""

    model: str = "gemini-4-hydrogen"
    thinking_level: str = "LOW"
    sample_fps: float = 1.0
    segment_sec: float = 4.0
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


def _dedup_segment_objects(
    timestamped_objs: list[tuple[float, DetectedObject]],
    is_360: bool,
) -> list[DetectedObject]:
    """Merge repeated detections of the same object across frames within a segment."""
    clusters: list[tuple[DetectedObject, list[float]]] = []

    for ts, obj in timestamped_objs:
        matched = False
        for idx, (rep, times) in enumerate(clusters):
            if rep.label != obj.label:
                continue
            if is_360 and rep.yaw is not None and rep.pitch is not None and obj.yaw is not None and obj.pitch is not None:
                if angular_distance_deg(rep.yaw, rep.pitch, obj.yaw, obj.pitch) < 22.0:
                    times.append(ts)
                    if (obj.confidence or 0.0) > (rep.confidence or 0.0):
                        clusters[idx] = (obj, times)
                    matched = True
                    break
            elif not is_360 and rep.bbox and obj.bbox:
                rcx = 0.5 * (rep.bbox[0] + rep.bbox[2])
                rcy = 0.5 * (rep.bbox[1] + rep.bbox[3])
                ocx = 0.5 * (obj.bbox[0] + obj.bbox[2])
                ocy = 0.5 * (obj.bbox[1] + obj.bbox[3])
                if float(np.hypot(rcx - ocx, rcy - ocy)) < 0.15:
                    times.append(ts)
                    if (obj.confidence or 0.0) > (rep.confidence or 0.0):
                        clusters[idx] = (obj, times)
                    matched = True
                    break
        if not matched:
            clusters.append((obj, [ts]))

    result: list[DetectedObject] = []
    for rep, times in clusters:
        unique_times = sorted(set(round(t, 2) for t in times))
        result.append(rep.model_copy(update={"times": unique_times}))
    result.sort(key=lambda o: o.confidence or 0.0, reverse=True)
    return result


def _transcript_for_window(chunks: list[TranscriptChunk], start_sec: float, end_sec: float) -> str:
    texts = [c.text for c in chunks if c.end_sec > start_sec and c.start_sec < end_sec]
    return " ".join(texts).strip()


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
            seg_yolo[acc.index] = _dedup_segment_objects(acc.raw_objects, is_360=is_360)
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
                    merge_360_objects(seg_yolo[acc.index], vseg.objects)
                    if is_360
                    else merge_flat_objects(seg_yolo[acc.index], vseg.objects)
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
