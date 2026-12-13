"""End-to-end hybrid analysis pipeline (interactive & Batch API) for 360 and flat media."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from video_analyzer.detectors import (
    TranscriptChunk,
    WhisperTranscriber,
    YoloDetector,
    compute_brightness,
    compute_motion,
    compute_rms_energy,
    compute_sharpness,
    compute_stability,
)
from video_analyzer.media import (
    MediaItem,
    VideoMetadata,
    extract_audio_mono_16k,
    extract_photo_metadata,
    load_photo,
    probe_video,
    sample_video_frames,
)
from video_analyzer.projection import Layout360, make_contact_sheet, project_all_views
from video_analyzer.schemas import (
    AudioInfo,
    DetectedObject,
    MediaAnalysis,
    MediaType,
    VideoSegment,
)
from video_analyzer.segments import SegmentAccumulator as _SegmentAccumulator
from video_analyzer.segments import (
    compute_clean_range,
    compute_visual_similarity,
    merge_similar_segments,
)
from video_analyzer.segments import track_segment_objects as _dedup_segment_objects
from video_analyzer.segments import transcript_for_window as _transcript_for_window
from video_analyzer.vlm import (
    AgyCliAnalyzer,
    GeminiAnalyzer,
    VlmPhoto360,
    VlmPhotoFlat,
    VlmVideoBatch360,
    VlmVideoBatchFlat,
    merge_360_objects,
    merge_flat_objects,
)

__all__ = [
    "BatchJobState",
    "MediaAnalyzerPipeline",
    "PipelineConfig",
    "PreparedBatchItem",
    "_SegmentAccumulator",
    "_dedup_segment_objects",
    "_transcript_for_window",
    "compute_visual_similarity",
    "merge_similar_segments",
]


@dataclass
class PipelineConfig:
    """Runtime options for the analyzer pipeline."""

    model: str = "gemini-4-hydrogen"
    thinking_level: str = "LOW"
    media_resolution: str = "MEDIA_RESOLUTION_MEDIUM"
    runner: Literal["cli", "api"] = "cli"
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
    save_debug_sheets: Path | None = None
    layout_360_override: Layout360 | None = None


@dataclass
class _LocalPhotoData:
    resolution: list[int]
    captured_at: str | None
    gps: list[float] | None
    sharpness: float
    brightness: float
    yolo_objs: list[DetectedObject]
    vlm_img: np.ndarray


class PreparedBatchItem(BaseModel):
    """Serializable local analysis state saved to disk while a Gemini Batch API job runs."""

    clip_id: str
    media_type: MediaType
    source_path: str
    proxy_path: str | None = None
    out_file: str
    is_360: bool
    is_photo: bool
    resolution: list[int]
    request_keys: list[str]
    captured_at: str | None = None
    gps: list[float] | None = None
    # Photo-only fields
    photo_sharpness: float | None = None
    photo_brightness: float | None = None
    photo_yolo: list[DetectedObject] = Field(default_factory=list)
    # Video-only fields
    video_fps: float | None = None
    video_duration_sec: float | None = None
    seg_windows: list[tuple[int, float, float]] = Field(default_factory=list)
    seg_yolo: dict[int, list[DetectedObject]] = Field(default_factory=dict)
    seg_audio: dict[int, AudioInfo] = Field(default_factory=dict)
    seg_metrics: dict[int, tuple[float, float, float, float]] = Field(default_factory=dict)
    seg_clean_ranges: dict[int, list[float]] = Field(default_factory=dict)


class BatchJobState(BaseModel):
    """On-disk checkpoint allowing interrupted --batch jobs to resume without re-running."""

    job_name: str
    model: str
    items: list[PreparedBatchItem]


def _resize_max_width(rgb: np.ndarray, max_w: int = 1024) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w <= max_w:
        return rgb
    scale = max_w / float(w)
    return cv2.resize(rgb, (max_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _is_dark_obstructed(sharpness: float, brightness: float) -> bool:
    """Return True for pitch-dark / lens-covered / pocket segments that need no VLM call."""
    return brightness < 0.04 and sharpness < 0.08


def _assemble_photo_analysis(
    file_name: str,
    media_type: MediaType,
    is_360: bool,
    resolution: list[int],
    captured_at: str | None,
    gps: list[float] | None,
    sharpness: float | None,
    brightness: float | None,
    yolo_objs: list[DetectedObject],
    vlm_res: VlmPhoto360 | VlmPhotoFlat | None,
    fallback_summary: str = "VLM skipped (local-only YOLO analysis).",
) -> MediaAnalysis:
    if vlm_res is None:
        return MediaAnalysis(
            file=file_name,
            type=media_type,
            captured_at=captured_at,
            gps=gps,
            resolution=resolution,
            summary=fallback_summary,
            sharpness=sharpness,
            brightness=brightness,
            objects=yolo_objs,
        )

    objects = merge_360_objects(yolo_objs, vlm_res.objs) if is_360 else merge_flat_objects(yolo_objs, vlm_res.objs)
    return MediaAnalysis(
        file=file_name,
        type=media_type,
        captured_at=captured_at,
        gps=gps,
        resolution=resolution,
        summary=vlm_res.summary,
        activity=vlm_res.activity or None,
        camera_mount=vlm_res.mount or None,
        environment=vlm_res.env or None,
        tags=vlm_res.tags,
        sharpness=sharpness,
        brightness=brightness,
        objects=objects,
    )


def _build_video_segment(
    start_sec: float,
    end_sec: float,
    is_360: bool,
    metrics: tuple[float, float, float, float],
    yolo_objs: list[DetectedObject],
    audio_info: AudioInfo | None,
    vseg: object | None,
    clean_range: list[float] | None = None,
) -> VideoSegment:
    mot, stab, shp, brt = metrics
    if vseg is None:
        is_dark = _is_dark_obstructed(shp, brt)
        return VideoSegment(
            start=start_sec,
            end=end_sec,
            description="Very dark or lens obstructed." if is_dark else "VLM skipped (local-only analysis).",
            lighting="dark" if is_dark else None,
            motion=mot,
            stability=stab,
            sharpness=shp,
            brightness=brt,
            clean_range=clean_range,
            audio=audio_info,
            objects=yolo_objs,
        )

    if audio_info is not None and vseg.sounds:
        audio_info = audio_info.model_copy(update={"sounds": vseg.sounds})
    merged_objs = (
        merge_360_objects(yolo_objs, vseg.objs, seg_window=(start_sec, end_sec))
        if is_360
        else merge_flat_objects(yolo_objs, vseg.objs, seg_window=(start_sec, end_sec))
    )
    return VideoSegment(
        start=start_sec,
        end=end_sec,
        description=vseg.desc,
        lighting=vseg.light or None,
        motion=mot,
        stability=stab,
        sharpness=shp,
        brightness=brt,
        clean_range=clean_range,
        audio=audio_info,
        objects=merged_objs,
    )


def _assemble_video_analysis(
    item: MediaItem,
    meta: VideoMetadata,
    is_360: bool,
    seg_windows: list[tuple[int, float, float]],
    seg_yolo: dict[int, list[DetectedObject]],
    seg_audio: dict[int, AudioInfo],
    seg_metrics: dict[int, tuple[float, float, float, float]],
    vlm_batches: list[VlmVideoBatch360 | VlmVideoBatchFlat],
    seg_clean_ranges: dict[int, list[float]] | None = None,
) -> MediaAnalysis:
    vlm_seg_map: dict[int, object] = {}
    summaries, activities, mounts, envs, all_tags = [], [], [], [], []

    for res in vlm_batches:
        if res.summary:
            summaries.append(res.summary)
        if res.activity:
            activities.append(res.activity)
        if res.mount:
            mounts.append(res.mount)
        if res.env:
            envs.append(res.env)
        all_tags.extend(res.tags)
        for vseg in res.segs:
            vlm_seg_map[vseg.idx] = vseg

    final_segments = [
        _build_video_segment(
            start_sec=start_sec,
            end_sec=end_sec,
            is_360=is_360,
            metrics=seg_metrics[seg_idx],
            yolo_objs=seg_yolo[seg_idx],
            audio_info=seg_audio.get(seg_idx),
            vseg=vlm_seg_map.get(seg_idx),
            clean_range=(seg_clean_ranges or {}).get(seg_idx),
        )
        for seg_idx, start_sec, end_sec in seg_windows
    ]

    dedup_tags = list(dict.fromkeys(t.strip().lower() for t in all_tags if t.strip()))
    all_dark = bool(seg_windows) and all(
        _is_dark_obstructed(seg_metrics[i][2], seg_metrics[i][3]) for i, _, _ in seg_windows
    )
    fallback = "Very dark or lens obstructed footage." if all_dark else "VLM skipped (local-only analysis)."

    return MediaAnalysis(
        file=item.source_path.name,
        proxy_file=item.proxy_path.name if item.proxy_path else None,
        type=item.media_type,
        captured_at=meta.captured_at,
        gps=meta.gps,
        resolution=[meta.width, meta.height],
        duration=meta.duration_sec,
        fps=meta.fps,
        summary=" ".join(summaries) if summaries else fallback,
        activity=activities[0] if activities else None,
        camera_mount=mounts[0] if mounts else None,
        environment=envs[0] if envs else None,
        tags=dedup_tags,
        segments=final_segments,
    )


class MediaAnalyzerPipeline:
    """Orchestrates local YOLO/Whisper/metrics + Gemini 4 Hydrogen for any supported media file."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.yolo = YoloDetector(model_name=config.yolo_model, conf=config.yolo_conf)
        self.whisper = None if config.skip_whisper else WhisperTranscriber(model_size=config.whisper_model)
        self.gemini: GeminiAnalyzer | AgyCliAnalyzer | None
        if config.skip_vlm:
            self.gemini = None
        elif config.runner == "cli":
            self.gemini = AgyCliAnalyzer(
                model=config.model,
                thinking_level=config.thinking_level,
            )
        else:
            self.gemini = GeminiAnalyzer(
                model=config.model,
                thinking_level=config.thinking_level,
                media_resolution=config.media_resolution,
            )

    def _run_local_photo(self, item: MediaItem) -> _LocalPhotoData:
        is_360 = item.media_type == "photo_360"
        captured_at, gps = extract_photo_metadata(item.source_path)
        rgb = load_photo(item.analysis_path)
        h, w = rgb.shape[:2]

        if is_360:
            layout: Layout360 = self.config.layout_360_override or "dual_fisheye_sbs"
            views = project_all_views(rgb, layout=layout, out_w=640, out_h=480)
            yolo_objs = self.yolo.detect_360(views)
            sharpness = float(np.mean([compute_sharpness(f) for _, f in views]))
            brightness = float(np.mean([compute_brightness(f) for _, f in views]))
            vlm_img = make_contact_sheet(views, header_text=f"{item.clip_id} (360 photo)")
            if self.config.save_debug_sheets:
                self.config.save_debug_sheets.mkdir(parents=True, exist_ok=True)
                Image.fromarray(vlm_img).save(self.config.save_debug_sheets / f"{item.clip_id}_sheet.jpg")
        else:
            yolo_objs = self.yolo.detect_flat(rgb)
            sharpness = compute_sharpness(rgb)
            brightness = compute_brightness(rgb)
            vlm_img = _resize_max_width(rgb, max_w=1280)

        return _LocalPhotoData(
            resolution=[w, h],
            captured_at=captured_at,
            gps=gps,
            sharpness=round(sharpness, 3),
            brightness=round(brightness, 3),
            yolo_objs=yolo_objs,
            vlm_img=vlm_img,
        )

    def _process_video_frame(
        self,
        item: MediaItem,
        ts: float,
        rgb: np.ndarray,
        is_360: bool,
        layout: Layout360,
        acc: _SegmentAccumulator,
    ) -> None:
        if is_360:
            views = project_all_views(rgb, layout=layout, out_w=640, out_h=480)
            sharp = float(np.mean([compute_sharpness(f) for _, f in views]))
            bright = float(np.mean([compute_brightness(f) for _, f in views]))
            objs = self.yolo.detect_360(views)
            visual = (
                make_contact_sheet(
                    views,
                    header_text=f"{item.clip_id} | {acc.start_sec:.1f}s - {acc.end_sec:.1f}s (t={ts:.1f}s)",
                )
                if sharp > acc.best_sharpness
                else None
            )
        else:
            sharp = compute_sharpness(rgb)
            bright = compute_brightness(rgb)
            objs = self.yolo.detect_flat(rgb)
            visual = _resize_max_width(rgb, max_w=1024) if sharp > acc.best_sharpness else None

        acc.sharpnesses.append(sharp)
        acc.brightnesses.append(bright)
        acc.raw_objects.extend((ts, o) for o in objs)
        if visual is not None:
            acc.best_sharpness = sharp
            acc.best_visual = visual

    def _run_local_video(self, item: MediaItem):
        is_360 = item.media_type == "video_360"
        meta = probe_video(item.analysis_path, is_360=is_360)
        layout: Layout360 = self.config.layout_360_override or meta.layout_360 or "dual_fisheye_sbs"

        audio_16k = extract_audio_mono_16k(item.analysis_path) if meta.has_audio else None
        transcript_chunks: list[TranscriptChunk] = (
            self.whisper.transcribe(audio_16k) if audio_16k is not None and self.whisper is not None else []
        )

        seg_len = max(1.0, self.config.segment_sec)
        accumulators: dict[int, _SegmentAccumulator] = {}
        prev_rgb: np.ndarray | None = None

        for ts, rgb in sample_video_frames(item.analysis_path, sample_fps=self.config.sample_fps, is_360=is_360):
            seg_idx = int(ts // seg_len)
            acc = accumulators.get(seg_idx)
            if acc is None:
                start_s = round(seg_idx * seg_len, 2)
                end_s = round(min(meta.duration_sec or (start_s + seg_len), start_s + seg_len), 2)
                acc = _SegmentAccumulator(index=seg_idx, start_sec=start_s, end_sec=end_s)
                accumulators[seg_idx] = acc

            acc.motions.append(compute_motion(prev_rgb, rgb))
            prev_rgb = rgb
            self._process_video_frame(item, ts, rgb, is_360, layout, acc)

        ordered_accs = merge_similar_segments(
            [accumulators[k] for k in sorted(accumulators.keys())],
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

        seg_yolo: dict[int, list[DetectedObject]] = {}
        seg_audio: dict[int, AudioInfo] = {}
        seg_metrics: dict[int, tuple[float, float, float, float]] = {}

        for acc in ordered_accs:
            seg_yolo[acc.index] = _dedup_segment_objects(acc.raw_objects, is_360=is_360)[
                : self.config.max_yolo_per_segment
            ]
            seg_metrics[acc.index] = (
                round(float(np.mean(acc.motions)) if acc.motions else 0.0, 3),
                compute_stability(acc.motions),
                round(float(np.mean(acc.sharpnesses)) if acc.sharpnesses else 0.0, 3),
                round(float(np.mean(acc.brightnesses)) if acc.brightnesses else 0.0, 3),
            )
            if meta.has_audio:
                transcript = _transcript_for_window(transcript_chunks, acc.start_sec, acc.end_sec)
                seg_audio[acc.index] = AudioInfo(
                    energy=compute_rms_energy(audio_16k, acc.start_sec, acc.end_sec),
                    has_speech=bool(transcript),
                    transcript=transcript or None,
                    sounds=None,
                )

        return meta, ordered_accs, seg_yolo, seg_audio, seg_metrics

    def _video_payloads_and_images(
        self,
        batch: list[_SegmentAccumulator],
        seg_yolo: dict[int, list[DetectedObject]],
        seg_audio: dict[int, AudioInfo],
        seg_metrics: dict[int, tuple[float, float, float, float]],
    ) -> tuple[list[dict], list[np.ndarray]]:
        payloads: list[dict] = []
        images: list[np.ndarray] = []
        for acc in batch:
            if acc.best_visual is None:
                continue
            mot, _stab, shp, brt = seg_metrics[acc.index]
            if _is_dark_obstructed(shp, brt):
                continue
            audio = seg_audio.get(acc.index)
            payloads.append(
                {
                    "segment_index": acc.index,
                    "start_sec": acc.start_sec,
                    "end_sec": acc.end_sec,
                    "motion_score": mot,
                    "sharpness_score": shp,
                    "transcript": (audio.transcript or "") if audio else "",
                    "audio_rms_energy": audio.energy if audio else 0.0,
                    "yolo_objects": seg_yolo[acc.index],
                }
            )
            images.append(acc.best_visual)
        return payloads, images

    # --- Interactive mode ---

    def analyze(self, item: MediaItem) -> MediaAnalysis:
        if self.gemini is not None:
            self.gemini.reset_last_usage()
        if item.media_type in ("photo_360", "photo_flat"):
            return self._analyze_photo(item)
        return self._analyze_video(item)

    def _analyze_photo(self, item: MediaItem) -> MediaAnalysis:
        is_360 = item.media_type == "photo_360"
        local = self._run_local_photo(item)
        vlm_res: VlmPhoto360 | VlmPhotoFlat | None = None
        if self.gemini is not None:
            vlm_res = (
                self.gemini.describe_photo_360(local.vlm_img, local.yolo_objs)
                if is_360
                else self.gemini.describe_photo_flat(local.vlm_img, local.yolo_objs)
            )
        return _assemble_photo_analysis(
            file_name=item.source_path.name,
            media_type=item.media_type,
            is_360=is_360,
            resolution=local.resolution,
            captured_at=local.captured_at,
            gps=local.gps,
            sharpness=local.sharpness,
            brightness=local.brightness,
            yolo_objs=local.yolo_objs,
            vlm_res=vlm_res,
        )

    def _analyze_video(self, item: MediaItem) -> MediaAnalysis:
        is_360 = item.media_type == "video_360"
        meta, ordered_accs, seg_yolo, seg_audio, seg_metrics = self._run_local_video(item)
        vlm_batches: list[VlmVideoBatch360 | VlmVideoBatchFlat] = []

        if self.gemini is not None and ordered_accs:
            batch_size = max(1, self.config.batch_segments)
            for start in range(0, len(ordered_accs), batch_size):
                batch = ordered_accs[start : start + batch_size]
                payloads, images = self._video_payloads_and_images(batch, seg_yolo, seg_audio, seg_metrics)
                if not payloads:
                    continue
                res = (
                    self.gemini.describe_video_360(payloads, images)
                    if is_360
                    else self.gemini.describe_video_flat(payloads, images)
                )
                vlm_batches.append(res)

        return _assemble_video_analysis(
            item=item,
            meta=meta,
            is_360=is_360,
            seg_windows=[(a.index, a.start_sec, a.end_sec) for a in ordered_accs],
            seg_yolo=seg_yolo,
            seg_audio=seg_audio,
            seg_metrics=seg_metrics,
            vlm_batches=vlm_batches,
            seg_clean_ranges={a.index: cr for a in ordered_accs if (cr := compute_clean_range(a)) is not None},
        )

    # --- Batch API mode ---

    def build_batch_item(
        self,
        item: MediaItem,
        out_file: Path,
    ) -> tuple[PreparedBatchItem, list[dict]]:
        """Run local YOLO/Whisper/dewarping for one item and return (PreparedBatchItem, jsonl_entries)."""
        assert self.gemini is not None, "Batch API mode requires Gemini to be enabled."
        is_photo = item.media_type in ("photo_360", "photo_flat")
        is_360 = item.media_type in ("photo_360", "video_360")

        if is_photo:
            local = self._run_local_photo(item)
            key = f"{item.clip_id}::photo"
            entry = (
                self.gemini.build_batch_entry_photo_360(key, local.vlm_img, local.yolo_objs)
                if is_360
                else self.gemini.build_batch_entry_photo_flat(key, local.vlm_img, local.yolo_objs)
            )
            prepared = PreparedBatchItem(
                clip_id=item.clip_id,
                media_type=item.media_type,
                source_path=str(item.source_path),
                proxy_path=str(item.proxy_path) if item.proxy_path else None,
                out_file=str(out_file),
                is_360=is_360,
                is_photo=True,
                resolution=local.resolution,
                request_keys=[key],
                captured_at=local.captured_at,
                gps=local.gps,
                photo_sharpness=local.sharpness,
                photo_brightness=local.brightness,
                photo_yolo=local.yolo_objs,
            )
            return prepared, [entry]

        meta, ordered_accs, seg_yolo, seg_audio, seg_metrics = self._run_local_video(item)
        request_keys: list[str] = []
        entries: list[dict] = []
        batch_size = max(1, self.config.batch_segments)

        for chunk_idx, start in enumerate(range(0, len(ordered_accs), batch_size)):
            batch = ordered_accs[start : start + batch_size]
            payloads, images = self._video_payloads_and_images(batch, seg_yolo, seg_audio, seg_metrics)
            if not payloads:
                continue
            key = f"{item.clip_id}::chunk{chunk_idx}"
            entry = (
                self.gemini.build_batch_entry_video_360(key, payloads, images)
                if is_360
                else self.gemini.build_batch_entry_video_flat(key, payloads, images)
            )
            entries.append(entry)
            request_keys.append(key)

        prepared = PreparedBatchItem(
            clip_id=item.clip_id,
            media_type=item.media_type,
            source_path=str(item.source_path),
            proxy_path=str(item.proxy_path) if item.proxy_path else None,
            out_file=str(out_file),
            is_360=is_360,
            is_photo=False,
            resolution=[meta.width, meta.height],
            request_keys=request_keys,
            captured_at=meta.captured_at,
            gps=meta.gps,
            video_fps=meta.fps,
            video_duration_sec=meta.duration_sec,
            seg_windows=[(a.index, a.start_sec, a.end_sec) for a in ordered_accs],
            seg_yolo=seg_yolo,
            seg_audio=seg_audio,
            seg_metrics=seg_metrics,
            seg_clean_ranges={a.index: cr for a in ordered_accs if (cr := compute_clean_range(a)) is not None},
        )
        return prepared, entries

    def prepare_batch_item(
        self,
        item: MediaItem,
        out_file: Path,
        jsonl_fp: IO[str],
    ) -> PreparedBatchItem:
        """Run local YOLO/Whisper/dewarping for one item and stream its Gemini request(s) to JSONL."""
        prepared, entries = self.build_batch_item(item, out_file)
        for entry in entries:
            jsonl_fp.write(json.dumps(entry) + "\n")
        return prepared

    @staticmethod
    def finalize_batch_item(
        prepared: PreparedBatchItem,
        raw_responses: dict[str, str],
    ) -> MediaAnalysis:
        """Merge Gemini Batch API JSON response(s) with local analysis state."""
        src_path = Path(prepared.source_path)
        proxy_path = Path(prepared.proxy_path) if prepared.proxy_path else None

        if prepared.is_photo:
            text = raw_responses.get(prepared.request_keys[0])
            vlm_res: VlmPhoto360 | VlmPhotoFlat | None = None
            if text:
                vlm_res = (
                    VlmPhoto360.model_validate_json(text) if prepared.is_360 else VlmPhotoFlat.model_validate_json(text)
                )
            return _assemble_photo_analysis(
                file_name=src_path.name,
                media_type=prepared.media_type,
                is_360=prepared.is_360,
                resolution=prepared.resolution,
                captured_at=prepared.captured_at,
                gps=prepared.gps,
                sharpness=prepared.photo_sharpness,
                brightness=prepared.photo_brightness,
                yolo_objs=prepared.photo_yolo,
                vlm_res=vlm_res,
                fallback_summary="Batch response missing for this photo.",
            )

        item = MediaItem(
            clip_id=prepared.clip_id,
            media_type=prepared.media_type,
            source_path=src_path,
            analysis_path=proxy_path or src_path,
            proxy_path=proxy_path,
        )
        meta = VideoMetadata(
            width=prepared.resolution[0],
            height=prepared.resolution[1],
            fps=prepared.video_fps or 30.0,
            duration_sec=prepared.video_duration_sec or 0.0,
            video_stream_count=1,
            has_audio=bool(prepared.seg_audio),
            captured_at=prepared.captured_at,
            gps=prepared.gps,
        )
        vlm_cls = VlmVideoBatch360 if prepared.is_360 else VlmVideoBatchFlat
        vlm_batches = []
        for k in prepared.request_keys:
            text = raw_responses.get(k)
            if not text:
                continue
            try:
                vlm_batches.append(vlm_cls.model_validate_json(text))
            except Exception:
                # Caller checks for missing/failed chunks and can re-run just that clip
                continue

        return _assemble_video_analysis(
            item=item,
            meta=meta,
            is_360=prepared.is_360,
            seg_windows=prepared.seg_windows,
            seg_yolo=prepared.seg_yolo,
            seg_audio=prepared.seg_audio,
            seg_metrics=prepared.seg_metrics,
            seg_clean_ranges=prepared.seg_clean_ranges,
            vlm_batches=vlm_batches,
        )
