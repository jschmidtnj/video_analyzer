"""YOLO + VLM object matching and merging for 360-degree spherical and flat 2D detections."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from video_analyzer.projection import angular_distance_deg
from video_analyzer.schemas import DetectedObject, ObjectPosition

if TYPE_CHECKING:
    from video_analyzer.vlm import VlmObject360, VlmObjectFlat


def _obj_ref_360(o: DetectedObject) -> tuple[float, float] | None:
    if o.yaw is not None and o.pitch is not None:
        return (o.yaw, o.pitch)
    if o.positions and o.positions[0].yaw is not None and o.positions[0].pitch is not None:
        return (o.positions[0].yaw, o.positions[0].pitch)
    return None


def _obj_ref_flat(o: DetectedObject) -> list[float] | None:
    if o.bbox is not None:
        return o.bbox
    if o.positions and o.positions[0].bbox is not None:
        return o.positions[0].bbox
    return None


def _match_yolo_360(v: VlmObject360, yolo_objs: list[DetectedObject], used: set[int]) -> int | None:
    if v.yid is not None and 0 <= v.yid < len(yolo_objs) and v.yid not in used:
        return v.yid
    if v.yaw is None or v.pitch is None:
        return None

    best_idx, best_dist = None, 25.0
    for i, y in enumerate(yolo_objs):
        if i in used:
            continue
        ref = _obj_ref_360(y)
        if ref is None:
            continue
        d = angular_distance_deg(ref[0], ref[1], v.yaw, v.pitch)
        label_match = y.label.lower() in v.lbl.lower() or v.lbl.lower() in y.label.lower()
        if (d < best_dist and label_match) or d < 8.0:
            best_dist, best_idx = d, i
    return best_idx


def _build_360_object(
    label: str,
    description: str,
    facing_camera: bool | None,
    seg_window: tuple[float, float] | None,
    *,
    prominence: Literal["primary", "secondary", "background"] | None = None,
    yolo_match: DetectedObject | None = None,
    yaw: float | None = None,
    pitch: float | None = None,
    w: float | None = None,
    h: float | None = None,
) -> DetectedObject:
    if yolo_match is not None:
        if seg_window is None:
            return DetectedObject(
                label=label,
                description=description,
                prominence=prominence,
                facing_camera=facing_camera,
                yaw=yolo_match.yaw,
                pitch=yolo_match.pitch,
                w=yolo_match.w,
                h=yolo_match.h,
            )
        positions = yolo_match.positions or [
            ObjectPosition(
                start=seg_window[0],
                end=seg_window[1],
                yaw=yolo_match.yaw,
                pitch=yolo_match.pitch,
                w=yolo_match.w,
                h=yolo_match.h,
            )
        ]
        return DetectedObject(
            label=label,
            description=description,
            prominence=prominence,
            facing_camera=facing_camera,
            positions=positions,
        )

    assert yaw is not None and pitch is not None
    c_yaw = round(max(-180.0, min(180.0, yaw)), 1)
    c_pitch = round(max(-90.0, min(90.0, pitch)), 1)
    c_w = round(max(1.0, min(360.0, w if w is not None else 30.0)), 1)
    c_h = round(max(1.0, min(180.0, h if h is not None else 20.0)), 1)
    if seg_window is None:
        return DetectedObject(
            label=label,
            description=description,
            prominence=prominence,
            facing_camera=facing_camera,
            yaw=c_yaw,
            pitch=c_pitch,
            w=c_w,
            h=c_h,
        )
    return DetectedObject(
        label=label,
        description=description,
        prominence=prominence,
        facing_camera=facing_camera,
        positions=[ObjectPosition(start=seg_window[0], end=seg_window[1], yaw=c_yaw, pitch=c_pitch, w=c_w, h=c_h)],
    )


def merge_360_objects(
    yolo_objs: list[DetectedObject],
    vlm_objs: list[VlmObject360],
    seg_window: tuple[float, float] | None = None,
) -> list[DetectedObject]:
    """Combine YOLO spherical detections with VLM-enriched/additional 360-degree objects."""
    merged: list[DetectedObject] = []
    used_yolo: set[int] = set()

    for v in vlm_objs:
        match_idx = _match_yolo_360(v, yolo_objs, used_yolo)
        if match_idx is not None:
            used_yolo.add(match_idx)
            merged.append(
                _build_360_object(v.lbl, v.desc, v.face, seg_window, prominence=v.prom, yolo_match=yolo_objs[match_idx])
            )
        elif v.yaw is not None and v.pitch is not None:
            merged.append(
                _build_360_object(
                    v.lbl, v.desc, v.face, seg_window, prominence=v.prom, yaw=v.yaw, pitch=v.pitch, w=v.w, h=v.h
                )
            )

    merged.extend(y for i, y in enumerate(yolo_objs) if i not in used_yolo)
    return merged


def _match_yolo_flat(v: VlmObjectFlat, yolo_objs: list[DetectedObject], used: set[int]) -> int | None:
    if v.yid is not None and 0 <= v.yid < len(yolo_objs) and v.yid not in used:
        return v.yid
    if v.box is None or len(v.box) != 4:
        return None

    best_idx, best_dist = None, 0.2
    vcx, vcy = 0.5 * (v.box[0] + v.box[2]), 0.5 * (v.box[1] + v.box[3])
    for i, y in enumerate(yolo_objs):
        if i in used:
            continue
        y_box = _obj_ref_flat(y)
        if y_box is None:
            continue
        ycx, ycy = 0.5 * (y_box[0] + y_box[2]), 0.5 * (y_box[1] + y_box[3])
        dist = float(np.hypot(vcx - ycx, vcy - ycy))
        label_match = y.label.lower() in v.lbl.lower() or v.lbl.lower() in y.label.lower()
        if (dist < best_dist and label_match) or dist < 0.06:
            best_dist, best_idx = dist, i
    return best_idx


def _build_flat_object(
    label: str,
    description: str,
    facing_camera: bool | None,
    seg_window: tuple[float, float] | None,
    *,
    prominence: Literal["primary", "secondary", "background"] | None = None,
    yolo_match: DetectedObject | None = None,
    box: list[float] | None = None,
) -> DetectedObject:
    if yolo_match is not None:
        if seg_window is None:
            return DetectedObject(
                label=label,
                description=description,
                prominence=prominence,
                facing_camera=facing_camera,
                bbox=yolo_match.bbox,
            )
        positions = yolo_match.positions or [
            ObjectPosition(start=seg_window[0], end=seg_window[1], bbox=yolo_match.bbox)
        ]
        return DetectedObject(
            label=label,
            description=description,
            prominence=prominence,
            facing_camera=facing_camera,
            positions=positions,
        )

    assert box is not None
    c_box = [round(max(0.0, min(1.0, float(c))), 4) for c in box]
    if seg_window is None:
        return DetectedObject(
            label=label, description=description, prominence=prominence, facing_camera=facing_camera, bbox=c_box
        )
    return DetectedObject(
        label=label,
        description=description,
        prominence=prominence,
        facing_camera=facing_camera,
        positions=[ObjectPosition(start=seg_window[0], end=seg_window[1], bbox=c_box)],
    )


def merge_flat_objects(
    yolo_objs: list[DetectedObject],
    vlm_objs: list[VlmObjectFlat],
    seg_window: tuple[float, float] | None = None,
) -> list[DetectedObject]:
    """Combine YOLO 2D boxes with VLM-enriched/additional flat objects."""
    merged: list[DetectedObject] = []
    used_yolo: set[int] = set()

    for v in vlm_objs:
        match_idx = _match_yolo_flat(v, yolo_objs, used_yolo)
        if match_idx is not None:
            used_yolo.add(match_idx)
            merged.append(
                _build_flat_object(
                    v.lbl, v.desc, v.face, seg_window, prominence=v.prom, yolo_match=yolo_objs[match_idx]
                )
            )
        elif v.box is not None and len(v.box) == 4:
            merged.append(_build_flat_object(v.lbl, v.desc, v.face, seg_window, prominence=v.prom, box=v.box))

    merged.extend(y for i, y in enumerate(yolo_objs) if i not in used_yolo)
    return merged
