"""360-degree projection, dual-fisheye dewarping, and spherical bounding box math."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import cv2
import numpy as np

Layout360 = Literal["dual_fisheye_sbs", "equirectangular"]


@dataclass(frozen=True)
class ViewSpec:
    """Virtual rectilinear camera looking in a specific 360-degree direction."""

    name: str
    yaw_deg: float
    pitch_deg: float = 0.0
    fov_deg: float = 100.0


# 4 overlapping 100-degree horizontal views cover the full 360-degree horizon
# with 10-degree overlap at each boundary so objects on seams aren't missed.
DEFAULT_360_VIEWS: tuple[ViewSpec, ...] = (
    ViewSpec(name="FRONT (0 deg)", yaw_deg=0.0, pitch_deg=0.0, fov_deg=100.0),
    ViewSpec(name="RIGHT (+90 deg)", yaw_deg=90.0, pitch_deg=0.0, fov_deg=100.0),
    ViewSpec(name="BACK (180 deg)", yaw_deg=180.0, pitch_deg=0.0, fov_deg=100.0),
    ViewSpec(name="LEFT (-90 deg)", yaw_deg=-90.0, pitch_deg=0.0, fov_deg=100.0),
)


def _pixel_to_world_rays(
    u: np.ndarray,
    v: np.ndarray,
    out_w: int,
    out_h: int,
    yaw_deg: float,
    pitch_deg: float,
    fov_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert pixel coordinates on a rectilinear view to unit world rays (wx, wy, wz).

    Coordinate convention:
      +Z: forward (yaw=0, pitch=0)
      +X: right   (yaw=+90, pitch=0)
      +Y: up      (pitch=+90)
    """
    fov_rad = np.deg2rad(fov_deg)
    f = (out_w * 0.5) / np.tan(fov_rad * 0.5)

    lx = u - (out_w * 0.5)
    ly = -((v) - (out_h * 0.5))
    lz = np.full_like(lx, f, dtype=np.float32)

    norm = np.sqrt(lx * lx + ly * ly + lz * lz)
    lx /= norm
    ly /= norm
    lz /= norm

    p = np.deg2rad(pitch_deg)
    y = np.deg2rad(yaw_deg)
    cos_p, sin_p = np.cos(p), np.sin(p)
    cos_y, sin_y = np.cos(y), np.sin(y)

    # Rotate by pitch (tilt up)
    x1 = lx
    y1 = ly * cos_p + lz * sin_p
    z1 = -ly * sin_p + lz * cos_p

    # Rotate by yaw (pan right)
    wx = x1 * cos_y + z1 * sin_y
    wy = y1
    wz = -x1 * sin_y + z1 * cos_y

    return wx.astype(np.float32), wy.astype(np.float32), wz.astype(np.float32)


@lru_cache(maxsize=32)
def _build_remap_tables(
    src_h: int,
    src_w: int,
    layout: Layout360,
    out_w: int,
    out_h: int,
    yaw_deg: float,
    pitch_deg: float,
    fov_deg: float,
    lens_fov_deg: float = 195.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build cached cv2.remap (map_x, map_y) tables for fast dewarping."""
    u = np.arange(out_w, dtype=np.float32)
    v = np.arange(out_h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    wx, wy, wz = _pixel_to_world_rays(uu, vv, out_w, out_h, yaw_deg, pitch_deg, fov_deg)

    if layout == "equirectangular":
        lon = np.arctan2(wx, wz)  # [-pi, pi]
        lat = np.arcsin(np.clip(wy, -1.0, 1.0))  # [-pi/2, pi/2]
        map_x = ((lon / (2.0 * np.pi)) + 0.5) * (src_w - 1)
        map_y = (0.5 - (lat / np.pi)) * (src_h - 1)
        return map_x.astype(np.float32), map_y.astype(np.float32)

    # Dual-fisheye side-by-side: left half = front lens (+Z), right half = back lens (-Z)
    half_w = src_w * 0.5
    radius = min(half_w * 0.5, src_h * 0.5) * 0.98
    lens_half_rad = np.deg2rad(lens_fov_deg * 0.5)

    front_mask = wz >= 0.0

    # Front lens (+Z optical axis, +X right, -Y down in image)
    theta_f = np.arccos(np.clip(wz, -1.0, 1.0))
    phi_f = np.arctan2(-wy, wx)
    r_f = (theta_f / lens_half_rad) * radius
    fx = (half_w * 0.5) + r_f * np.cos(phi_f)
    fy = (src_h * 0.5) + r_f * np.sin(phi_f)

    # Back lens (-Z optical axis, -X right when looking backward, -Y down in image)
    theta_b = np.arccos(np.clip(-wz, -1.0, 1.0))
    phi_b = np.arctan2(-wy, -wx)
    r_b = (theta_b / lens_half_rad) * radius
    bx = (half_w * 1.5) + r_b * np.cos(phi_b)
    by = (src_h * 0.5) + r_b * np.sin(phi_b)

    map_x = np.where(front_mask, fx, bx).astype(np.float32)
    map_y = np.where(front_mask, fy, by).astype(np.float32)
    return map_x, map_y


def project_view(
    src_frame: np.ndarray,
    layout: Layout360,
    view: ViewSpec,
    out_w: int = 640,
    out_h: int = 480,
    lens_fov_deg: float = 195.0,
) -> np.ndarray:
    """Project a 360-degree source frame into a flat rectilinear view."""
    src_h, src_w = src_frame.shape[:2]
    map_x, map_y = _build_remap_tables(
        src_h=src_h,
        src_w=src_w,
        layout=layout,
        out_w=out_w,
        out_h=out_h,
        yaw_deg=view.yaw_deg,
        pitch_deg=view.pitch_deg,
        fov_deg=view.fov_deg,
        lens_fov_deg=lens_fov_deg,
    )
    return cv2.remap(
        src_frame,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP if layout == "equirectangular" else cv2.BORDER_CONSTANT,
    )


def project_all_views(
    src_frame: np.ndarray,
    layout: Layout360,
    views: tuple[ViewSpec, ...] = DEFAULT_360_VIEWS,
    out_w: int = 640,
    out_h: int = 480,
) -> list[tuple[ViewSpec, np.ndarray]]:
    """Project a 360-degree frame into all configured rectilinear views."""
    return [(v, project_view(src_frame, layout, v, out_w=out_w, out_h=out_h)) for v in views]


def bbox_to_spherical(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    tile_w: int,
    tile_h: int,
    view: ViewSpec,
) -> tuple[float, float, float, float]:
    """Convert a 2D pixel bounding box on a rectilinear view to (yaw, pitch, w, h) in degrees."""
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    pts_u = np.array([cx, x1, x2, cx, cx], dtype=np.float32)
    pts_v = np.array([cy, cy, cy, y1, y2], dtype=np.float32)
    wx, wy, wz = _pixel_to_world_rays(
        pts_u, pts_v, tile_w, tile_h, view.yaw_deg, view.pitch_deg, view.fov_deg
    )

    yaw_deg = float(np.rad2deg(np.arctan2(wx[0], wz[0])))
    pitch_deg = float(np.rad2deg(np.arcsin(np.clip(wy[0], -1.0, 1.0))))

    dot_w = float(np.clip(wx[1] * wx[2] + wy[1] * wy[2] + wz[1] * wz[2], -1.0, 1.0))
    ang_w = float(np.rad2deg(np.arccos(dot_w)))

    dot_h = float(np.clip(wx[3] * wx[4] + wy[3] * wy[4] + wz[3] * wz[4], -1.0, 1.0))
    ang_h = float(np.rad2deg(np.arccos(dot_h)))

    return (round(yaw_deg, 1), round(pitch_deg, 1), round(ang_w, 1), round(ang_h, 1))


def angular_distance_deg(yaw_a: float, pitch_a: float, yaw_b: float, pitch_b: float) -> float:
    """Great-circle angular distance in degrees between two (yaw, pitch) directions."""
    ya, pa = np.deg2rad(yaw_a), np.deg2rad(pitch_a)
    yb, pb = np.deg2rad(yaw_b), np.deg2rad(pitch_b)

    va = np.array([np.cos(pa) * np.sin(ya), np.sin(pa), np.cos(pa) * np.cos(ya)])
    vb = np.array([np.cos(pb) * np.sin(yb), np.sin(pb), np.cos(pb) * np.cos(yb)])
    dot = float(np.clip(np.dot(va, vb), -1.0, 1.0))
    return float(np.rad2deg(np.arccos(dot)))


def make_contact_sheet(
    views_and_frames: list[tuple[ViewSpec, np.ndarray]],
    tile_w: int = 384,
    tile_h: int = 288,
    header_text: str | None = None,
) -> np.ndarray:
    """Create a labeled 2x2 contact sheet from 4 projected 360-degree views (RGB).

    Default 384x288 tiles produce a 768x576 grid (768x604 with header) that fits
    cleanly within a single 768x768 Gemini vision tile.
    """
    labeled_tiles: list[np.ndarray] = []
    for view, frame in views_and_frames[:4]:
        tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        banner_w = min(tile_w, 185)
        cv2.rectangle(tile, (0, 0), (banner_w, 24), (15, 15, 15), -1)
        cv2.putText(
            tile,
            view.name,
            (6, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        labeled_tiles.append(tile)

    while len(labeled_tiles) < 4:
        labeled_tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

    top = np.hstack([labeled_tiles[0], labeled_tiles[1]])
    bot = np.hstack([labeled_tiles[2], labeled_tiles[3]])
    grid = np.vstack([top, bot])

    if header_text:
        bar = np.zeros((28, grid.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            bar,
            header_text,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        grid = np.vstack([bar, grid])

    return grid
