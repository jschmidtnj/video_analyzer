"""Unit tests for 360-degree projection, dewarping, and spherical coordinate math."""

from __future__ import annotations

import numpy as np
import pytest

from video_analyzer.projection import (
    DEFAULT_360_VIEWS,
    ViewSpec,
    angular_distance_deg,
    bbox_to_spherical,
    make_contact_sheet,
    project_all_views,
    project_view,
)


def test_bbox_to_spherical_centers_for_cardinal_views():
    for view in DEFAULT_360_VIEWS:
        yaw, pitch, w, h = bbox_to_spherical(
            x1=270, y1=190, x2=370, y2=290, tile_w=640, tile_h=480, view=view
        )
        # Allow +-180 equivalence for BACK view
        expected_yaw = view.yaw_deg
        if abs(expected_yaw) == 180.0:
            assert abs(abs(yaw) - 180.0) < 0.5
        else:
            assert yaw == pytest.approx(expected_yaw, abs=0.5)
        assert pitch == pytest.approx(0.0, abs=0.5)
        assert 15.0 < w < 30.0
        assert 15.0 < h < 30.0


def test_bbox_to_spherical_pitch_sign():
    view = ViewSpec(name="FRONT", yaw_deg=0.0, pitch_deg=0.0, fov_deg=90.0)
    # Upper half of image should have positive pitch (looking up)
    _, pitch_up, _, _ = bbox_to_spherical(280, 40, 360, 120, 640, 480, view)
    # Lower half of image should have negative pitch (looking down)
    _, pitch_down, _, _ = bbox_to_spherical(280, 360, 360, 440, 640, 480, view)
    assert pitch_up > 15.0
    assert pitch_down < -15.0


def test_angular_distance_wraps_across_180_seam():
    assert angular_distance_deg(175.0, 0.0, -175.0, 0.0) == pytest.approx(10.0, abs=0.1)
    assert angular_distance_deg(0.0, 0.0, 90.0, 0.0) == pytest.approx(90.0, abs=0.1)
    assert angular_distance_deg(0.0, 0.0, 0.0, 90.0) == pytest.approx(90.0, abs=0.1)
    assert angular_distance_deg(45.0, -20.0, 45.0, -20.0) == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("layout", ["dual_fisheye_sbs", "equirectangular"])
def test_project_all_views_shapes(layout):
    src = np.zeros((400, 800, 3), dtype=np.uint8)
    src[:, :400] = (255, 0, 0)  # front half red
    src[:, 400:] = (0, 0, 255)  # back half blue

    views = project_all_views(src, layout=layout, out_w=160, out_h=120)
    assert len(views) == 4
    for _spec, frame in views:
        assert frame.shape == (120, 160, 3)
        assert frame.dtype == np.uint8


def test_dual_fisheye_front_and_back_hemispheres():
    src = np.zeros((400, 800, 3), dtype=np.uint8)
    src[:, :400] = (200, 10, 10)  # left circle (front) = red
    src[:, 400:] = (10, 10, 200)  # right circle (back) = blue

    front = project_view(src, "dual_fisheye_sbs", DEFAULT_360_VIEWS[0], out_w=100, out_h=100)
    back = project_view(src, "dual_fisheye_sbs", DEFAULT_360_VIEWS[2], out_w=100, out_h=100)
    # Center pixel of front view should be red; center pixel of back view should be blue
    assert front[50, 50, 0] > 180 and front[50, 50, 2] < 30
    assert back[50, 50, 2] > 180 and back[50, 50, 0] < 30


def test_make_contact_sheet_dimensions():
    src = np.zeros((200, 400, 3), dtype=np.uint8)
    views = project_all_views(src, layout="dual_fisheye_sbs", out_w=160, out_h=120)

    sheet_no_hdr = make_contact_sheet(views, tile_w=160, tile_h=120)
    assert sheet_no_hdr.shape == (240, 320, 3)

    sheet_with_hdr = make_contact_sheet(views, tile_w=160, tile_h=120, header_text="test")
    assert sheet_with_hdr.shape == (274, 320, 3)
