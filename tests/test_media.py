"""Unit tests for media discovery, Insta360 LRV/INSV pairing, and photo loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from video_analyzer.media import discover_media, load_photo


def test_discover_media_pairs_insta360_and_classifies_all_types(tmp_path: Path):
    # Paired Insta360 INSV (_00_ and _10_) + LRV -> should collapse to 1 item analyzed via LRV
    (tmp_path / "VID_20261205_004327_00_013.insv").touch()
    (tmp_path / "VID_20261205_004327_10_013.insv").touch()
    (tmp_path / "LRV_20261205_004327_01_013.lrv").touch()

    # Orphan LRV (no matching INSV) and orphan INSV (no matching LRV) -> both skipped
    (tmp_path / "LRV_20261205_010000_01_014.lrv").touch()
    (tmp_path / "VID_20261205_010500_00_015.insv").touch()

    # 360 photo, flat video, flat photo, plus ignored dotfile and unsupported txt
    (tmp_path / "IMG_20261206_182041_00_027.insp").touch()
    (tmp_path / "clip.mp4").touch()
    (tmp_path / "photo.JPG").touch()
    (tmp_path / ".DS_Store").touch()
    (tmp_path / "notes.txt").touch()

    items = discover_media(tmp_path)
    by_id = {i.clip_id: i for i in items}

    assert len(items) == 4
    assert "LRV_20261205_010000_01_014" not in by_id
    assert "VID_20261205_010500_00_015" not in by_id

    paired = by_id["VID_20261205_004327_00_013"]
    assert paired.media_type == "video_360"
    assert paired.source_path.name == "VID_20261205_004327_00_013.insv"
    assert paired.analysis_path.name == "LRV_20261205_004327_01_013.lrv"
    assert paired.proxy_path is not None and paired.proxy_path.name == "LRV_20261205_004327_01_013.lrv"

    assert by_id["IMG_20261206_182041_00_027"].media_type == "photo_360"
    assert by_id["clip"].media_type == "video_flat"
    assert by_id["photo"].media_type == "photo_flat"


def test_discover_media_single_file(tmp_path: Path):
    f = tmp_path / "beach.png"
    f.touch()
    items = discover_media(f)
    assert len(items) == 1
    assert items[0].media_type == "photo_flat"
    assert items[0].source_path == f


def test_load_photo_returns_rgb_uint8(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    arr = np.zeros((64, 96, 3), dtype=np.uint8)
    arr[:, :, 1] = 200
    Image.fromarray(arr).save(img_path)

    loaded = load_photo(img_path)
    assert loaded.shape == (64, 96, 3)
    assert loaded.dtype == np.uint8
    assert loaded[10, 10, 1] == 200


def test_metadata_helpers_parse_timestamp_and_filter_null_island():
    from video_analyzer.media import _filename_timestamp_fallback, _parse_iso6709

    assert _filename_timestamp_fallback(Path("VID_20261205_004327_00_013.insv")) == "2026-12-05T00:43:27"
    assert _filename_timestamp_fallback(Path("beach.jpg")) is None

    assert _parse_iso6709("+21.2769-157.8268/") == [21.2769, -157.8268]
    assert _parse_iso6709("+00.0000+000.0000/") is None
