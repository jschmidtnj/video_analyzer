"""Tests for on-demand Google Drive media fetching."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from video_director.exporter import export_editor_bundle
from video_director.remote import ENV_GDRIVE_FOLDER_ID, DriveMediaFetcher, parse_drive_folder_ids
from video_director.schemas import CameraKeyframe, EditPlan, PlannedScene


def test_parse_drive_folder_ids_handles_raw_urls_and_csv() -> None:
    raw = "abc123, https://drive.google.com/drive/folders/def456?usp=sharing , abc123 , "
    assert parse_drive_folder_ids(raw) == ["abc123", "def456"]
    assert parse_drive_folder_ids(None) == []
    assert parse_drive_folder_ids("   ") == []


def test_fetcher_from_env(monkeypatch) -> None:
    monkeypatch.delenv(ENV_GDRIVE_FOLDER_ID, raising=False)
    assert DriveMediaFetcher.from_env() is None

    monkeypatch.setenv(ENV_GDRIVE_FOLDER_ID, "https://drive.google.com/drive/folders/folder_xyz")
    fetcher = DriveMediaFetcher.from_env()
    assert fetcher is not None
    assert fetcher.folder_ids == ["folder_xyz"]

    override = DriveMediaFetcher.from_env(folder_override="override_id")
    assert override is not None
    assert override.folder_ids == ["override_id"]


def test_fetcher_indexes_and_downloads_once(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], capture_output: bool = True, text: bool = True, check: bool = False):
        calls.append(cmd)
        if cmd[:3] == ["gdrive", "readonly", "ls"]:
            payload = [{"id": "file_1", "name": "clip_a.insv", "size": "1048576"}]
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
        if cmd[:3] == ["gdrive", "readonly", "download"]:
            out_idx = cmd.index("--out") + 1
            Path(cmd[out_idx]).write_bytes(b"fake-video-bytes")
            return subprocess.CompletedProcess(cmd, 0, stdout="Downloaded", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    fetcher = DriveMediaFetcher(["folder_1"])
    with (
        patch("video_director.remote.shutil.which", return_value="/usr/local/bin/gdrive"),
        patch("video_director.remote.subprocess.run", side_effect=fake_run),
    ):
        assert fetcher.has_remote("clip_a.insv") is True
        assert fetcher.has_remote("missing.insv") is False
        assert fetcher.remote_size_bytes("clip_a.insv") == 1048576

        logs: list[str] = []
        p1 = fetcher.fetch_to("clip_a.insv", tmp_path, log_fn=logs.append)
        p2 = fetcher.fetch_to("clip_a.insv", tmp_path, log_fn=logs.append)

    assert p1 == tmp_path / "clip_a.insv"
    assert p2 == p1
    assert p1.read_bytes() == b"fake-video-bytes"
    # Indexed once and downloaded once (second fetch hits local cache)
    assert sum(1 for c in calls if c[:3] == ["gdrive", "readonly", "ls"]) == 1
    assert sum(1 for c in calls if c[:3] == ["gdrive", "readonly", "download"]) == 1
    assert len(logs) == 2


def test_exporter_auto_fetches_and_cleans_remote_cache(tmp_path: Path) -> None:
    src_dir = tmp_path / "media"
    src_dir.mkdir()
    out_dir = tmp_path / "exports"

    plan = EditPlan(
        project_name="remote_test",
        source_dir=str(src_dir),
        scenes=[
            PlannedScene(
                id="archived_clip",
                source_file="archived.mp4",
                media_type="video_flat",
                start=0.0,
                end=2.0,
                keyframes=[CameraKeyframe(t=0.0)],
            )
        ],
    )

    class FakeFetcher:
        def __init__(self) -> None:
            self.fetched: list[str] = []

        def has_remote(self, filename: str) -> bool:
            return filename == "archived.mp4"

        def fetch_to(self, filename: str, dest_dir: Path, log_fn=None) -> Path:
            self.fetched.append(filename)
            dest_dir.mkdir(parents=True, exist_ok=True)
            p = dest_dir / filename
            p.write_bytes(b"0" * 1024)
            return p

    fake_fetcher = FakeFetcher()

    def fake_ffmpeg(build_cmd, video_codec):
        cmd = build_cmd(video_codec)
        Path(cmd[-1]).write_bytes(b"mp4")
        return cmd

    with (
        patch("video_director.exporter.resolve_binary", return_value="/usr/bin/ffmpeg"),
        patch("video_director.exporter._run_ffmpeg_with_fallback", side_effect=fake_ffmpeg),
    ):
        result = export_editor_bundle(
            plan=plan,
            output_dir=out_dir,
            workers=1,
            remote_fetcher=fake_fetcher,  # type: ignore[arg-type]
            cleanup_remote=True,
        )

    assert fake_fetcher.fetched == ["archived.mp4"]
    assert len(result.clip_paths) == 1
    assert result.clip_paths[0].exists()
    # Temporary remote cache is automatically cleaned up after export
    assert not (out_dir / ".stitch_cache" / ".remote_cache").exists()


def test_gdrive_retry_on_rate_limit() -> None:
    import subprocess

    from video_director.remote import _run_gdrive_with_retry

    calls = 0

    def fake_run(cmd, capture_output=True, text=True, check=False):
        nonlocal calls
        calls += 1
        if calls < 3:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="googleapi: Error 403: rateLimitExceeded")
        return subprocess.CompletedProcess(cmd, 0, stdout='[{"id":"1","name":"a.insv"}]', stderr="")

    with (
        patch("video_director.remote.subprocess.run", side_effect=fake_run),
        patch("video_director.remote.time.sleep") as mock_sleep,
    ):
        proc = _run_gdrive_with_retry(["gdrive", "readonly", "ls", "abc"], max_retries=3, base_delay=0.1)

    assert proc.returncode == 0
    assert calls == 3
    assert mock_sleep.call_count == 2
