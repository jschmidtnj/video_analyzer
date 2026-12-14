"""On-demand Google Drive media fetcher for archived clips (via `gdrive` CLI)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from video_director.framing import format_duration

ENV_GDRIVE_FOLDER_ID = "GDRIVE_MEDIA_FOLDER_ID"
_FOLDER_URL_RE = re.compile(r"/folders/([a-zA-Z0-9_-]+)")


_TRANSIENT_DRIVE_MARKERS = (
    "ratelimitexceeded",
    "rate_limit_exceeded",
    "userratelimitexceeded",
    "quota exceeded",
    "error 429",
    "error 500",
    "error 502",
    "error 503",
    "error 504",
    "timed out",
    "connection reset",
)


def _is_transient_drive_error(err_text: str) -> bool:
    low = err_text.lower()
    return any(marker in low for marker in _TRANSIENT_DRIVE_MARKERS)


def _run_gdrive_with_retry(
    cmd: list[str],
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> subprocess.CompletedProcess[str]:
    """Run a `gdrive` subprocess with exponential backoff on transient rate-limit/5xx errors."""
    last_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(max_retries + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return proc
        last_proc = proc
        err = (proc.stderr or proc.stdout).strip()
        if attempt >= max_retries or not _is_transient_drive_error(err):
            return proc
        time.sleep(base_delay * (2**attempt))
    assert last_proc is not None
    return last_proc


def parse_drive_folder_ids(raw: str | None) -> list[str]:
    """Parse one or more comma-separated Google Drive folder IDs or folder URLs."""
    if not raw:
        return []
    ids: list[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        match = _FOLDER_URL_RE.search(token)
        folder_id = match.group(1) if match else token
        if folder_id and folder_id not in ids:
            ids.append(folder_id)
    return ids


class DriveMediaFetcher:
    """Lazily indexes Google Drive folder(s) and downloads archived source clips on demand."""

    def __init__(self, folder_ids: list[str], gdrive_bin: str = "gdrive") -> None:
        self.folder_ids = [fid.strip() for fid in folder_ids if fid.strip()]
        self.gdrive_bin = gdrive_bin
        self._index_lock = threading.Lock()
        self._index: dict[str, tuple[str, int]] | None = None
        self._file_locks_guard = threading.Lock()
        self._file_locks: dict[str, threading.Lock] = {}

    @classmethod
    def from_env(
        cls,
        folder_override: str | None = None,
        gdrive_bin: str = "gdrive",
    ) -> DriveMediaFetcher | None:
        """Create a fetcher from *folder_override* or `GDRIVE_MEDIA_FOLDER_ID`, or None if unset."""
        raw = folder_override if folder_override is not None else os.environ.get(ENV_GDRIVE_FOLDER_ID)
        folder_ids = parse_drive_folder_ids(raw)
        if not folder_ids:
            return None
        return cls(folder_ids=folder_ids, gdrive_bin=gdrive_bin)

    def _get_file_lock(self, filename: str) -> threading.Lock:
        with self._file_locks_guard:
            lock = self._file_locks.get(filename)
            if lock is None:
                lock = threading.Lock()
                self._file_locks[filename] = lock
            return lock

    def _ensure_index(self) -> dict[str, tuple[str, int]]:
        with self._index_lock:
            if self._index is not None:
                return self._index

            if shutil.which(self.gdrive_bin) is None:
                raise RuntimeError(
                    f"`{self.gdrive_bin}` CLI not found on PATH. Connect the Google Drive plugin or unset "
                    f"{ENV_GDRIVE_FOLDER_ID}."
                )

            index: dict[str, tuple[str, int]] = {}
            for fid in self.folder_ids:
                proc = _run_gdrive_with_retry(
                    [self.gdrive_bin, "readonly", "ls", fid, "--max", "0", "--json"],
                )
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout).strip()
                    raise RuntimeError(f"Failed to list Google Drive folder '{fid}': {err}")
                payload = json.loads(proc.stdout or "[]")
                items = payload if isinstance(payload, list) else payload.get("files", [])
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("name")
                    item_id = item.get("id")
                    if name and item_id and name not in index:
                        size = int(item.get("size") or 0)
                        index[name] = (str(item_id), size)

            self._index = index
            return index

    def has_remote(self, filename: str) -> bool:
        """Return True if *filename* is available in the configured Google Drive folder(s)."""
        return filename in self._ensure_index()

    def remote_size_bytes(self, filename: str) -> int:
        """Return size in bytes of *filename* on Drive, or 0 if unknown/absent."""
        entry = self._ensure_index().get(filename)
        return entry[1] if entry else 0

    def fetch_to(
        self,
        filename: str,
        dest_dir: Path,
        log_fn: Callable[[str], None] | None = None,
    ) -> Path:
        """Download *filename* into *dest_dir* (thread-safe, skips if already downloaded)."""
        index = self._ensure_index()
        entry = index.get(filename)
        if entry is None:
            raise FileNotFoundError(f"Archived file '{filename}' not found in Drive folder(s): {self.folder_ids}")

        file_id, size_bytes = entry
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / filename

        with self._get_file_lock(filename):
            if dest_path.exists() and dest_path.stat().st_size > 0:
                return dest_path

            size_mb = size_bytes / (1024**2) if size_bytes > 0 else 0.0
            size_hint = f" ({size_mb:.0f} MB)" if size_mb >= 1.0 else ""
            if log_fn:
                log_fn(f"[remote] Downloading {filename}{size_hint} from Google Drive...")

            tmp_path = dest_dir / f".{filename}.part"
            if tmp_path.exists():
                tmp_path.unlink()

            t0 = time.monotonic()
            proc = _run_gdrive_with_retry(
                [self.gdrive_bin, "readonly", "download", file_id, "--out", str(tmp_path)],
            )
            if proc.returncode != 0:
                if tmp_path.exists():
                    tmp_path.unlink()
                err = (proc.stderr or proc.stdout).strip()
                raise RuntimeError(f"Failed to download '{filename}' (ID {file_id}) from Google Drive: {err}")

            tmp_path.replace(dest_path)
            if log_fn:
                actual_mb = dest_path.stat().st_size / (1024**2)
                log_fn(
                    f"[remote] Downloaded {filename} ({actual_mb:.0f} MB in {format_duration(time.monotonic() - t0)})"
                )
            return dest_path
