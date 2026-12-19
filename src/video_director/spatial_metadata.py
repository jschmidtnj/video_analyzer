"""Pure-Python Google Spatial Media V1 (GSpherical) MP4 metadata injection for 360° video."""

from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

# Google Spatial Media V1 (RFC 1) UUID: ffcc8263-f855-4a93-8814-587a02521fdd
SPHERICAL_V1_UUID = bytes.fromhex("ffcc8263f8554a938814587a02521fdd")

_CONTAINER_BOXES = frozenset({b"moov", b"trak", b"mdia", b"minf", b"stbl"})
_COPY_CHUNK_BYTES = 4 * 1024 * 1024


def build_spherical_uuid_box(
    software: str = "video-director",
    projection: str = "equirectangular",
    initial_heading_deg: float | None = None,
    initial_pitch_deg: float | None = None,
    initial_roll_deg: float | None = None,
) -> bytes:
    """Build an ISO BMFF `uuid` box carrying Google Spatial Media V1 GSpherical RDF/XML."""
    pose_tags = ""
    if initial_heading_deg is not None:
        pose_tags += (
            f"<GSpherical:InitialViewHeadingDegrees>{round(initial_heading_deg)}</GSpherical:InitialViewHeadingDegrees>"
        )
    if initial_pitch_deg is not None:
        pose_tags += (
            f"<GSpherical:InitialViewPitchDegrees>{round(initial_pitch_deg)}</GSpherical:InitialViewPitchDegrees>"
        )
    if initial_roll_deg is not None:
        pose_tags += f"<GSpherical:InitialViewRollDegrees>{round(initial_roll_deg)}</GSpherical:InitialViewRollDegrees>"

    xml = (
        '<?xml version="1.0"?>'
        '<rdf:SphericalVideo xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:GSpherical="http://ns.google.com/videos/1.0/spherical/">'
        "<GSpherical:Spherical>true</GSpherical:Spherical>"
        "<GSpherical:Stitched>true</GSpherical:Stitched>"
        f"<GSpherical:StitchingSoftware>{escape(software)}</GSpherical:StitchingSoftware>"
        f"<GSpherical:ProjectionType>{escape(projection)}</GSpherical:ProjectionType>"
        f"{pose_tags}"
        "</rdf:SphericalVideo>"
    ).encode()
    payload = SPHERICAL_V1_UUID + xml
    return _make_box(b"uuid", payload)


def _make_box(box_type: bytes, payload: bytes) -> bytes:
    total = 8 + len(payload)
    if total <= 0xFFFFFFFF:
        return struct.pack(">I4s", total, box_type) + payload
    return struct.pack(">I4sQ", 1, box_type, 16 + len(payload)) + payload


def _iter_boxes(buf: bytes, start: int = 0, end: int | None = None):
    """Yield `(offset, header_size, box_size, box_type)` for child ISO BMFF boxes in *buf*."""
    limit = len(buf) if end is None else end
    pos = start
    while pos + 8 <= limit:
        size, box_type = struct.unpack(">I4s", buf[pos : pos + 8])
        header = 8
        if size == 1:
            if pos + 16 > limit:
                break
            size = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
            header = 16
        elif size == 0:
            size = limit - pos
        if size < header or pos + size > limit:
            break
        yield pos, header, size, box_type
        pos += size


def _iter_file_top_boxes(f, file_size: int):
    """Yield `(offset, header_size, box_size, box_type)` for top-level boxes without loading `mdat`."""
    pos = 0
    while pos + 8 <= file_size:
        f.seek(pos)
        head = f.read(16)
        if len(head) < 8:
            break
        size, box_type = struct.unpack(">I4s", head[:8])
        header = 8
        if size == 1:
            if len(head) < 16:
                break
            size = struct.unpack(">Q", head[8:16])[0]
            header = 16
        elif size == 0:
            size = file_size - pos
        if size < header or pos + size > file_size:
            break
        yield pos, header, size, box_type
        pos += size


def _is_video_trak(trak_payload: bytes) -> bool:
    for pos, hdr, size, box_type in _iter_boxes(trak_payload):
        if box_type != b"mdia":
            continue
        mdia_payload = trak_payload[pos + hdr : pos + size]
        for mpos, mhdr, _msize, mtype in _iter_boxes(mdia_payload):
            if mtype == b"hdlr":
                # FullBox: 4 bytes version/flags + 4 bytes pre_defined + 4 bytes handler_type
                handler = mdia_payload[mpos + mhdr + 8 : mpos + mhdr + 12]
                return handler == b"vide"
    return False


def _patch_chunk_offsets(box_bytes: bytes, min_offset: int, delta: int) -> bytes:
    """Recursively shift `stco`/`co64` chunk offsets >= *min_offset* by *delta*."""
    if delta == 0 or len(box_bytes) < 8:
        return box_bytes
    size, box_type = struct.unpack(">I4s", box_bytes[:8])
    hdr = 16 if size == 1 else 8

    if box_type in _CONTAINER_BOXES:
        out = bytearray(box_bytes[:hdr])
        for pos, _chdr, csize, _ctype in _iter_boxes(box_bytes, hdr, len(box_bytes)):
            out.extend(_patch_chunk_offsets(box_bytes[pos : pos + csize], min_offset, delta))
        return bytes(out)

    if box_type == b"stco":
        out = bytearray(box_bytes)
        count = struct.unpack(">I", out[hdr + 4 : hdr + 8])[0]
        for i in range(count):
            off_pos = hdr + 8 + i * 4
            val = struct.unpack(">I", out[off_pos : off_pos + 4])[0]
            if val >= min_offset:
                new_val = val + delta
                if new_val < 0 or new_val > 0xFFFFFFFF:
                    raise OverflowError(f"MP4 stco chunk offset overflow ({new_val}); file exceeds 4 GiB stco limit.")
                struct.pack_into(">I", out, off_pos, new_val)
        return bytes(out)

    if box_type == b"co64":
        out = bytearray(box_bytes)
        count = struct.unpack(">I", out[hdr + 4 : hdr + 8])[0]
        for i in range(count):
            off_pos = hdr + 8 + i * 8
            val = struct.unpack(">Q", out[off_pos : off_pos + 8])[0]
            if val >= min_offset:
                struct.pack_into(">Q", out, off_pos, val + delta)
        return bytes(out)

    return box_bytes


def has_spherical_metadata(mp4_path: Path) -> bool:
    """Return True if *mp4_path* has a Google Spatial Media V1 `uuid` box in a video track."""
    file_size = mp4_path.stat().st_size
    with mp4_path.open("rb") as f:
        for pos, hdr, size, box_type in _iter_file_top_boxes(f, file_size):
            if box_type != b"moov":
                continue
            f.seek(pos + hdr)
            moov_payload = f.read(size - hdr)
            for cpos, chdr, csize, ctype in _iter_boxes(moov_payload):
                if ctype != b"trak":
                    continue
                tp = moov_payload[cpos + chdr : cpos + csize]
                if not _is_video_trak(tp):
                    continue
                for tpos, thdr, _tsize, ttype in _iter_boxes(tp):
                    if ttype == b"uuid" and tp[tpos + thdr : tpos + thdr + 16] == SPHERICAL_V1_UUID:
                        return True
    return False


def inject_spherical_metadata(
    mp4_path: Path,
    software: str = "video-director",
    projection: str = "equirectangular",
    initial_heading_deg: float | None = None,
    initial_pitch_deg: float | None = None,
    initial_roll_deg: float | None = None,
) -> Path:
    """Inject (or update) Google Spatial Media V1 equirectangular 360° metadata in *mp4_path*.

    Streams non-`moov` boxes (including large multi-GB `mdat` payloads) directly on disk,
    updates `stco`/`co64` chunk offsets whenever `moov` precedes `mdat` (e.g. `+faststart`),
    and replaces *mp4_path* atomically.
    """
    file_size = mp4_path.stat().st_size
    uuid_box = build_spherical_uuid_box(
        software=software,
        projection=projection,
        initial_heading_deg=initial_heading_deg,
        initial_pitch_deg=initial_pitch_deg,
        initial_roll_deg=initial_roll_deg,
    )

    with mp4_path.open("rb") as src:
        top_boxes = list(_iter_file_top_boxes(src, file_size))
        moov_entry = next((b for b in top_boxes if b[3] == b"moov"), None)
        if moov_entry is None:
            raise ValueError(f"MP4 file has no `moov` box: {mp4_path}")

        moov_pos, moov_hdr, moov_size, _ = moov_entry
        src.seek(moov_pos + moov_hdr)
        moov_payload = src.read(moov_size - moov_hdr)

        found_video_trak = False
        new_moov_children: list[bytes] = []
        for cpos, chdr, csize, ctype in _iter_boxes(moov_payload):
            if ctype == b"trak":
                trak_payload = moov_payload[cpos + chdr : cpos + csize]
                if _is_video_trak(trak_payload):
                    found_video_trak = True
                    kept_children: list[bytes] = []
                    for tpos, thdr, tsize, ttype in _iter_boxes(trak_payload):
                        if ttype == b"uuid" and trak_payload[tpos + thdr : tpos + thdr + 16] == SPHERICAL_V1_UUID:
                            continue
                        kept_children.append(trak_payload[tpos : tpos + tsize])
                    kept_children.append(uuid_box)
                    new_moov_children.append(_make_box(b"trak", b"".join(kept_children)))
                    continue
            new_moov_children.append(moov_payload[cpos : cpos + csize])

        if not found_video_trak:
            raise ValueError(f"MP4 file has no video track (`vide`): {mp4_path}")

        new_moov = _make_box(b"moov", b"".join(new_moov_children))
        delta = len(new_moov) - moov_size
        if delta != 0:
            new_moov = _patch_chunk_offsets(new_moov, min_offset=moov_pos + moov_size, delta=delta)

        fd, tmp_name = tempfile.mkstemp(prefix=f".{mp4_path.stem}_360_", suffix=".mp4", dir=str(mp4_path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as dst:
                for pos, _hdr, size, box_type in top_boxes:
                    if box_type == b"moov":
                        dst.write(new_moov)
                        continue
                    src.seek(pos)
                    remaining = size
                    while remaining > 0:
                        chunk = src.read(min(_COPY_CHUNK_BYTES, remaining))
                        if not chunk:
                            break
                        dst.write(chunk)
                        remaining -= len(chunk)
            tmp_path.replace(mp4_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    return mp4_path
