# AGENTS.md

Guide for coding agents and contributors working in this repository.

## Overview

This repository has two cleanly separated Python packages managed with
**Poetry** (`python >=3.12,<3.14`):

- **`src/video_analyzer/`** (`analyze-media` CLI) — Objective media analyzer for
  360° (`.lrv`/`.insv`/`.insp`) and flat videos/photos. Combines local CV/audio
  signals (YOLO, Whisper, motion, sharpness, stability, brightness,
  `clean_range`) with Gemini VLM (interactive or `--batch` API) to write one
  `*_analysis.json` per clip.
- **`src/video_director/`** (`video-director` CLI) — Downstream AI Video
  Director & exporter. Builds a 2-tier catalog (`catalog.json` + compact
  `catalog_index.json`), plans/refines edits via Antigravity (`agy` CLI or
  `google-antigravity` SDK), renders fast `.lrv` contact sheets & 480p
  `rough_cut.mp4`, and exports stabilized flat (`16:9`/`9:16`/`1:1`) or 360°
  equirectangular (`2:1` with Spatial Media V1 metadata) clips + editor export
  data (`manifest.json`, `storyboard.md`) + stitched MP4 via `insta360-rs` +
  FFmpeg.
- **`.agents/skills/director/SKILL.md`** — Agent skill describing the end-to-end
  Director workflow.

## Key Conventions & Constraints

1. **Keep code dataset-agnostic:** Never hardcode specific dataset, trip, or
   location names in `src/`, `tests/`, `.agents/skills/`, or `README.md`.
   Runtime outputs belong under `runs/<project>/` (gitignored).
2. **Keep `video_analyzer` strictly objective:** Describe what is in each clip
   factually (including subject `prominence`:
   `primary | secondary | background`, `clean_range`, and technical
   `export_hints`). Never emit editorial recommendations or camera framing
   prescriptions from the analyzer.
3. **Preserve `export_hints`:** Re-analyzing with `--overwrite` must preserve
   any existing top-level `export_hints` in `*_analysis.json` (handled by
   `_write_analysis_preserving_hints()` in `src/video_analyzer/cli.py`).
4. **Editor-agnostic naming:** Refer to export artifacts (`manifest.json`,
   `storyboard.md`, numbered `.mp4` clips) as **editor export data**, not a
   specific third-party video editor.
5. **Dependency management:** Always use `poetry add <pkg>` (or
   `poetry add --group dev <pkg>`). Never run `pip install` directly.
6. **Python 3.12 style & lazy CLI imports:** Use PEP 604 unions (`X | None`) and
   `collections.abc`. Keep heavy imports (`av`, `cv2`, `ultralytics`) lazy
   inside CLI commands so `--help` stays fast.

## 360° & Export Technical Invariants

- **Stabilization (`flow-state`):** Default `insta360-rs` stabilization is
  `flow-state` (not `direction-lock`). `flow-state` levels the horizon and
  smooths vibration while keeping `yaw=0°` aligned 1:1 with `.lrv` previews and
  `*_analysis.json`. `direction-lock` locks compass heading to recording start
  and rotates planned yaw angles off-subject on turning clips.
- **FFmpeg `v360` aspect ratio:** `build_ffmpeg_v360_filter()` must always
  compute and pass `:v_fov` explicitly from `h_fov` and `(width, height)`.
  Omitting `v_fov` causes FFmpeg to default to `90°`, horizontally squishing
  16:9 video.
- **Stitch cache keys:** `Insta360RsStitcher.ensure_stitched()` includes
  stabilization mode, seam optimization mode, and width in `.stitch_cache`
  filenames so changing quality flags never reuses stale equirectangular files.
- **Unstabilized fallback:** When a clip uses `stabilization="off"` (via
  `export_hints` or gravity-init fallback), `exporter.py` automatically applies
  180° upright rotation when needed and FFmpeg `deshake`.
- **Quality vs. speed tiers:**
  - Rough cut preview:
    `video-director preview-edit <plan> -o runs/<project>/previews/ --video`
    (480p from `.lrv`, fast).
  - Fast high-quality export:
    `--stitch-width 5760 --stitching-optimization dynamic`.
  - Default highest-fidelity export: native full-res (`--stitch-width 0`),
    `--stitching-optimization ai`, `flow-state`, `1080p` (override with
    `--resolution 720p|1080p|1440p|4k`).
- **Director runner:** Defaults to `--runner cli` (`agy` CLI on user
  subscription) with `gemini-4-neon` and `medium` thinking effort.
  `--runner sdk` uses `google-antigravity` with `GEMINI_API_KEY`.

## Common Commands

```bash
# Analyze media (default: --runner cli via Antigravity subscription; add --batch for Gemini Batch API)
poetry run analyze-media <media_dir>

# Build 2-tier catalog
poetry run video-director build-catalog <media_dir> -o runs/<project>/catalog.json

# Interactive human-in-the-loop Director terminal chat
poetry run video-director chat <media_dir> --name <project>

# Non-interactive plan -> preview rough cut -> export & stitch
poetry run video-director plan-edit <media_dir> --catalog runs/<project>/catalog.json \
  --prompt "<brief>" --duration 300 --name <project> -o runs/<project>/edit_plan.json
poetry run video-director preview-edit runs/<project>/edit_plan.json -o runs/<project>/previews/ --video
poetry run video-director export-clips runs/<project>/edit_plan.json -o runs/<project>/exports/ --stitch
```

## Verification & CI

Before completing any code change, run the exact checks enforced by
`.github/workflows/ci.yml`:

```bash
poetry run ruff check src tests
poetry run ruff format --check src tests
poetry run mdformat --check README.md AGENTS.md .agents projects
poetry run pytest -q
```
