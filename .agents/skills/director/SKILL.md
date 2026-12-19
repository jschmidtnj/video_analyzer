---
name: director
description: Video Director workflow for selecting clips from *_analysis.json files (flat or 360-degree video & photo), planning edits and optional 360-degree reframing into edit_plan.json, previewing frames, and generating editor export data + stitched videos via FFmpeg (and insta360-rs for 360 media).
---

# Video Director Skill

Plan, preview, refine, and export a video edit from analyzed media
(`*_analysis.json`).

> **Style & Framing Guide:** Read
> [references/cinematography.md](references/cinematography.md) before drafting
> or reviewing an edit plan.

## Quickstart

- **Interactive terminal loop** (plan/refine, `/preview`, `/export fast`,
  `/export high`):
  ```bash
  poetry run video-director chat <media_dir> --name <project>
  ```
- **Automated one-shot planning** (builds catalog, drafts plan, validates, runs
  visual QA):
  ```bash
  poetry run video-director plan-edit <media_dir> --prompt "<brief>" --duration 300 --name <project> -o runs/<project>/edit_plan.json
  ```

## Step-by-Step Pipeline (Fast Shortlisting, Heavy Export Last)

1. **Build the catalog** (`catalog.json` + compact `catalog_index.json`):
   ```bash
   poetry run video-director build-catalog <media_dir> -o runs/<project>/catalog.json
   ```
2. **Shortlist & inspect** (never read the full `catalog.json` end-to-end):
   - Read `runs/<project>/catalog_index.json` (1 line/clip) or filter with
     `video-director search-catalog <catalog> --query "..." --min-sharpness 0.7`.
   - For each major chapter or activity, shortlist and inspect 2-3 candidate
     clips in batches of 3-5 (`--max-segments 0` for all segments of a long
     clip) so you pick the strongest moment instead of settling for the first
     match:
     ```bash
     poetry run video-director inspect-clips runs/<project>/catalog.json <file1.insv> <file2.insv> ...
     ```
   - For 360° media, before drafting `edit_plan.json`, run fast batched
     `peek-clip` calls across 2-3 competing candidates for **every** major
     chapter/activity so you visually discover hidden gems and exact yaw angles
     up front instead of relying on text alone:
     ```bash
     poetry run video-director peek-clip -o runs/<project>/previews <media_dir>/<file1.insv>@<sec> <media_dir>/<file2.insv>@<sec> ...
     ```
3. **Draft `runs/<project>/edit_plan.json`**
   (`video_director.schemas.EditPlan`):
   - Apply [references/cinematography.md](references/cinematography.md) for arc,
     pacing, `clean_range` trims, and (for 360° media) camera craft.
   - Use `ken_burns` on flat photos, optional 2+ `keyframes` for smooth 360°
     pans/zooms (using `start_yaw`/`end_yaw` when subjects move) or
     `track_object: "person"` for automatic 3-fps local YOLO tracking, and
     optional `photos: [{source_file, media_type, yaw, pitch, fov, caption}]` on
     any scene to export companion still JPEGs for editor canvas layouts.
4. **Validate, preview & visually QA**:
   ```bash
   poetry run video-director validate-plan runs/<project>/edit_plan.json --catalog runs/<project>/catalog.json
   poetry run video-director preview-edit runs/<project>/edit_plan.json -o runs/<project>/previews/ --video
   ```
   `validate-plan` checks schema, source files, and **speech-boundary cuts**
   against inline `[start-end]` transcript timings. Review `contact_sheet*.jpg`
   (12 tiles/page; `[PAN]` shows Start → End) or `rough_cut.mp4`. For any
   off-subject 360° tile, render a labeled 4-view compass
   (`0° / +90° / 180° / -90°`) to read the exact yaw:
   ```bash
   poetry run video-director peek-clip <media_dir>/<file.insv> --t <sec> -o runs/<project>/previews/peek.jpg
   ```
   Apply changes with
   `video-director refine-edit <plan> --catalog <catalog> --feedback "<changes>"`.
5. **Final GPU-accelerated export** (only after previews look good):
   ```bash
   poetry run video-director export-clips runs/<project>/edit_plan.json -o runs/<project>/exports/ --stitch
   ```
   - Writes numbered `.mp4` clips, `manifest.json`, `storyboard.md`,
     `export_contact_sheet*.jpg` (for post-stabilization framing audit), and
     `<project>_stitched.mp4` (or `<project>_360_stitched.mp4` in 360° mode).
   - Defaults to highest quality (`flow-state`, `ai` seam optimization, native
     full-res, `1080p`; override with `--resolution 720p|1080p|1440p|4k`).
   - **360° equirectangular export (YouTube 360° / VR / 360° editors):** Plan
     with `--projection 360` or export any plan with `--projection 360` (and
     optional `--resolution 4k|5.7k|8k`, `--lock-scene-yaw`). Defaults output to
     `<plan_dir>/exports/360/` sharing `<plan_dir>/exports/.stitch_cache` with
     flat exports, auto-skips any flat scenes when overriding a mixed flat plan,
     recenters each scene onto its planned `yaw` angle(s) with a level horizon,
     auto-upgrades to HEVC (`hvc1`) above 4K width, and embeds Google Spatial
     Media V1 (`GSpherical`) MP4 metadata on every clip and the stitched video.
   - For faster exports, pass
     `--stitch-width 5760 --stitching-optimization dynamic`. Verify
     `<project>_stitched.mp4` with `ffprobe` and run post-export visual QA on
     `export_contact_sheet*.jpg` to catch any `flow-state` horizon-leveling
     pitch shifts (re-exports only flagged clips in ~1-2 minutes from
     `.stitch_cache`):
     ```bash
     poetry run video-director audit-export runs/<project>/edit_plan.json --exports-dir runs/<project>/exports/
     ```
