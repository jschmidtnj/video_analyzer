---
name: director
description: Video Director workflow for selecting clips from *_analysis.json files, planning 360-degree yaw/pitch/fov reframing into edit_plan.json, previewing .lrv frames, and generating editor export data + stitched videos via insta360-rs + FFmpeg.
---

# Video Director Skill

Use this workflow when the user wants to plan, refine, preview, or export a video edit from analyzed media (`*_analysis.json`).

## Pipeline Stages (Fast Shortlisting, Heavy Export Last)

1. **Build the 2-tier catalog** (`catalog.json` + compact `catalog_index.json`):
   ```bash
   poetry run video-director build-catalog <media_dir> -o runs/<project>/catalog.json
   ```
   *(Or run the automated SDK planner with built-in schema validation + multimodal `contact_sheet.jpg` visual QA in one step:)*
   ```bash
   poetry run video-director plan-edit <media_dir> --catalog runs/<project>/catalog.json \
     --prompt "<creative brief>" --duration 300 --name <project> -o runs/<project>/edit_plan.json
   ```
2. **Or shortlist & draft manually from `catalog_index.json` first (do NOT read the full `catalog.json` end-to-end)**:
   - Read `runs/<project>/catalog_index.json` (1 compact line per clip — fits in a single read) or search with `poetry run video-director search-catalog runs/<project>/catalog.json --query "..." --min-sharpness 0.7` to pick diverse, high-sharpness, high-stability candidate clips.
   - Fetch compact segment timestamps, `clean_range` (if present, prefer trimming inside it to avoid blurry edges), and `prominence` (`primary` / `secondary`; background omitted by default) + spherical `yaw`/`pitch` coordinates ONLY for shortlisted clips (batch 6–10 clips per call to keep outputs concise):
     ```bash
     poetry run video-director inspect-clips runs/<project>/catalog.json <file1.insv> <file2.insv> ...
     ```
3. **Draft `runs/<project>/edit_plan.json`** matching `video_director.schemas.EditPlan`:
   - Pick crisp, stable segments with varied pacing and visual storytelling.
   - For `video_360` and `photo_360`, set `keyframes` from the subject's `yaw`/`pitch` coordinates (`fov`: `80–100°`; avoid `fov > 104°` to prevent edge stretching). Adding 2+ keyframes produces smooth cosine ease-in-out camera pans and zooms (`fov` changes) on both 360° videos and 360° photos. Avoid parking close subjects directly on the dual-lens stitch seam (`yaw = ±90°`) when a cleaner angle near `0°` or `±180°` works. For `photo_flat`, set `ken_burns` (`"zoom_in"`, `"zoom_out"`, `"pan_left"`, or `"pan_right"`). For close-up people (`h >= 45°`), lift `pitch` by `+6° to +10°` and widen `fov` to `98–104°` so heads aren't cropped — or set `track_object: "person"` to auto-generate smooth, headroom-biased tracking keyframes from `*_analysis.json`.
   - Set `transition` (`cut`, `crossfade`, or `fade_black`) plus `title`, `caption`, and `narration` for the editor export storyboard.
4. **Validate & visually QA via `.lrv` proxy contact sheets (and optional 480p rough-cut video)**:
   ```bash
   poetry run video-director validate-plan runs/<project>/edit_plan.json
   poetry run video-director preview-edit runs/<project>/edit_plan.json -o runs/<project>/previews/ --video
   ```
   Open the paginated contact sheets (`runs/<project>/previews/contact_sheet*.jpg`, 12 tiles per page; `[PAN]` tiles show Start → End) or watch `runs/<project>/previews/rough_cut.mp4`, checking for off-subject angles, cropped faces, awkward horizons, or repetitive shots. If any 360° tile looks off-subject, render a fast labeled 4-view compass (`0° / +90° / 180° / -90°`) at that timestamp to pick the exact yaw instead of guessing:
   ```bash
   poetry run video-director peek-clip <media_dir>/<file.insv> --t <sec> -o runs/<project>/previews/peek.jpg
   ```
   Refine if needed:
   ```bash
   poetry run video-director refine-edit runs/<project>/edit_plan.json \
     --catalog runs/<project>/catalog.json --feedback "<changes>"
   ```
5. **Final GPU-accelerated export (only after plan/previews look good)**:
   ```bash
   poetry run video-director export-clips runs/<project>/edit_plan.json -o runs/<project>/exports/ --stitch
   ```
   Produces numbered editor-ready `.mp4` clips, `manifest.json`, `storyboard.md` (editor export data), and a stitched `<project>_stitched.mp4` (with exact probed-duration `xfade`/`acrossfade` + loudness normalization). Defaults to highest quality (`flow-state` stabilization so yaw matches `.lrv` previews 1:1, `optical-flow` seam optimization, native full-resolution stitching, `1080p` output with optional `--resolution 720p|1080p|1440p|4k`, `--workers 3`, `--skip-existing` for resumable re-runs, and automatic `deshake` fallback if a clip cannot initialize gravity). For faster non-rough-cut exports, pass `--stitch-width 5760 --stitching-optimization dynamic`. Or use `poetry run video-director chat <media_dir> --name <project>` for an interactive human-in-the-loop terminal loop (`/preview`, `/export fast`, `/export high`). Verify the final stitched MP4 with `ffprobe` (duration + video stream `nb_frames`) when done.
