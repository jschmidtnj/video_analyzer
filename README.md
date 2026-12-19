# Video Analyzer (360° + Flat Video & Photo)

Hybrid objective media analyzer that outputs **one structured JSON file per
clip** for a downstream Director Agent.

- **360° Video** (`.lrv` / `.insv`): Auto-pairs `.lrv` proxies with `.insv`
  originals, dewarps dual-fisheye frames into 4 flat 100° views (`FRONT 0°`,
  `RIGHT +90°`, `BACK 180°`, `LEFT -90°`), runs local YOLO + `faster-whisper` +
  motion/sharpness, and describes each segment with **`gemini-4-hydrogen`**
  using spherical coordinates (`yaw_deg`, `pitch_deg`, `angular_width_deg`,
  `angular_height_deg`).
- **360° Photos** (`.insp`): Dewarps to 4 flat views and outputs spherical
  object coordinates + objective scene description.
- **Flat Video & Photos** (`.mp4`, `.mov`, `.jpg`, `.png`, `.heic`, etc.):
  Outputs normalized 2D bounding boxes (`x_min`, `y_min`, `x_max`, `y_max`) +
  objective scene descriptions.

## Setup

```bash
pyenv local 3.12.16
poetry install
```

Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY=your_key_here
```

## Usage

Analyze a single clip or an entire folder (writes `<filename>_analysis.json`
next to each input file by default, and skips already-analyzed files):

```bash
poetry run analyze-media <media_dir>
```

Useful flags:

- `--batch` — use the Gemini Batch API (**50% off** input & output tokens; saves
  a resumable checkpoint to `.batch_state/`)
- `--workers 3` — parallel worker threads for local prep in `--batch` mode
  (default: `3`)
- `--resume-batch .batch_state/<job>.json` — resume polling & writing outputs
  for an interrupted `--batch` job without re-submitting
- `--thinking-level LOW` — Gemini thinking level (`LOW` default for Hydrogen;
  `MINIMAL` supported on Flash models)
- `--media-resolution MEDIUM` — Gemini vision resolution (`LOW`, `MEDIUM`
  default, `HIGH`)
- `--output-dir output` — write JSON files to a separate directory instead of
  alongside input files
- `--skip 10 --limit 10` — run in smaller batches (skip first N items, process
  at most M)
- `--segment-sec 2.0` — base segment window in seconds (default: `2.0`)
- `--max-segment-sec 24.0` — max duration of a merged steady segment (default:
  `24.0`)
- `--merge-similarity 0.72` — visual similarity threshold `[0..1]` for merging
  adjacent segments (`1.0` disables merging)
- `--sample-fps 1.0` — frame sampling rate for YOLO & motion metrics
- `--save-debug-sheets debug_sheets` — save dewarped 2×2 contact sheets to
  verify projection
- `--skip-vlm` — run local YOLO + Whisper only (zero API cost)
- `--overwrite` — re-analyze files that already have an `_analysis.json`

## Output Format (Example)

360° videos use spherical coordinates (`yaw` in `[-180, 180]`, `pitch` in
`[-90, 90]`, angular `w`/`h` in degrees) grouped by time span under `positions`.
Flat videos use normalized 2D `bbox: [x_min, y_min, x_max, y_max]`. Still photos
omit `segments` and place coordinates directly on each object.

```json
{
  "file": "VID_20261204_211725_00_009.insv",
  "proxy_file": "LRV_20261204_211725_01_009.lrv",
  "type": "video_360",
  "resolution": [1664, 832],
  "duration": 40.91,
  "fps": 29.97,
  "summary": "Two passengers ride on a city bus passing palm trees and buildings.",
  "tags": ["bus", "passengers", "city"],
  "segments": [
    {
      "start": 0.0,
      "end": 12.0,
      "description": "A man and woman sit side by side inside the bus as it moves past trees.",
      "lighting": "daylight",
      "motion": 0.31,
      "sharpness": 0.62,
      "audio": { "energy": 0.54, "sounds": ["engine hum", "conversation"] },
      "objects": [
        {
          "label": "person",
          "description": "Young man in a white t-shirt seated in the foreground.",
          "positions": [
            { "start": 0.0, "end": 6.0, "yaw": 10.5, "pitch": -8.0, "w": 45.0, "h": 65.0 },
            { "start": 7.0, "end": 12.0, "yaw": 24.0, "pitch": -7.0, "w": 44.0, "h": 64.0 }
          ]
        }
      ]
    }
  ]
}
```

## Video Director & Editor Export (`video-director`)

Downstream of `analyze-media`, the `video_director` package plans cuts using
Antigravity (`agy` CLI or `google-antigravity` Python SDK), previews `.lrv`
proxy framing, and exports stabilized 16:9 / 9:16 / 1:1 `.mp4` clips + editor
export data (`manifest.json`, `storyboard.md`) + an optional FFmpeg-stitched
video.

### Export Prerequisites

Install `ffmpeg`, `cmake`, Rust, and `insta360-rs` with GPU acceleration and AI
stitching (using the `x4-air-stabilization` branch for Insta360 X4 Air FlowState
support until
[OpenSpeleo/insta360-rs#48](https://github.com/OpenSpeleo/insta360-rs/pull/48)
is merged):

```bash
brew install ffmpeg cmake rust
cargo install --git https://github.com/jschmidtnj/insta360-rs \
  --branch x4-air-stabilization --features cli,gpu,ai-stitching --force
```

### Workflow (Export Last)

Keep each project's artifacts under `runs/<project>/` (gitignored):

```bash
# 1. Compile all *_analysis.json files into a compact 2-tier catalog (catalog.json + catalog_index.json)
#    Automatically excludes any filenames/stems/globs listed in <media_dir>/denylist.txt (or --denylist <file>)
poetry run video-director build-catalog <media_dir> -o runs/<project>/catalog.json

# (Optional) Search or inspect shortlisted clips directly
poetry run video-director search-catalog runs/<project>/catalog.json --query "ocean" --min-sharpness 0.7
poetry run video-director inspect-clips runs/<project>/catalog.json VID_001.insv VID_002.insv

# 2. Plan the edit with the Antigravity Director Agent (defaults to `agy` CLI + Preview QA)
poetry run video-director plan-edit <media_dir> \
  --catalog runs/<project>/catalog.json \
  --prompt "Create a 5-minute chronological highlight reel" \
  --duration 300 --name <project> \
  -o runs/<project>/edit_plan.json

# 3. Validate, render contact sheets + fast 480p .lrv rough cut, and refine if needed
poetry run video-director validate-plan runs/<project>/edit_plan.json
poetry run video-director preview-edit runs/<project>/edit_plan.json -o runs/<project>/previews/ --video
poetry run video-director refine-edit runs/<project>/edit_plan.json \
  --catalog runs/<project>/catalog.json --feedback "Tighten pacing on chapter 2"

# 4. Final GPU-accelerated export (flow-state + ai seam + FFmpeg v360 + VideoToolbox)
# Defaults to 1080p flat highest quality; supports --resolution 720p|1080p|1440p|4k and --stitch
poetry run video-director export-clips runs/<project>/edit_plan.json -o runs/<project>/exports/ --stitch

# (Optional) Export as YouTube/VR-ready 360° equirectangular video (defaults to <plan_dir>/exports/360/,
# auto-skips flat scenes, shares exports/.stitch_cache with flat exports, and embeds Spatial Media V1 metadata)
poetry run video-director export-clips runs/<project>/edit_plan.json --projection 360 --resolution 5.7k --stitch

# Or plan directly for 360° output (sets projection="360", aspect_ratio="2:1")
poetry run video-director plan-edit <media_dir> --projection 360 --prompt "<brief>" --name <project> -o runs/<project>/edit_plan.json

# Or run the interactive human-in-the-loop terminal chat (plan/refine, /preview, /export fast|high [flat|360] [res])
poetry run video-director chat <media_dir> --name <project>
```

The export folder contains numbered `.mp4` clips, `manifest.json`,
`storyboard.md` (editor export data), and (with `--stitch`)
`<project>_stitched.mp4`.

## Development & CI

```bash
poetry run ruff check src tests
poetry run ruff format --check src tests
poetry run pytest -q
```
