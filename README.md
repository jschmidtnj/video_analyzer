# Video Analyzer (360° + Flat Video & Photo)

Hybrid objective media analyzer that outputs **one structured JSON file per clip** for a downstream Director Agent.

- **360° Video** (`.lrv` / `.insv`): Auto-pairs `.lrv` proxies with `.insv` originals, dewarps dual-fisheye frames into 4 flat 100° views (`FRONT 0°`, `RIGHT +90°`, `BACK 180°`, `LEFT -90°`), runs local YOLO + `faster-whisper` + motion/sharpness, and describes each segment with **`gemini-4-hydrogen`** using spherical coordinates (`yaw_deg`, `pitch_deg`, `angular_width_deg`, `angular_height_deg`).
- **360° Photos** (`.insp`): Dewarps to 4 flat views and outputs spherical object coordinates + objective scene description.
- **Flat Video & Photos** (`.mp4`, `.mov`, `.jpg`, `.png`, `.heic`, etc.): Outputs normalized 2D bounding boxes (`x_min`, `y_min`, `x_max`, `y_max`) + objective scene descriptions.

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

Analyze a single clip or an entire folder (writes `<filename>_analysis.json` next to each input file by default, and skips already-analyzed files):

```bash
poetry run analyze-media data/hawaii_videos
```

Useful flags:
- `--output-dir output` — write JSON files to a separate directory instead of alongside input files
- `--skip 10 --limit 10` — run in smaller batches (skip first N items, process at most M)
- `--segment-sec 4.0` — segment window length in seconds
- `--sample-fps 1.0` — frame sampling rate for YOLO & motion metrics
- `--save-debug-sheets debug_sheets` — save dewarped 2×2 contact sheets to verify projection
- `--skip-vlm` — run local YOLO + Whisper only (zero API cost)
- `--overwrite` — re-analyze files that already have an `_analysis.json`
