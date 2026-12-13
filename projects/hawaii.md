# Hawaii Honeymoon Video — End-to-End Runbook

Exact terminal commands for running the full pipeline on `data/hawaii_videos` (`/Users/joshua/Documents/hawaii/video`), from media analysis to final stitched video.

Set a project name once per run (change `hawaii_v3_5min` if starting a new cut):

```bash
export PROJECT=hawaii_v3_5min
```

---

## 1. Analyze Media (`analyze-media`)

Runs local CV/audio analysis + Gemini Batch API (50% cost discount, resumable via `.batch_state/`) and writes one `*_analysis.json` per clip. Skips already-analyzed clips by default:

```bash
poetry run analyze-media data/hawaii_videos --batch --workers 4
```

To force re-analysis of all clips (preserves any existing `export_hints`):

```bash
poetry run analyze-media data/hawaii_videos --batch --overwrite --workers 4
```

---

## 2. Build the 2-Tier Catalog (`build-catalog`)

Aggregates all `*_analysis.json` files into `catalog.json` + compact `catalog_index.json` (run this after adding, deleting, or re-analyzing clips):

```bash
poetry run video-director build-catalog data/hawaii_videos \
  -o runs/$PROJECT/catalog.json
```

---

## 3. Plan the Edit (`video-director`)

### Option A: Interactive Director Chat (human-in-the-loop)

Lets you plan, preview rough cuts (`/preview`), inspect scenes (`/scenes`), give natural-language feedback, and export (`/export fast` or `/export high`) from one terminal loop:

```bash
poetry run video-director chat data/hawaii_videos --name $PROJECT
```

### Option B: Non-Interactive Plan (`plan-edit`)

Generates `edit_plan.json` directly with automatic contact-sheet visual QA:

```bash
poetry run video-director plan-edit data/hawaii_videos \
  --catalog runs/$PROJECT/catalog.json \
  --duration 300 \
  --name $PROJECT \
  --prompt "Create a cohesive, cinematic ~5-minute (290-310s) chronological Hawaii honeymoon highlight movie spanning the full trip (arrival, Waikiki/beaches, Diamond Head hike, Kualoa Ranch/zipline, North Shore, snorkeling/catamaran, skydiving/Big Island/Mauna Kea, Kona reef, and Kilauea volcano finale). Feature both the guy and the girl equally across the movie (both together as a couple and individually). Follow cinematography.md closely: lead transit and establishing shots with surroundings/scenery, balance ~65% scenery/POV action with ~35% candid human moments, vary pacing (3.5-5s for transit/prep, 5.5-7.5s standard, 8-11s for hero vistas/finale), keep pans gentle (4-10 deg/s), stay clear of the ±90 deg seam band, keep FOV 84-102 deg, trim inside clean_range, and use crossfade transitions between chapters with crisp cuts within." \
  -o runs/$PROJECT/edit_plan.json
```

### Refine an Existing Plan (`refine-edit`)

Iterate on an existing `edit_plan.json` with natural-language feedback and automatic contact-sheet QA:

```bash
poetry run video-director refine-edit runs/$PROJECT/edit_plan.json \
  --catalog runs/$PROJECT/catalog.json \
  --previews-dir runs/$PROJECT/previews \
  --feedback "Your edit feedback here (e.g., swap a clip, adjust framing, rebalance scenes)"
```

Validate the plan at any time:

```bash
poetry run video-director validate-plan runs/$PROJECT/edit_plan.json
```

---

## 4. Render 480p Rough Cut & Contact Sheets (`preview-edit`)

Renders fast 480p `.lrv` proxy video + contact sheets (~2 minutes for 51 scenes):

```bash
poetry run video-director preview-edit runs/$PROJECT/edit_plan.json \
  -o runs/$PROJECT/previews/ \
  --video
```

Open the rough cut to review:

```bash
open runs/$PROJECT/previews/rough_cut.mp4
```

*(Note: raw `.lrv` previews do not have gyro horizon leveling; the final export automatically levels the horizon via `flow-state` stabilization.)*

---

## 5. Export Final Cut & Stitched Movie (`export-clips`)

Outputs numbered `.mp4` clips, editor export data (`manifest.json`, `storyboard.md`), and the stitched movie (`runs/$PROJECT/exports/${PROJECT}_stitched.mp4`).

### Fast High-Quality 1080p (~10–15 min)

Uses `5760` equirectangular stitch width + `dynamic` seam optimization + `flow-state` horizon stabilization:

```bash
poetry run video-director export-clips runs/$PROJECT/edit_plan.json \
  -o runs/$PROJECT/exports/ \
  --stitch-width 5760 \
  --stitching-optimization dynamic \
  --stitch
```

### Highest-Fidelity 1080p (default, native full-res + `optical-flow`)

```bash
poetry run video-director export-clips runs/$PROJECT/edit_plan.json \
  -o runs/$PROJECT/exports/ \
  --stitch
```

*(Optional: add `--resolution 1440p` or `--resolution 4k` for higher output resolution.)*

Watch the final stitched movie:

```bash
open runs/$PROJECT/exports/${PROJECT}_stitched.mp4
```

---

## 6. Reclaim Disk Space (Optional)

Once you're done with a run, you can remove the `.stitch_cache` (equirectangular intermediates) to free several GB while keeping the final stitched `.mp4`:

```bash
rm -rf runs/$PROJECT/exports/.stitch_cache
```
