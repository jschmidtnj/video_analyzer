# Hawaii Honeymoon Video — End-to-End Runbook

Exact terminal commands for running the full pipeline on `data/hawaii_videos`
(`/Users/joshua/Documents/hawaii/video`), from media analysis to final stitched
video.

Set a project name once per run (change `hawaii_v5_5min` if starting a new cut):

```bash
export PROJECT=hawaii_v5_5min
```

______________________________________________________________________

## 1. Analyze Media (`analyze-media`)

Runs local CV/audio analysis + Gemini Batch API (50% cost discount, resumable
via `.batch_state/`) and writes one `*_analysis.json` per clip. Skips
already-analyzed clips by default:

```bash
poetry run analyze-media data/hawaii_videos --batch --workers 4
```

To force re-analysis of all clips (preserves any existing `export_hints`):

```bash
poetry run analyze-media data/hawaii_videos --batch --overwrite --workers 4
```

______________________________________________________________________

## 2. Build the 2-Tier Catalog (`build-catalog`)

Aggregates all `*_analysis.json` files into `catalog.json` + compact
`catalog_index.json` (run this after adding, deleting, or re-analyzing clips):

```bash
poetry run video-director build-catalog data/hawaii_videos \
  -o runs/$PROJECT/catalog.json
```

______________________________________________________________________

## 3. Plan the Edit (`video-director`)

### Option A: Interactive Director Chat (human-in-the-loop)

Lets you plan, preview rough cuts (`/preview`), inspect scenes (`/scenes`), give
natural-language feedback, and export (`/export fast` or `/export high`) from
one terminal loop:

```bash
poetry run video-director chat data/hawaii_videos --name $PROJECT
```

### Option B: Non-Interactive Plan (`plan-edit`)

Generates `edit_plan.json` in a single autonomous Director session (the agent
runs `validate-plan` and `preview-edit` itself to QA framing and speech
boundaries; pass `--no-preview-qa` to skip):

```bash
poetry run video-director plan-edit data/hawaii_videos \
  --catalog runs/$PROJECT/catalog.json \
  --duration 300 \
  --name $PROJECT \
  --prompt "Create a cohesive, cinematic ~5-minute chronological Hawaii honeymoon highlight movie spanning every major day and chapter in the catalog from arrival through the end of the trip. Feature both of us equally across the movie (together as a couple and individually), balancing ~65% scenery/POV action with ~35% candid human moments." \
  -o runs/$PROJECT/edit_plan.json
```

### Refine an Existing Plan (`refine-edit`)

Iterate on an existing `edit_plan.json` with natural-language feedback and
automatic contact-sheet QA:

```bash
poetry run video-director refine-edit runs/$PROJECT/edit_plan.json \
  --catalog runs/$PROJECT/catalog.json \
  --previews-dir runs/$PROJECT/previews \
  --feedback "Your edit feedback here (e.g., swap a clip, adjust framing, rebalance scenes)"
```

Validate the plan (schema, files, and speech-boundary cuts) at any time:

```bash
poetry run video-director validate-plan runs/$PROJECT/edit_plan.json \
  --catalog runs/$PROJECT/catalog.json
```

______________________________________________________________________

## 4. Render 480p Rough Cut & Contact Sheets (`preview-edit`)

Renders fast 480p `.lrv` proxy video + contact sheets (~2 minutes for 51
scenes):

```bash
poetry run video-director preview-edit runs/$PROJECT/edit_plan.json \
  -o runs/$PROJECT/previews/ \
  --video
```

Open the rough cut to review:

```bash
open runs/$PROJECT/previews/rough_cut.mp4
```

*(Note: raw `.lrv` previews do not have gyro horizon leveling; the final export
automatically levels the horizon via `flow-state` stabilization.)*

______________________________________________________________________

## 5. Export Final Cut & Stitched Movie (`export-clips`)

Outputs numbered `.mp4` clips, editor export data (`manifest.json`,
`storyboard.md`), and the stitched movie
(`runs/$PROJECT/exports/${PROJECT}_stitched.mp4`).

### Fast High-Quality 1080p (~10-15 min)

Uses `5760` equirectangular stitch width + `dynamic` seam optimization +
`flow-state` horizon stabilization:

```bash
poetry run video-director export-clips runs/$PROJECT/edit_plan.json \
  -o runs/$PROJECT/exports/ \
  --stitch-width 5760 \
  --stitching-optimization dynamic \
  --stitch
```

### Highest-Fidelity 1080p (default, native full-res + `optical-flow`)

Automatically runs post-export visual QA on `export_contact_sheet*.jpg` by
default (fixes any `flow-state` horizon-leveling pitch shifts and fast
re-exports only flagged clips from `.stitch_cache`; pass `--no-audit` to skip):

```bash
poetry run video-director export-clips runs/$PROJECT/edit_plan.json \
  -o runs/$PROJECT/exports/ \
  --stitch
```

*(Optional: add `--resolution 1440p` or `--resolution 4k` for higher output
resolution, or run `poetry run video-director audit-export` standalone later to
re-run post-export QA.)*

Watch the final stitched movie:

```bash
open runs/$PROJECT/exports/${PROJECT}_stitched.mp4
```

______________________________________________________________________

## 6. Reclaim Disk Space (Optional)

Once you're done with a run, you can remove the `.stitch_cache` (equirectangular
intermediates) to free several GB while keeping the final stitched `.mp4`:

```bash
rm -rf runs/$PROJECT/exports/.stitch_cache
```
