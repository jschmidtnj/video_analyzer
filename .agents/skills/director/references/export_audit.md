# Post-Export Horizon & Framing Audit Guide (`audit-export`)

Concise guidelines for auditing actual horizon-leveled (`flow-state`)
post-export contact sheets (`export_contact_sheet*.jpg`).

## Coordinate Convention

- Positive `pitch` tilts the camera **UP** (toward faces/sky); negative `pitch`
  tilts **DOWN** (toward reef/ground).
- Positive `yaw` pans **RIGHT**; negative `yaw` pans **LEFT**.

## Audit Checklist

Before editing `edit_plan.json`, explicitly list every defective tile (checking
both Start on the left and End on the right):

1. **Chest-level or cropped faces** on handheld/selfie-stick shots: lift `pitch`
   (often to `+12°`..`+24°`) and widen `fov` (`98°–102°`) so full faces and
   headroom stay comfortably in frame.
2. **Underwater / overlook pitch inversion** (aimed up at surface lights or sky
   instead of reef/fish/wildlife below): lower `pitch` (`-15°`..`-35°`) and set
   `"color_grade": "underwater"` on cyan/blue underwater shots.
3. **Bad Start/End frames, clutter, or off-subject drift** (camera turning onto
   a shirt, wall, lockers, or empty dark frame): adjust `yaw`/`pitch` keyframes
   (using `peek-clip` if yaw is way off) OR trim `start`/`end` tighter to cut
   off the bad edge (or drop the scene if unfixable).
4. **Overexposed / washed-out bright outdoor skies**: set
   `"color_grade": "bright_outdoor"` to gently roll off harsh highlights and
   restore contrast/saturation, or `"color_grade": "backlit"` for extreme
   backlit / direct-sun high-contrast scenes (stronger highlight recovery +
   shadow lift + vibrance).
5. **Visible dual-lens seam (`yaw = ±90°`)**: if a blurred band, smudge, or
   vertical step cuts across a face, subject, or crisp horizontal line (horizon,
   skyline, roof edge), shift `yaw` toward `0°` or `±180°` or tighten `fov` to
   move `±90°` off the frame edge—or shorten any hold on `±90°` so the camera
   pans briskly past it.

## Execution Rules

- Do **not** run arbitrary shell commands, shell variable assignments
  (`VAR=...`), `mkdir`, chained commands, or source-code searches—only read
  `export_contact_sheet*.jpg` and `edit_plan.json`, optionally run
  `poetry run video-director peek-clip <equirect_path>@<sec> ... -o <exports_dir>`
  directly on the **gravity-leveled equirectangular in
  `<exports_dir>/.stitch_cache/`** (never the raw `.insv`/`.lrv`, which is not
  `flow-state` leveled), and apply targeted fixes with `edit_file`.
- For straight-down subjects, `flow-state` gravity leveling can place the
  subject deep toward the nadir (`pitch` down to `-50°..-75°`).
- Keep `start` and `end` unchanged on scenes that only need a
  `yaw`/`pitch`/`fov` fix so `.stitch_cache` is reused (~5s/clip), but **do**
  trim `start`/`end` whenever a Start or End frame itself is bad.
- When auditing a **360° equirectangular export** (`"projection": "360"`), each
  tile shows the forward `yaw=0°` center view of the recentered 360° clip: fix
  off-subject views by adjusting `yaw` keyframes or `start`/`end` trims, and
  keep `pitch: 0.0` so the 360° horizon remains level.
- Leave well-framed scenes completely untouched.
