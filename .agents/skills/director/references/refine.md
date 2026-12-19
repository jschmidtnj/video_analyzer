# Edit Plan Refinement Guide (`refine-edit`)

Concise guidelines for applying user feedback to an existing `edit_plan.json`.

- **Preserve what already works:** Leave untouched scenes byte-for-byte
  unchanged whenever possible so `export-clips --skip-existing` skips
  re-rendering them.
- **Inspect before swapping:** When replacing clips or adding scenes, read
  `catalog_index.json` and run `poetry run video-director inspect-clips` (pass
  `--max-segments 0` on 1–3 clips for full segment timelines) and `peek-clip`
  for 360° clips rather than guessing timestamps or angles. Do **not** run
  `python3 -c` or arbitrary shell commands—only invoke
  `poetry run video-director ...` directly.
- **Keep framing & audio clean:** Follow [cinematography.md](cinematography.md)
  for framing, Start/End cleanliness, and inline `[start-end]` speech
  boundaries.
- **Verify changes:** Use `edit_file` for targeted scene updates, then run
  `validate-plan` and `preview-edit` to visually confirm every changed tile on
  `contact_sheet*.jpg`.
