# Edit Plan Refinement Guide (`refine-edit`)

Concise guidelines for applying user feedback to an existing `edit_plan.json`.

- **Preserve what already works:** Leave untouched scenes byte-for-byte
  unchanged whenever possible so `export-clips --skip-existing` skips
  re-rendering them.
- **Inspect before swapping:** When replacing clips or adding scenes, read
  `catalog_index.json` and run `inspect-clips` on shortlisted candidates (plus
  `peek-clip` for 360° clips) rather than guessing timestamps or angles.
- **Keep framing & audio clean:** Follow [cinematography.md](cinematography.md)
  for framing, Start/End cleanliness, and inline `[start-end]` speech
  boundaries.
- **Verify changes:** Use `edit_file` for targeted scene updates, then run
  `validate-plan` and `preview-edit` to visually confirm every changed tile on
  `contact_sheet*.jpg`.
