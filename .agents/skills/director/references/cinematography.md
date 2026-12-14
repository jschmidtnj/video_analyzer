# 360° Cinematography & Editorial Style Guide

Framing, pacing, storytelling, and visual QA guidelines for the Video Director Agent.

## 1. Story Arc & Visual Balance
- **Match the brief's arc:** Open with a clear establishing beat, alternate focal or high-energy moments with breathing room, and close on a memorable final shot.
- **Weight moments by importance:** Spend more shots and screen time on standout highlights, and keep quieter or connecting moments brief so the story feels dynamic rather than evenly divided.
- **Balance subjects and context:** Unless the brief asks for a talking-head or selfie-focused cut, avoid long stretches of identical close-up camera-operator angles. Mix wide environmental context, action/POV angles, and medium/close human moments.
- **Balance featured people:** When multiple main subjects or companions appear across the footage, distribute human moments across them (together and individually) rather than favoring only the person holding the camera.
- **Avoid consecutive repetition:** Do not place back-to-back scenes with the same background, identical angle, or repetitive wall/crowd framing.

## 2. Establishing & Motion/Transit Shots
- **Lead with context and sense of place:** In establishing or moving shots (vehicles, venues, crowds, approaches), favor surroundings and outward views over tight interiors, pillars, dashboards, or only the person holding the camera.
- **Reveal smoothly:** If a shot opens on a person's reaction, pan outward to reveal the surroundings or frame wide enough to show both.

## 3. Pacing, Rhythm & Transitions
- **Vary clip duration by energy (avoid uniform 6–8s pacing):**
  - `3.0–5.0s`: quick establishing beats, prep/transition moments, fast action cutaways, rhythmic montages.
  - `5.5–7.5s`: standard narrative, activity, or dialogue scenes.
  - `8.0–11.0s`: hero moments, dramatic reveals, key dialogue, and closing shots that deserve time to breathe.
- **Trim inside `clean_range`:** Prefer trimming inside `clean_range` when available to skip blurry or shaky camera handoffs at clip edges.
- **Trim past dead lead-ins:** If the first 1–2s show obstructions, feet, floor, or an empty wall before the action starts, advance `start` past the lead-in.
- **Respect speech boundaries:** `transcript` embeds inline `[start-end]` utterance timings (e.g. `[11.2-14.6] All right, see you on the other side!`). Never place `start` or `end` inside an active `[start-end]` phrase — trim at natural pauses with ~0.15–0.25s of breathing room before the first word and after the last word, or pick a non-speech span if the scene is purely visual.
- **Give moments room to breathe:** Don't cut a shot short just to dodge a speech boundary or transition; if a trim leaves a scene feeling rushed before the viewer can take it in, pick a cleaner window with natural breathing room.
- **Transitions:** Use `cut` within the same sequence and `crossfade` (or `fade_black` for major section/time shifts) between distinct sections.

## 4. 360° Camera Craft & Seam Hygiene
- **Vary camera motion (don't pan every single shot):**
  - Use **locked-off frames or subtle slow push-ins** (`fov 96° → 92°` with fixed `yaw`/`pitch`) for intimate close-up dialogue, portraits, and couple reactions so both faces stay comfortably centered instead of drifting off-frame.
  - Reserve gentle 2-keyframe yaw pans (`4–10°/s`) for establishing vistas, moving action, and reveals; avoid jarring whip-pans (`>12°/s`).
- **Stay clear of the dual-lens seam (`yaw = ±90°`, `75°–105°`):** Avoid parking close objects, faces, or uniform backgrounds in `75°–105°` where dual lenses meet; prefer angles near `0°` or `±180°`.
- **Keep FOV natural (`84°–102°`):** Avoid `fov > 104°`, which stretches faces and vertical lines near the frame edges.
- **Avoid cramped extreme close-ups:** Give faces comfortable breathing room. When the camera is held very close (e.g. tight interiors or close handheld), frame wider rather than zooming in, pick a farther-back moment, or skip the shot.
- **Underwater color recovery:** Set `"color_grade": "underwater"` on cyan/blue underwater clips to gently restore warm reef tones and contrast during export.
- **Protect headroom & account for `flow-state` horizon leveling:**
  - Raw `.lrv` previews and `*_analysis.json` coordinates are **not** gyro-leveled, whereas final `flow-state` export levels `pitch=0°` to true gravity.
  - When a 360° camera is handheld or on a selfie stick at waist/chest height, `pitch=0°` in the leveled export points at chest level and negative pitch (`-8°` to `-14°`) crops off faces — even if the tilted `.lrv` preview showed faces! For handheld/walking shots of people, prefer neutral-to-upward pitch (`0°` to `+12°`, lifting by `+4°` to `+10°` for close-up people with `h >= 45°`) so faces and headroom survive horizon leveling.
  - Conversely, for underwater or elevated overlook shots where the focal subject (reef, marine life, canyon floor) lies **below** the camera, use negative pitch (`-15°` to `-35°`) rather than positive pitch (which aims up at the water surface or sky once leveled).
- **Center the intended subject & clear occlusions:** Aim `yaw`/`pitch` directly at the scene's focal subject and keep hands, mounts, straps, shoulders, walls, and unintended bystanders out of frame. Note that `key_objects` coordinates usually anchor people near the camera rather than the surroundings they are looking at — when framing scenery or what someone is reacting to, don't blindly copy a `person`'s yaw; check the opposite hemisphere with `peek-clip`.
- **Keep still photos moving:** Give `photo_360` a gentle 2-keyframe pan/zoom and `photo_flat` a `ken_burns` preset so stills blend naturally with video.

## 5. Preview & Post-Export QA Checklist
- Raw `.lrv` contact sheets and 480p `rough_cut.mp4` previews do **not** have gyro horizon leveling, so handheld tilt looks slanted in previews and vertical pitch can shift once `flow-state` levels the horizon to gravity during final export.
- Audit every contact-sheet tile for:
  1. **Match the image to the moment:** Compare each tile against what the scene is about (its `id`, `title`, `notes`, or spoken reaction). If people are looking at, reacting to, or filming something off-screen, the viewer should actually see it — reframe or reveal it from the 360° sphere, pair it with a shot that shows it, or drop the clip.
  2. **Subject alignment & headroom** (not cropped; not aimed at empty sky, ceiling, floor, chests, or walls).
  3. **Foreground occlusions** (hands, mounts, straps, walls, unintended bystanders).
  4. **Seam artifacts** (visible vertical line near `±90°`) and **visual variety** (no consecutive duplicate angles or monotonous stretches).
- Whenever a 360° tile points off-subject or hits an obstruction, run `video-director peek-clip` to read the exact yaw from the labeled 4-view compass (`0° / +90° / 180° / -90°`) instead of guessing.
- After `export-clips`, inspect the automatically generated `exports/export_contact_sheet*.jpg` (or run `poetry run video-director audit-export <plan> --exports-dir <exports_dir>`). If any scene's pitch shifted under `flow-state`, `audit-export` updates only the flagged scenes and re-exports/re-stitches them in ~1–2 minutes from `.stitch_cache`.
