# 360° Cinematography & Editorial Style Guide

Framing, pacing, storytelling, and visual QA guidelines for the Video Director Agent.

## 1. Story Arc & Visual Balance
- **Match the brief's arc:** Open with a clear establishing beat, alternate focal or high-energy moments with breathing room, and close on a memorable final shot.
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
- **Respect speech boundaries:** When `has_speech` / `transcript` is present, avoid cutting mid-sentence if a natural pause or non-speech segment is nearby.
- **Transitions:** Use `cut` within the same sequence and `crossfade` (or `fade_black` for major section/time shifts) between distinct sections.

## 4. 360° Camera Craft & Seam Hygiene
- **Keep pans gentle (`4–10°/s`):** Prefer slow, deliberate 2-keyframe pans; avoid jarring whip-pans (`>12°/s`).
- **Stay clear of the dual-lens seam (`yaw = ±90°`, `75°–105°`):** Avoid parking close objects, faces, or uniform backgrounds in `75°–105°` where dual lenses meet; prefer angles near `0°` or `±180°`.
- **Keep FOV natural (`84°–102°`):** Avoid `fov > 104°`, which stretches faces and vertical lines near the frame edges.
- **Protect headroom:** For close-up people (`h >= 45°`), lift `pitch` by `+4°` to `+10°` so heads are never clipped.
- **Center the intended subject & clear occlusions:** Aim `yaw`/`pitch` directly at the scene's focal subject and keep hands, mounts, straps, shoulders, walls, and unintended bystanders out of frame.
- **Keep still photos moving:** Give `photo_360` a gentle 2-keyframe pan/zoom and `photo_flat` a `ken_burns` preset so stills blend naturally with video.

## 5. Preview QA Checklist
- Raw `.lrv` contact sheets and 480p `rough_cut.mp4` previews do **not** have gyro horizon leveling, so handheld tilt looks slanted in previews. Final `flow-state` export levels the horizon automatically.
- Audit every contact-sheet tile for:
  1. **Subject alignment & headroom** (not cropped; not aimed at empty sky, ceiling, floor, or walls).
  2. **Foreground occlusions** (hands, mounts, straps, walls, unintended bystanders).
  3. **Seam artifacts** (visible vertical line near `±90°`) and **visual variety** (no consecutive duplicate angles or monotonous stretches).
- Whenever a 360° tile points off-subject or hits an obstruction, run `video-director peek-clip` to read the exact yaw from the labeled 4-view compass (`0° / +90° / 180° / -90°`) instead of guessing.
