# 360° Cinematography & Editorial Guide

## 1. Non-Obvious 360° & Pipeline Invariants
- **Dual-lens seam (`yaw = ±90°`):** Prefer framing close subjects near `0°` or `±180°` rather than parking a face directly on `±90°`.
- **`.lrv` previews vs. `flow-state` export:** Raw `.lrv` previews are not gyro-leveled, whereas final export levels `pitch=0°` to true gravity. For handheld human shots, use neutral-to-positive pitch so heads aren't cropped after leveling; for underwater or elevated overlook shots where the subject is below the camera, use negative pitch (and set `"color_grade": "underwater"` on blue/cyan underwater clips).
- **`key_objects` anchor people, not opposite-hemisphere scenery:** Coordinates in `*_analysis.json` usually track people near the camera rather than what they are looking at. When framing scenery or fixing an off-subject/obstructed 360° angle, run `video-director peek-clip` and read the 4-view compass (`0° / +90° / 180° / -90°`) instead of guessing.
- **Inline speech timings:** `transcript` includes `[start-end]` utterance spans—trim at natural pauses outside active phrases rather than cutting mid-sentence.

## 2. Editorial & Visual Standards
- **Favor fewer, stronger scenes:** Cut mundane filler (plain walls, pavement, parked vehicles, awkward walking transitions, or anyone's back/backpack filling the frame) and keep enclosed vehicle interiors rare.
- **Preserve unique highlights in tough lighting:** Never drop a rare or memorable chapter/activity just because it is misty, moody, or low-light—find the clearest timestamp and 360° angle where the subject is visible, and trim tightly around it.
- **Alternate perspective:** Don't stack more than two close/selfie human shots back-to-back; interleave wide vistas, environmental context, and POV/action, and feature all main subjects evenly.
- **Keep frames clean and on-subject from first frame to last:** Every tile must visibly show what the scene is about—if a frame is dark, empty, cluttered (pillars, mirrors, motors, poles, canopies, phones, straps, bags), clips a face at an edge, or misses the subject, fix the timestamp/angle with `peek-clip` or drop/replace the clip. Trim past dead/dark lead-ins and cut before the subject exits or the camera turns away.
- **Vary rhythm & motion:** Open and close on open, visually memorable shots. Let hero moments breathe and keep connecting beats brisk. Use locked frames or gentle push-ins for close-up dialogue, smooth pans for vistas/action, natural FOV (avoiding wide-angle edge distortion), and `ken_burns` / gentle motion on stills.
