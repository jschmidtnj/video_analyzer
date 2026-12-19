# Cinematography & Editorial Guide

## 1. Editorial & Visual Standards (All Media)

- **Favor fewer, stronger scenes:** Cut mundane filler (plain walls, pavement,
  parked vehicles, awkward walking transitions, or anyone's back/backpack
  filling the frame) and keep enclosed vehicle interiors rare.
- **Preserve unique highlights in tough lighting:** Never drop a rare or
  memorable chapter/activity just because it is misty, moody, or low-light—find
  the clearest timestamp (and angle for 360°) where the subject is visible, and
  trim tightly around it.
- **Alternate perspective:** Don't stack more than two close/selfie human shots
  back-to-back; interleave wide vistas, environmental context, and POV/action,
  and feature all main subjects evenly.
- **Keep frames clean and on-subject from first frame to last:** Every tile must
  visibly show what the scene is about—if a frame is dark, empty, cluttered
  (pillars, mirrors, motors, poles, canopies, phones, straps, bags), clips a
  face at an edge, or misses the subject, fix the timestamp/angle or
  drop/replace the clip. Trim past dead/dark lead-ins and cut before the subject
  exits or the camera turns away.
- **Inline speech timings:** `transcript` includes `[start-end]` utterance
  spans—trim at natural pauses outside active phrases rather than cutting
  mid-sentence. If avoiding a speech cut or bad edge would shrink a scene into a
  jarring ~2s stub, shift to a cleaner window or drop the scene instead.
- **Vary rhythm & motion:** Open and close on open, visually memorable shots.
  Let hero moments breathe and keep connecting beats brisk. Use locked frames or
  gentle push-ins for close-up dialogue, smooth pans for vistas/action, wider
  framing on handheld or multi-person shots so faces stay comfortably inside the
  frame with generous headroom (reserving tighter framing for distant scenery,
  while avoiding extreme wide-angle distortion), and `ken_burns` / gentle motion
  on stills.
- **Color grading:** Set `"color_grade"` only when needed—`"underwater"` for
  blue/cyan underwater footage, `"bright_outdoor"` for washed-out sunny skies,
  or `"backlit"` for extreme backlit / direct-sun high-contrast scenes.

## 2. When Working with 360° Media (`video_360` / `photo_360`)

- **Dual-lens seam (`yaw = ±90°`):** Prefer framing close subjects and crisp
  horizontal lines (horizons, skylines, architectural edges) near `0°` or
  `±180°` rather than parking or holding a shot directly across `±90°`. If a
  subject sits on `±90°`, pan briskly past it or pick another angle/clip.
- **`.lrv` previews vs. `flow-state` export:** Raw `.lrv` previews are not
  gyro-leveled, whereas final export levels `pitch=0°` to true gravity. For
  handheld human shots, use neutral-to-positive pitch so heads aren't cropped
  after leveling; for underwater or elevated overlook shots where the subject is
  below the camera, use negative pitch.
- **`key_objects` anchor people, not opposite-hemisphere scenery:** Coordinates
  in `*_analysis.json` usually track people near the camera rather than what
  they are looking at, and a 360° shooter sometimes, but not always, aims the
  physical lens at what they're describing. When people react to, film, or
  narrate something in `transcript`, use `video-director peek-clip` (at Start
  and End if the camera rotates) to match what's on screen to what they're
  seeing or saying in order—via a reveal pan, wider framing, or a paired
  shot—instead of guessing or assuming the physical lens points there.
- **When targeting 360° equirectangular output (`"projection": "360"`):**
  - Only select `video_360` and `photo_360` clips (`video_flat` and `photo_flat`
    are not supported in 360° plans).
  - Set `yaw` keyframe(s) (or `track_object`) to put the primary subject at
    forward center (`yaw=0°` after export), and keep `pitch: 0.0` so FlowState's
    gravity-leveled horizon stays level in YouTube 360° and VR headsets.
  - Favor gentle yaw guidance or steady per-scene yaw over fast sweeping pans so
    viewers can look around comfortably.
