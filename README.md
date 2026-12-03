# Hand Tracking

Real-time video effects controlled with your hands, using a webcam, **MediaPipe** and **OpenCV**.

Stretch a frame between your two hands and a filter appears inside it, draw in the air with your index finger, or leave light trails behind your fingertips. Everything is driven by hand gestures; no mouse needed.

<p align="center">
  <img src="docs/demo.gif" alt="A frame stretched between both hands, cycling through filters: Matrix, sketch, colour, edges, halftone" width="640">
</p>

<table align="center">
  <tr>
    <td align="center"><img src="docs/filters.gif" alt="Changing filters inside the frame" width="380"><br><sub>Switching filters with a thumb + little finger pinch</sub></td>
    <td align="center"><img src="docs/light-trails.gif" alt="Light trails following the fingertips" width="380"><br><sub>LIGHT mode: fading trails behind each fingertip</sub></td>
  </tr>
</table>

## Features

- **5 modes**
  - **FRAME**: a frame stretched between the thumbs and index fingers of both hands, with a filter inside
  - **SCREEN**: same, but the whole picture is warped into the frame (perspective transform)
  - **STRIPS**: 2 to 6 bands between the hands, each with a different filter
  - **DRAW**: draw in the air with your index finger, 5 brushes, colour palette and colour picker
  - **LIGHT**: every fingertip leaves a fading light trail, with several colour themes
- **19 filters**: ASCII, neon, VHS, hologram, night vision, kaleidoscope, Matrix, sketch, pixels, glitch, CRT, invisibility…
- **Gesture recognition**: fists, pinches, raised fingers, "horns", both index fingers touching
- **Photo and video capture**, saved with the effects but without the interface
- Minimal black-and-white interface, one corner per piece of information

## How it works

```mermaid
flowchart LR
    A[Webcam<br>720p] --> B[MediaPipe<br>Hand Landmarker]
    B -->|21 points per hand| C[Gesture recognition<br>finger states, distances]
    C --> D{Current mode}
    D --> E[Frame / Screen / Strips<br>polygon mask + filter]
    D --> F[Draw<br>canvas + brushes]
    D --> G[Light<br>decaying trails]
    E & F & G --> H[Interface overlay<br>Pillow text]
    H --> I[Window]
    E & F & G --> J[Photo / video<br>without interface]
```

## Technical highlights

- **Gestures from geometry, not from a trained model.** A finger is "up" when its tip is farther from the wrist than its middle joint. Every distance (pinch, touching index fingers) is divided by the size of the palm, so the gestures work whether the hand is close to the camera or far from it.
- **No accidental triggers.** Two small classes handle timing: `Trigger` fires once when a gesture starts, with a 0.6 s cooldown; `Hold` fires only after a sign has been held for 0.7 s (used for mode changes, recording, clearing).
- **Filters inside any quadrilateral.** The frame between the hands is drawn as a polygon mask; in SCREEN mode the whole image is warped into it with `cv2.getPerspectiveTransform` and `cv2.warpPerspective`.
- **Staying real-time.** Filters are vectorised with NumPy and OpenCV, and anything that only depends on the image size (vignette, ASCII glyph atlas, halftone pattern, Matrix columns, text masks) is computed once and cached with `functools.lru_cache`. The camera is read in MJPG to get a smooth 720p stream.
- **Invisibility filter.** The app captures the empty background after a 3-second countdown, then shows that background instead of the person, keeping only their outline (Canny edge detection).

## Tech stack

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/)
- MediaPipe Hand Landmarker (video mode, two hands)
- OpenCV and NumPy for video and image processing
- Pillow for the interface text (Oxanium font, OFL licence)

## Getting started

Requires a webcam.

```bash
uv run main.py
```

`uv` installs the dependencies listed in `pyproject.toml` on the first run.

## Controls

| Gesture | Key | Action |
|---|---|---|
| Both fists closed | `V` | Next mode |
| | `1`–`5` | Go to a mode |
| Thumb + little finger touching | `F` / `Shift+F` | Next / previous filter, brush or theme |
| | `T` / `Shift+T` | One more / one less strip (STRIPS) |
| Both index fingers touching | | Filter fills the whole image / back to the frame |
| Index finger raised | | Draw (DRAW) |
| Index + middle finger raised | | Move the cursor without drawing, pick a colour |
| Little finger raised, held | `X` | Clear the light trails (LIGHT) |
| Stay 1 s on CLEAR | `C` | Clear the drawing / trails |
| | `S` | Photo after 3 s |
| Horns (index + little finger), held | `R` | Start / stop video recording |
| | `H` | Hide / show the interface |
| | `B` | Capture the background (invisibility filter) |
| | `P` | Fullscreen |
| | `Q` / `Esc` | Quit |

Photos and videos are saved in `captures/` (not tracked by git).

## Project structure

| Path | Content |
|---|---|
| `main.py` | The whole app (~1,300 lines): camera loop, hand detection, gestures, modes, filters, interface |
| `models/hand_landmarker.task` | MediaPipe hand detection model |
| `fonts/` | Oxanium font (OFL licence) |
| `docs/` | GIFs used in this README |

## Customising

- Add a filter: write a function `f_xxx(img)` in `main.py` and add it to the `FILTERS` list.
- Add a light theme: one line in `TRAIL_THEMES`.
- Window size: `WINDOW_SCREEN_RATIO`; hold delay for gestures: `POSE_HOLD`.

## Related

[Hand 3D](https://github.com/BenjaminCvle/hand-3d) reuses the same hand detection to navigate a 3D graph of notes in the browser.

> Code comments and on-screen labels are in French.
