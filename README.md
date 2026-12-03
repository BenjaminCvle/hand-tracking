# Hand Tracking

Real-time video effects controlled with your hands, using a webcam, **MediaPipe** and **OpenCV**.

Stretch a frame between your two hands and a filter appears inside it, draw in the air with your index finger, or leave light trails behind your fingertips. Everything is driven by hand gestures (the keyboard works too).

## Features

- **5 modes**
  - **FRAME** (`CADRE`): a frame stretched between the thumbs and index fingers of both hands, with a filter inside
  - **SCREEN** (`ECRAN`): same, but the whole picture is shrunk into the frame
  - **STRIPS** (`TOILES`): 2 to 6 bands between the hands, each with a different filter
  - **DRAW** (`DESSIN`): draw in the air with your index finger, 5 brushes, colour palette and colour picker
  - **LIGHT** (`LUMIERE`): every fingertip leaves a fading light trail, with several colour themes
- **19 filters**: ASCII, neon, VHS, hologram, night vision, kaleidoscope, Matrix, sketch, pixels, glitch, CRT, invisibility…
- **Gesture recognition**: fists, pinches, raised fingers, "horns"; gestures that must be held are confirmed after 0.7 s to avoid accidental triggers
- **Photo and video capture** with the effects but without the interface
- Minimal black-and-white interface (one corner per piece of information)

## Tech stack

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/)
- MediaPipe Hand Landmarker (21 landmarks per hand)
- OpenCV for the video and the filters, NumPy for image processing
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

Photos and videos are saved in `captures/`.

## Project structure

| Path | Content |
|---|---|
| `main.py` | The whole app: camera loop, hand detection, gestures, modes, filters, interface |
| `models/hand_landmarker.task` | MediaPipe hand detection model |
| `fonts/` | Oxanium font (OFL licence) |

## Customising

- Add a filter: write a function `f_xxx(img)` in `main.py` and add it to the `FILTERS` list.
- Add a light theme: one line in `TRAIL_THEMES`.
- Window size: `WINDOW_SCREEN_RATIO`; hold delay for gestures: `POSE_HOLD`.

> Code comments and on-screen labels are in French.
