# Hand Tracking

Real-time video effects controlled with your hands, using a webcam, **MediaPipe** and **OpenCV**.

Stretch a frame between your two hands and a filter appears inside it, draw in the air with your index finger, or leave light trails behind your fingertips. Everything is driven by hand gestures; no mouse needed.

## Features

- **5 modes**
  - **FRAME** (`CADRE` on screen): a frame stretched between the thumbs and index fingers of both hands, with a filter inside
  - **SCREEN** (`ECRAN`): same, but the whole picture is warped into the frame (perspective transform)
  - **STRIPS** (`TOILES`): 2 to 6 bands between the hands, each with a different filter
  - **DRAW** (`DESSIN`): draw in the air with your index finger, 5 brushes, colour palette and colour picker
  - **LIGHT** (`LUMIERE`): every fingertip leaves a fading light trail, with several colour themes
- **14 filters** over a passive grey background: ASCII, VHS, hologram, night vision, Matrix, sketch, pixels, glitch, CRT, invisibility…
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

- **Gestures from geometry, not from a trained model.** A finger is "up" when its tip is farther from the wrist than its middle joint, measured on MediaPipe's 3D points so it still works when the hand leans towards the camera. Every distance (pinch, touching index fingers) is divided by the size of the palm, so the gestures work whether the hand is close to the camera or far from it.
- **No accidental triggers.** Each gesture has two thresholds (one to start, one to stop), so it does not flicker at the limit. The `Hold` class then fires only once, after the gesture has been held: 0.1 s for a pinch, 0.3 s for two fists, 0.7 s for recording or clearing.
- **Stable tracking.** `HandTracker` follows each hand from one frame to the next, ignores tiny or duplicate detections, and keeps a hand for 0.2 s when MediaPipe loses it. Points are smoothed with a [One Euro filter](https://gery.casiez.net/1euro/): strong when the hand is still, light when it moves fast.
- **Low light.** When no hand is found in a dark image, the detector is given a brightened copy (the displayed video does not change).
- **Filters inside any quadrilateral.** The frame between the hands is drawn as a polygon mask; in SCREEN mode the whole image is warped into it with `cv2.getPerspectiveTransform` and `cv2.warpPerspective`.
- **Staying real-time.** Filters are vectorised with NumPy and OpenCV, and anything that only depends on the image size (vignette, ASCII glyph atlas, halftone pattern, Matrix columns, text masks) is computed once and cached with `functools.lru_cache`. The camera is read in MJPG to get a smooth 720p stream.
- **Invisibility filter.** The app captures the empty background after a 3-second countdown, then shows that background instead of the person, keeping only their outline (Canny edge detection).

## Tech stack

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/)
- MediaPipe Hand Landmarker (video mode, two hands)
- OpenCV and NumPy for video and image processing
- Pillow for the interface text (Oxanium font, OFL licence)

## Getting started

You need a **webcam** and a computer running **Linux, macOS or Windows**. No Python knowledge required.

### 1. Download the project

**Without git:** at the top of this page, click the green **Code** button, then **Download ZIP**
([direct link](https://github.com/BenjaminCvle/hand-tracking/archive/refs/heads/master.zip)), and unzip the file.

**With git:**

```bash
git clone https://github.com/BenjaminCvle/hand-tracking.git
```

### 2. Install uv

[uv](https://docs.astral.sh/uv/) installs Python 3.12 and the dependencies for you. Skip this step if you already have it.

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then close the terminal and open a new one, so that the `uv` command is found.

### 3. Run it

Open a terminal in the project folder (the one that contains `main.py`), then:

```bash
uv run main.py
```

The first run takes a minute: uv downloads Python 3.12 if needed, creates a `.venv` folder and installs the exact
versions from `uv.lock`. The next runs start straight away. The hand detection model is already in `models/`, so
nothing else is downloaded.

### 4. Try your first gestures

1. Show both hands to the camera, thumbs and index fingers apart: a frame appears between them.
2. Touch your thumb with your little finger to change the filter.
3. Close both fists to go to the next mode.
4. Press `Q` to quit.

All the gestures and keys are listed in [Controls](#controls).

<details>
<summary>Without uv (pip)</summary>

With Python 3.12 or newer already installed:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install mediapipe numpy opencv-python pillow
python main.py
```

On Debian / Ubuntu, `python3 -m venv` needs the `python3-venv` package (`sudo apt install python3-venv`).
</details>

### Troubleshooting

- **"Impossible d'ouvrir la webcam"**: another app is using the camera, or the webcam is not camera `0`. Close the
  other app, or change `cv2.VideoCapture(0)` to `1` in `main()` at the bottom of `main.py`.
- **macOS**: allow your terminal to use the camera (System Settings › Privacy & Security › Camera), then run it again.
- **Window too big or too small**: change `WINDOW_SCREEN_RATIO` at the top of `main.py` (the screen width is read with
  `xrandr` on Linux; elsewhere 1920 px is assumed).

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

## Customising

- Add a filter: write a function `f_xxx(img)` in `main.py` and add it to the `FILTERS` list.
- Add a light theme: one line in `TRAIL_THEMES`.
- Window size: `WINDOW_SCREEN_RATIO`; hold delay for gestures: `POSE_HOLD`.

## Licence

Code under the [MIT licence](LICENSE). The Oxanium font is under the SIL Open Font License (`fonts/Oxanium-OFL.txt`);
the MediaPipe hand landmarker model is distributed by Google under the Apache 2.0 licence.

## More projects

Other projects are on my GitHub profile: [github.com/BenjaminCvle](https://github.com/BenjaminCvle).
<!-- A publier avec hand-3d : [Hand 3D](https://github.com/BenjaminCvle/hand-3d) reuses the same hand detection to navigate a 3D graph of notes in the browser. -->

> Code comments and on-screen labels are in French.
