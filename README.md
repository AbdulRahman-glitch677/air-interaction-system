# Air Gesture Control

A complete touchless hand-control system in Python. Uses **MediaPipe
Tasks (HandLandmarker)** to detect 21 hand landmarks, classifies
**six gestures** in real time, and maps them to OS mouse / keyboard
events via **pyautogui**.

```
+--------------------+        +---------------------+        +----------------+
|   Camera feed      |  -->   |  HandTracker        |  -->   | GestureDetector|
|  (OpenCV VideoCap) |        |  (MediaPipe Tasks)  |        |  + FSM         |
+--------------------+        +---------------------+        +-------+--------+
                                                                       |
                                                                       v
                                                              +----------------+
                                                              | MouseController|
                                                              |  (pyautogui)   |
                                                              +----------------+
```

## Features

* **Six gestures** with conflict-free arbitration:
  * **Index Finger Cursor** — only the index extended → moves the OS cursor
  * **Pinch Click** — thumb + index within 30 px → mouse click (200 ms debounce)
  * **Two-Finger Zoom** — index + middle distance delta → `Ctrl +` / `Ctrl -`
  * **Fist Drag** — all five fingers closed → drag-and-drop
  * **Palm Open Pause** — five fingers spread → `Space` (play/pause)
  * **Swipe Navigation** — palm velocity > 100 px/frame → `Alt+Left` / `Alt+Right`
* **Hold-to-drift auto-cursor** — point the index finger left, right, or
  up and hold for 3 seconds; the OS cursor starts drifting in that
  direction so you can reach the screen edges without a big arm sweep.
  Cancels the moment you move the hand. A live progress bar is shown
  on the HUD.
* **Finite-state machine** with 500 ms cooldown between non-IDLE transitions
  to prevent gesture flicker and accidental triggers.
* **Smoother cursor** — EMA smoothing (7-frame window) with a small
  velocity-based predictive lead, so the on-screen cursor reaches your
  intended target without trailing the hand.
* **Real-time HUD** showing active state, gesture, confidence, latency,
  FPS, and the hold-to-drift progress bar.
* **Detection log** in JSON Lines format (one record per detected gesture).
* **Unit tests** covering classification, debounce, cooldown, swipe,
  hold-to-drift, and cursor smoothing.

## Project layout

```
.
├── main.py                 # entry point: capture loop + HUD + logging
├── gesture_recognizer.py   # GestureDetector + state machine + smoothing
├── hand_tracker.py         # MediaPipe Hands wrapper
├── mouse_controller.py     # pyautogui-based OS event mapping
├── test_detector.py        # unit tests (no camera / mediapipe required)
├── requirements.txt        # Python dependencies
└── README.md               # this file
```

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Tested with `mediapipe==0.10.35`. The old `mp.solutions.hands` API was
removed in MediaPipe ≥ 0.10.20; this project uses the new
`mp.tasks.vision.HandLandmarker` API, which auto-downloads a small
`hand_landmarker.task` model (~5 MB) into `./models/` on first run.

> **Tip — pip on Windows + system Python:** if `pip install` crashes
> with `PermissionError: ... numpy-2.4.6.dist-info`, it's because the
> system Python is installed under `C:\Program Files\` and pip can't
> read it. The clean fix is a virtual environment:
>
> ```powershell
> python -m venv .venv
> .\.venv\Scripts\Activate.ps1
> python -m pip install --upgrade pip
> python -m pip install -r requirements.txt
> ```

### 2. Run the system

```bash
python main.py
```

A window titled **"Air Gesture Control"** will open, mirroring your webcam
feed with the detected hand landmarks and HUD overlay drawn on top.

#### CLI flags

| Flag                | Default              | Description                              |
|---------------------|----------------------|------------------------------------------|
| `--camera N`        | `0`                  | Camera device index                      |
| `--width W`         | `640`                | Capture width                            |
| `--height H`        | `480`                | Capture height                           |
| `--log path`        | `gesture_log.jsonl`  | JSONL log file (toggle in-app with `d`) |
| `--no-mouse`        | off                  | Run detection only, never move the OS mouse |
| `--complexity 0\|1` | `1`                  | MediaPipe model complexity (0 = lite)    |

#### In-app keys

| Key      | Action                              |
|----------|-------------------------------------|
| `q` / `Esc` | Quit                              |
| `d`      | Toggle detection logging            |
| `r`      | Reset the gesture state machine     |

## Gesture reference

| # | Gesture              | Hand pose                                                    | Action                       |
|---|----------------------|--------------------------------------------------------------|------------------------------|
| 1 | **Index Cursor**     | Only index finger extended, others closed                    | Move OS cursor               |
| 2 | **Pinch Click**      | Thumb + index distance < 30 px                               | Left mouse click             |
| 3 | **Two-Finger Zoom**  | Index + middle extended, others closed; palm stable          | `Ctrl +` (zoom in) / `Ctrl -` (zoom out) |
| 4 | **Fist Drag**        | All five fingers closed                                      | Mouse drag (while held)      |
| 5 | **Palm Open Pause**  | All five fingers extended and spread                         | `Space` (play/pause)         |
| 6 | **Swipe**            | Palm moves ≥ 100 px horizontally per frame                   | `Alt+Left` / `Alt+Right`     |
| 7 | **Hold-to-Drift**    | Index finger held pointing left/right/up for 3 s             | Cursor auto-drifts in that direction (cancels on any hand motion) |

## State machine

```
                    IDLE
                      |
        +------+------+------+------+------+
        |             |             |      |
        v             v             v      v
  CURSOR_ACTIVE  PINCHING     DRAGGING  ZOOMING  SWIPING
```

* A non-IDLE state must wait **500 ms** before transitioning to another
  non-IDLE state.
* `PALM_OPEN` does **not** occupy the FSM; it acts as an edge-triggered
  global pause so it never blocks other gestures.
* When `SWIPING` fires, the swipe history is consumed so a single hand
  crossing can only fire the gesture once per crossing.

## Output / logging

A detection log (one JSON object per line) is written to
`gesture_log.jsonl` whenever logging is enabled (toggle with `d`).

```json
{"t": 1717770000.123, "gesture": "PINCH_CLICK", "state": "PINCHING",
 "confidence": 0.91, "latency_ms": 12.4}
{"t": 1717770000.456, "gesture": "INDEX_CURSOR", "state": "CURSOR_ACTIVE",
 "confidence": 1.0, "latency_ms": 9.8}
```

The HUD overlays the following on the live video:

* Active state (top-left panel)
* Detected gesture + confidence score
* End-to-end detection latency in ms
* FPS counter (top-right, 30-frame rolling average)
* Centered gesture banner when confidence > 0.5

## Testing

Run the full unit test suite (no camera required):

```bash
python test_detector.py
```

The suite covers:

| Test                          | Verifies                                        |
|-------------------------------|-------------------------------------------------|
| `test_pinch_classifies`       | thumb + index < 30 px → `PINCH_CLICK`            |
| `test_index_cursor_classifies`| only index extended → `INDEX_CURSOR`            |
| `test_fist_drag_classifies`   | all closed → `FIST_DRAG`                        |
| `test_palm_open_classifies`   | spread open hand → `PALM_OPEN`                  |
| `test_two_finger_zoom_classifies` | index + middle up → `TWO_FINGER_ZOOM`        |
| `test_click_debounce`         | repeated pinches within 200 ms fire once        |
| `test_state_cooldown`         | 500 ms cooldown blocks state change             |
| `test_returns_to_idle_when_no_hand` | empty input → IDLE                       |
| `test_right_swipe`            | fast rightward palm motion → `swipe=right`      |
| `test_no_drift_before_hold_threshold` | drift only starts after 3 s hold         |
| `test_drift_cancels_on_pose_break`   | drift stops when finger is retracted     |
| `test_drift_direction_classification`| left/right/up directions classify correctly|
| `test_hold_progress_published`       | HUD progress is 0..1 over the hold window|
| `test_cursor_smoothing_larger_window`| smoothed cursor trails raw input           |

Expected output:

```
Ran 14 tests in 0.13s
OK
```

Expected output:

```
Ran 14 tests in 0.13s
OK
```

## Implementation notes

* **Smoothing** — Cursor and drag positions use an exponential moving
  average with `alpha = 2 / (window + 1)` (a standard EMA) over a
  7-frame window, giving more weight to recent frames without being
  jittery. The cursor adds a small velocity-based predictive lead
  (capped at 60 px) so the on-screen cursor reaches the user's
  intended target faster than the raw hand position would.
* **Hold-to-drift** — When the index finger is held pointing in a
  single direction for 3 seconds, the detector emits a continuous
  per-second drift vector (starting at 220 px/s, ramping linearly up
  to 900 px/s over the next 4 seconds). The drift cancels the
  moment the wrist moves more than 35 px from where the hold started,
  or the pointing pose breaks (e.g. finger curls). The HUD shows a
  live progress bar so the user can see the 3-second countdown. The
  **down** direction is intentionally not supported because it
  conflicts with the "index extended" classifier.
* **Pinch debounce** — Implemented in `GestureDetector._populate_payload`:
* **Pinch debounce** — Implemented in `GestureDetector._populate_payload`:
  the `click_triggered` flag is set only when `now_ms - last_click_at
  >= 200`.
* **Zoom stability** — The two-finger zoom only fires a delta when the
  palm-center standard deviation across the last 5 frames is below
  `ZOOM_STABILITY_PX` (15 px), preventing the zoom value from snapping
  around when the hand is moving.
* **Cursor mapping** — `MouseController._map` applies a configurable
  inset (10 % by default) so the cursor doesn't slam to the screen edge
  when the hand is at the camera's edge.
* **No-mouse mode** — `--no-mouse` is great for demos: detection
  still runs, the HUD still shows what *would* have happened, but the
  real mouse cursor never moves.
* **Error handling** — `main.py` recovers from transient camera read
  failures and cleanly releases the mouse button on exit.

## Performance expectations

On a modern laptop (Intel i5/i7 or Apple M-series) with model
complexity = 1 and a 640×480 capture, the end-to-end latency from
**hand movement → cursor response** is typically **15-30 ms**, well
under the 100 ms target in the spec. FPS is bounded by the camera
(usually 30 fps).

## License

MIT — do whatever you want, but please don't ship a touchless UI to
production without a hardware "kill switch" key (we use `q` / `Esc`).
