# Air Gesture Control

A touchless hand-control system in Python. Uses **MediaPipe Tasks (HandLandmarker)** to detect 21 hand landmarks, classifies gestures in real time, and maps them to OS mouse/keyboard events via **pyautogui**.

```
+--------------------+        +---------------------+        +------------------+
|   Camera feed      |  -->   |  HandTracker        |  -->   | GestureDetector  |
|  (OpenCV VideoCap) |        |  (MediaPipe Tasks)  |        |  + FSM           |
+--------------------+        +---------------------+        +--------+---------+
                                                                       |
                                                                       v
                                                              +------------------+
                                                              | MouseController  |
                                                              |  (pyautogui)     |
                                                              +------------------+
```

## Project layout

```
.
├── main.py                 # entry point: capture loop + HUD + logging
├── gesture_recognizer.py   # GestureDetector + FSM + One Euro filter smoothing
├── hand_tracker.py         # MediaPipe HandLandmarker wrapper
├── mouse_controller.py     # pyautogui OS event mapping
├── test_detector.py        # unit tests (no camera/mediapipe required)
├── requirements.txt        # Python dependencies
├── models/
│   └── hand_landmarker.task  # auto-downloaded on first run (~5 MB)
└── README.md
```

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows tip:** if `pip install` fails with a `PermissionError` (system Python under `C:\Program Files\`), use a virtual environment:
>
> ```powershell
> python -m venv .venv
> .\.venv\Scripts\Activate.ps1
> python -m pip install --upgrade pip
> python -m pip install -r requirements.txt
> ```

Requires `mediapipe >= 0.10.20`. The `hand_landmarker.task` model (~5 MB) is downloaded automatically into `./models/` on first run.

### 2. Run

```bash
python main.py
```

A window titled **"Air Gesture Control"** opens showing your webcam feed with hand landmarks and HUD overlay.

### CLI flags

| Flag | Default | Description |
|---|---|---|
| `--camera N` | `0` | Camera device index |
| `--width W` | `640` | Capture width |
| `--height H` | `480` | Capture height |
| `--log path` | `gesture_log.jsonl` | JSONL log file path |
| `--no-mouse` | off | Run detection only — never move the OS mouse |
| `--complexity 0\|1` | `1` | Accepted for backward compatibility; ignored at runtime |

### In-app keyboard shortcuts

| Key | Action |
|---|---|
| `q` / `Esc` | Quit |
| `d` | Toggle detection logging to file |
| `r` | Reset the gesture state machine |

---

## Gesture reference

| Gesture | Hand pose | OS action |
|---|---|---|
| **Index Cursor** | Only index finger extended, others closed | Moves the OS cursor |
| **Pinch Click** | Thumb + index tip distance < 30 px | Left mouse click (200 ms debounce) |
| **Two-Finger Zoom** | Index + middle extended, ring + pinky closed, palm still | `Ctrl +` / `Ctrl -` |
| **Fist Drag** | All five fingers closed | Mouse button held + drag |
| **Palm Open Pause** | All five fingers extended and spread | `Space` (play/pause) |
| **Swipe** | Palm moves ≥ 600 px/s horizontally | `Alt+Left` / `Alt+Right` |
| **Hold-to-Drift** | Index pointing left/right/up, held steady for 3 s | Cursor auto-drifts that direction |

---

## Features

### Gesture detection
- **One Euro filter** on the cursor — adaptive low-pass: heavy smoothing when the hand is still (kills jitter), light smoothing on fast moves (no perceptible lag). Far better feel than a fixed EMA window.
- **Velocity-based predictive lead** — a small fraction (18%) of the current hand velocity is added to the cursor position so it arrives at the target ahead of the raw hand, capped at 60 px to prevent flicker on fast flicks.
- **Zoom stability gate** — two-finger zoom only fires when the palm centre standard deviation across the last 7 frames is below 15 px, preventing jitter while the hand is moving.
- **Swipe debounce** — a single fast hand crossing fires `Alt+Left/Right` exactly once (700 ms lockout after each swipe).
- **Palm Open edge trigger** — the pause fires once on the leading edge of the open-palm pose; holding the palm open does not repeatedly spam `Space`.

### Hold-to-drift auto-cursor
Point the index finger left, right, or up and keep it still for **3 seconds**. The cursor then starts drifting in that direction at 220 px/s, ramping linearly up to 900 px/s over the next 4 seconds. Drift cancels immediately if:
- The wrist moves more than 35 px from where the hold started.
- The pointing pose breaks (finger curls, direction changes).

A live **progress bar** in the HUD counts down the 3 seconds and turns green once drift is active. The **down** direction is intentionally unsupported because pointing down conflicts with the "index extended" classifier.

### Finite-state machine
```
                    IDLE
                      |
       +-------+------+------+-------+
       |       |             |       |
       v       v             v       v
 CURSOR_ACTIVE PINCHING   DRAGGING ZOOMING SWIPING
```
- A **500 ms cooldown** is enforced between non-IDLE state transitions to prevent gesture flicker.
- `PALM_OPEN` does **not** occupy the FSM — it acts as a global edge-triggered action so it never blocks other gestures.

### HUD overlay
Drawn on the live camera feed every frame:
- Active FSM state and detected gesture + confidence score
- End-to-end detection latency (ms)
- FPS counter (30-frame rolling average, top-right)
- Hold-to-drift progress bar (bottom of the info panel)
- Centered gesture banner when confidence > 0.5
- Quick help panel (bottom-left)

### Detection logging
When enabled (toggle with `d`), one JSON record is appended per detected gesture:

```json
{"t": 1717770000.123, "gesture": "PINCH_CLICK", "state": "PINCHING", "confidence": 0.91, "latency_ms": 12.4}
{"t": 1717770000.456, "gesture": "INDEX_CURSOR", "state": "CURSOR_ACTIVE", "confidence": 1.0, "latency_ms": 9.8}
```

### No-mouse demo mode
`--no-mouse` monkey-patches all `MouseController` methods to no-ops. Detection, HUD, and logging continue to run normally — useful for demos or testing without side effects.

---

## Architecture notes

| Module | Responsibility |
|---|---|
| `hand_tracker.py` | Wraps `mediapipe.tasks.vision.HandLandmarker`; converts normalized landmarks to pixel-space `(id, x, y, z)` tuples; draws skeleton on frame |
| `gesture_recognizer.py` | Per-frame classifiers (one function per gesture) → confidence scores; FSM gating; One Euro filter; hold-to-drift state machine |
| `mouse_controller.py` | Maps pixel coords to screen coords (10% inset); dispatches `pyautogui` calls; manages drag state |
| `main.py` | Camera loop; calls tracker → detector → dispatcher; draws HUD; handles keyboard; writes log |

`MouseController._map` applies a 10% inset on all four edges so the cursor never jams at the screen boundary when the hand reaches the camera edge.

---

## Running tests

```bash
python test_detector.py
```

No camera or MediaPipe installation required.

| Test | What it checks |
|---|---|
| `test_pinch_classifies` | thumb + index < 30 px → `PINCH_CLICK` |
| `test_index_cursor_classifies` | only index extended → `INDEX_CURSOR` |
| `test_fist_drag_classifies` | all fingers closed → `FIST_DRAG` |
| `test_palm_open_classifies` | spread open hand → `PALM_OPEN` |
| `test_two_finger_zoom_classifies` | index + middle up → `TWO_FINGER_ZOOM` |
| `test_click_debounce` | repeated pinches within 200 ms fire only once |
| `test_state_cooldown` | 500 ms cooldown blocks rapid state changes |
| `test_returns_to_idle_when_no_hand` | empty input → IDLE |
| `test_right_swipe` | fast rightward palm motion → `swipe=right` |
| `test_no_drift_before_hold_threshold` | drift only starts after 3 s hold |
| `test_drift_cancels_on_pose_break` | drift stops when finger retracts |
| `test_drift_direction_classification` | left/right/up classify correctly |
| `test_hold_progress_published` | HUD progress is 0..1 during the hold window |
| `test_cursor_smoothing_larger_window` | smoothed cursor trails raw input |

Expected output:
```
Ran 14 tests in 0.13s
OK
```

---

## Dependencies

```
mediapipe >= 0.10.20
opencv-python >= 4.8.0
numpy >= 1.24.0
pyautogui >= 0.9.54
```

Tested with Python 3.12 on Windows 11.

---

## Performance

On a modern laptop (Intel i5/i7) at 640×480 with the default model, end-to-end latency from hand movement to cursor response is typically **15–30 ms**. FPS is camera-bound (usually 30 fps).

---

## License

MIT — do whatever you want, but please don't ship a touchless UI to production without a hardware kill switch (this project uses `q` / `Esc`).
