"""
main.py
=======
Real-time gesture-controlled mouse / UI driver.

Run with:
    python main.py

Keys
----
    q / ESC : quit
    d       : toggle detection logging to ./gesture_log.jsonl
    r       : reset gesture state machine
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import deque
from typing import Optional

import cv2

# Allow `python main.py` to find the package modules next to it
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gesture_recognizer import (  # noqa: E402
    GestureDetector, GestureResult, GestureState, GestureType,
)
from hand_tracker import HandTracker, HandTrackerConfig  # noqa: E402
from mouse_controller import MouseController  # noqa: E402


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("air_gesture")


# ---------------------------------------------------------------------------
# HUD drawing helpers
# ---------------------------------------------------------------------------
COLOR_BOX = (40, 40, 40)
COLOR_TEXT = (255, 255, 255)
COLOR_OK = (0, 200, 0)
COLOR_WARN = (0, 165, 255)
COLOR_GESTURE = (0, 255, 255)
COLOR_BG_PANEL = (30, 30, 30)


def draw_panel(frame, x, y, w, h, alpha=0.55):
    """Draw a translucent rectangle on the frame."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), COLOR_BG_PANEL, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def put_text(frame, text, x, y, color=COLOR_TEXT, scale=0.6, thickness=1):
    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Air-gesture mouse control")
    p.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    p.add_argument("--width", type=int, default=640, help="Capture width")
    p.add_argument("--height", type=int, default=480, help="Capture height")
    p.add_argument("--log", type=str, default="gesture_log.jsonl",
                   help="Path to detection log file (JSON lines)")
    p.add_argument("--no-mouse", action="store_true",
                   help="Run detection only; do not move the OS mouse")
    p.add_argument("--show-fps", action="store_true", default=True,
                   help="Show FPS counter on the HUD")
    p.add_argument("--complexity", type=int, default=1, choices=[0, 1],
                   help="(Deprecated) MediaPipe model complexity — the new "
                        "Tasks API does not expose this knob. Accepted for "
                        "backward compatibility; ignored at runtime.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # ---- Camera ---------------------------------------------------------
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        log.error("Could not open camera at index %d", args.camera)
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if actual_w == 0 or actual_h == 0:
        actual_w, actual_h = args.width, args.height
    log.info("Camera opened: %dx%d", actual_w, actual_h)

    # ---- Components -----------------------------------------------------
    tracker = HandTracker(HandTrackerConfig())
    detector = GestureDetector()
    mouse = MouseController(frame_size=(actual_w, actual_h))
    if args.no_mouse:
        # Replace the controller with a no-op shim by monkey-patching
        for fn in ("move_cursor", "click", "right_click", "double_click",
                   "begin_drag", "end_drag", "update_drag", "swipe",
                   "scroll", "shutdown"):
            setattr(mouse, fn, lambda *a, **k: None)

    # ---- State ----------------------------------------------------------
    log_file = None
    fps_buffer = deque(maxlen=30)
    last_frame_t = time.time()

    log.info("Press 'q' or ESC to quit. Press 'd' to toggle logging. Press 'r' to reset.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                log.warning("Camera read failed; retrying...")
                time.sleep(0.05)
                continue

            # Mirror so the hand movement matches the on-screen cursor
            frame = cv2.flip(frame, 1)

            t0 = time.time()
            hands = tracker.process(frame)
            landmarks = hands[0] if hands else None
            result = detector.process(landmarks)
            t1 = time.time()
            latency_ms = (t1 - t0) * 1000.0

            # ---- Action dispatch ---------------------------------------
            _dispatch_actions(mouse, result, landmarks, detector)

            # ---- HUD ---------------------------------------------------
            tracker.draw(frame, hands)
            _draw_hud(frame, result, latency_ms, detector)

            # ---- FPS counter -------------------------------------------
            now = time.time()
            fps_buffer.append(now - last_frame_t)
            last_frame_t = now
            if args.show_fps and len(fps_buffer) == fps_buffer.maxlen:
                avg_dt = sum(fps_buffer) / len(fps_buffer)
                fps = 1.0 / max(1e-6, avg_dt)
                cv2.putText(frame, f"FPS: {fps:5.1f}", (actual_w - 130, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_OK, 2, cv2.LINE_AA)

            # ---- Write detection log -----------------------------------
            if log_file and result.gesture != GestureType.NONE:
                record = {
                    "t": result.timestamp,
                    "gesture": result.gesture.value,
                    "state": result.state.value,
                    "confidence": round(result.confidence, 3),
                    "latency_ms": round(latency_ms, 2),
                }
                log_file.write(json.dumps(record) + "\n")
                log_file.flush()

            # ---- Show window -------------------------------------------
            cv2.imshow("Air Gesture Control", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            elif key == ord("d"):
                if log_file is None:
                    log_file = open(args.log, "a", encoding="utf-8")
                    log.info("Logging to %s", args.log)
                else:
                    log_file.close()
                    log_file = None
                    log.info("Logging disabled")
            elif key == ord("r"):
                detector.reset()
                log.info("Detector reset")

    except KeyboardInterrupt:
        log.info("Interrupted by user")
    finally:
        if log_file:
            log_file.close()
        mouse.shutdown()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


# ---------------------------------------------------------------------------
# Action dispatcher — keeps side effects out of the detector
# ---------------------------------------------------------------------------
_prev_state: Optional[GestureState] = None


def _dispatch_actions(mouse, result: GestureResult, landmarks, detector: GestureDetector) -> None:
    global _prev_state
    state = result.state

    # Release a held drag the moment we leave the DRAGGING state.
    if _prev_state == GestureState.DRAGGING and state != GestureState.DRAGGING:
        mouse.end_drag()
    _prev_state = state

    if state == GestureState.CURSOR_ACTIVE and result.cursor_xy is not None:
        mouse.move_cursor(*result.cursor_xy)

    if state == GestureState.CLICKING:
        if result.click_triggered:
            mouse.click()
        if result.right_click_triggered:
            mouse.right_click()
        if result.double_click_triggered:
            mouse.double_click()

    if state == GestureState.DRAGGING:
        if result.drag_xy is not None:
            mouse.begin_drag()
            mouse.update_drag(*result.drag_xy)
        # Drag release is handled by the _prev_state edge detector at the
        # top of this function. The previous in-branch check compared
        # detector._state against the same value as `state`, so it could
        # never be true and the mouse button was never released.

    if state == GestureState.SCROLLING and result.scroll_direction:
        mouse.scroll(result.scroll_direction)

    if state == GestureState.NAVIGATING and result.swipe_direction:
        mouse.swipe(result.swipe_direction)


# ---------------------------------------------------------------------------
# HUD
# ---------------------------------------------------------------------------
def _draw_hud(frame, result: GestureResult, latency_ms: float, detector: GestureDetector) -> None:
    h, w = frame.shape[:2]

    # Top-left status panel
    draw_panel(frame, 8, 8, 280, 100)
    put_text(frame, f"State   : {result.state.value}", 18, 30, scale=0.55)
    put_text(frame, f"Gesture : {result.gesture.value}", 18, 52, scale=0.55)
    put_text(frame, f"Confid. : {result.confidence:.2f}", 18, 72, scale=0.55)
    put_text(frame, f"Latency : {latency_ms:5.1f} ms", 18, 92, scale=0.55)

    # Help panel bottom-left
    draw_panel(frame, 8, h - 70, 320, 62)
    put_text(frame, "Index+Mid = Cursor   Mid down = Left Click",
             18, h - 48, color=COLOR_WARN, scale=0.5)
    put_text(frame, "Idx down = Right Click   Touch = Double Click   Thumb = Scroll",
             18, h - 28, color=COLOR_WARN, scale=0.5)

    # Gesture banner (big, only when a real gesture is active)
    if result.gesture != GestureType.NONE and result.confidence > 0.5:
        label = f"{result.gesture.value}  ({result.confidence:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        x = max(8, (w - tw) // 2)
        y = 38
        cv2.rectangle(frame, (x - 10, y - th - 8), (x + tw + 10, y + 8),
                      COLOR_BG_PANEL, -1)
        cv2.putText(frame, label, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_GESTURE, 2, cv2.LINE_AA)


if __name__ == "__main__":
    raise SystemExit(main())
 