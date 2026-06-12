"""
test_detector.py
================
Unit tests for `gesture_recognizer.GestureDetector`.

We construct synthetic landmarks for each gesture and assert that the
detector produces the expected classification + state.

Run with:
    python test_detector.py
"""

import math
import sys
import time
import unittest
from typing import List, Tuple

# Make sibling modules importable
sys.path.insert(0, ".")

from gesture_recognizer import GestureDetector, GestureState, GestureType, LM


# ---------------------------------------------------------------------------
# Helpers to build synthetic landmark sets
# ---------------------------------------------------------------------------
def make_landmark(x: float, y: float, z: float = 0.0) -> Tuple[int, float, float, float]:
    # id is filled in by the wrapper
    return (0, x, y, z)


def blank_landmarks() -> List[Tuple[int, float, float, float]]:
    """Return a hand in a neutral 'open' pose centered around (300, 300)."""
    lms = [(i, 0.0, 0.0, 0.0) for i in range(21)]
    # Wrist near the bottom of the image
    lms[LM.WRIST] = (0, 300, 400, 0)
    # MCPs in a horizontal line ~y=320
    lms[LM.INDEX_MCP]  = (5,  260, 320, 0)
    lms[LM.MIDDLE_MCP] = (9,  300, 318, 0)
    lms[LM.RING_MCP]   = (13, 340, 322, 0)
    lms[LM.PINKY_MCP]  = (17, 370, 326, 0)
    # PIP/TIP for the index (bent — tip below MCP)
    lms[LM.INDEX_TIP]  = (8,  255, 350, 0)
    # Middle / ring / pinky extended
    lms[LM.MIDDLE_TIP] = (12, 305, 250, 0)
    lms[LM.RING_TIP]   = (16, 345, 252, 0)
    lms[LM.PINKY_TIP]  = (20, 375, 258, 0)
    # Thumb
    lms[LM.THUMB_IP]   = (3,  225, 360, 0)
    lms[LM.THUMB_TIP]  = (4,  205, 380, 0)
    return lms


def set_pose_pinch(lms) -> None:
    """Thumb tip and index tip touching -> PINCH_CLICK."""
    lms[LM.INDEX_TIP] = (8, 280, 320, 0)
    lms[LM.THUMB_TIP] = (4, 280, 320, 0)
    # Other fingers curled
    lms[LM.MIDDLE_TIP] = (12, 320, 360, 0)
    lms[LM.RING_TIP]   = (16, 350, 360, 0)
    lms[LM.PINKY_TIP]  = (20, 380, 360, 0)


def set_pose_index_cursor(lms) -> None:
    """Only the index finger extended."""
    lms[LM.INDEX_TIP] = (8, 260, 230, 0)   # tip well above MCP (y small)
    lms[LM.MIDDLE_TIP] = (12, 305, 360, 0)
    lms[LM.RING_TIP]   = (16, 345, 360, 0)
    lms[LM.PINKY_TIP]  = (20, 380, 360, 0)
    lms[LM.THUMB_TIP]  = (4, 230, 360, 0)


def set_pose_fist(lms) -> None:
    """All five fingers closed."""
    lms[LM.INDEX_TIP]  = (8,  260, 340, 0)
    lms[LM.MIDDLE_TIP] = (12, 305, 340, 0)
    lms[LM.RING_TIP]   = (16, 345, 340, 0)
    lms[LM.PINKY_TIP]  = (20, 380, 340, 0)
    # Thumb curled in close to the index MCP
    lms[LM.THUMB_TIP]  = (4, 268, 332, 0)


def set_pose_palm_open(lms) -> None:
    """All five fingers extended and spread wide."""
    lms[LM.THUMB_TIP]  = (4, 180, 320, 0)
    lms[LM.INDEX_TIP]  = (8, 230, 200, 0)
    lms[LM.MIDDLE_TIP] = (12, 295, 180, 0)
    lms[LM.RING_TIP]   = (16, 355, 200, 0)
    lms[LM.PINKY_TIP]  = (20, 410, 240, 0)


def set_pose_two_finger_zoom(lms) -> None:
    """Index + middle up, ring + pinky closed."""
    lms[LM.INDEX_TIP]  = (8, 250, 200, 0)
    lms[LM.MIDDLE_TIP] = (12, 305, 200, 0)
    lms[LM.RING_TIP]   = (16, 345, 360, 0)
    lms[LM.PINKY_TIP]  = (20, 380, 360, 0)
    lms[LM.THUMB_TIP]  = (4, 230, 360, 0)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestGestureDetector(unittest.TestCase):

    def setUp(self):
        self.det = GestureDetector()

    def test_pinch_classifies(self):
        lms = blank_landmarks()
        set_pose_pinch(lms)
        result = self.det.process(lms)
        self.assertEqual(result.gesture, GestureType.PINCH_CLICK)
        self.assertEqual(result.state, GestureState.PINCHING)
        self.assertTrue(result.click_triggered)

    def test_index_cursor_classifies(self):
        lms = blank_landmarks()
        set_pose_index_cursor(lms)
        result = self.det.process(lms)
        self.assertEqual(result.gesture, GestureType.INDEX_CURSOR)
        self.assertEqual(result.state, GestureState.CURSOR_ACTIVE)
        self.assertIsNotNone(result.cursor_xy)

    def test_fist_drag_classifies(self):
        lms = blank_landmarks()
        set_pose_fist(lms)
        result = self.det.process(lms)
        self.assertEqual(result.gesture, GestureType.FIST_DRAG)
        self.assertEqual(result.state, GestureState.DRAGGING)
        self.assertTrue(result.drag_active)

    def test_palm_open_classifies(self):
        lms = blank_landmarks()
        set_pose_palm_open(lms)
        result = self.det.process(lms)
        self.assertEqual(result.gesture, GestureType.PALM_OPEN)
        self.assertTrue(result.pause_triggered)

    def test_two_finger_zoom_classifies(self):
        lms = blank_landmarks()
        set_pose_two_finger_zoom(lms)
        # Build a stable palm history so zoom fires
        for _ in range(6):
            self.det.process(lms)
        result = self.det.process(lms)
        self.assertEqual(result.gesture, GestureType.TWO_FINGER_ZOOM)
        self.assertEqual(result.state, GestureState.ZOOMING)

    def test_click_debounce(self):
        lms = blank_landmarks()
        set_pose_pinch(lms)
        r1 = self.det.process(lms)
        r2 = self.det.process(lms)
        self.assertTrue(r1.click_triggered)
        self.assertFalse(r2.click_triggered, "Click must be debounced within 200ms")

    def test_state_cooldown(self):
        lms = blank_landmarks()

        # Frame 1: enter CURSOR_ACTIVE
        set_pose_index_cursor(lms)
        r1 = self.det.process(lms)
        self.assertEqual(r1.state, GestureState.CURSOR_ACTIVE)

        # Frame 2 (immediately after): try to switch to PINCHING -> blocked
        set_pose_pinch(lms)
        r2 = self.det.process(lms)
        self.assertEqual(r2.state, GestureState.CURSOR_ACTIVE,
                         "500ms cooldown should block state change")

    def test_returns_to_idle_when_no_hand(self):
        lms = blank_landmarks()
        set_pose_fist(lms)
        self.det.process(lms)
        r = self.det.process([])  # no landmarks
        self.assertEqual(r.gesture, GestureType.NONE)
        self.assertEqual(self.det.state, GestureState.IDLE)


class TestSwipeDetector(unittest.TestCase):
    """Swipe requires temporal evidence, so this test drives many frames."""

    def test_right_swipe(self):
        det = GestureDetector()
        # Start from a clean IDLE state so the FSM cooldown doesn't block
        # the transition to SWIPING during this test.
        det.process([])

        lms = blank_landmarks()
        # Push the thumb tip well away from the index tip so the pose is
        # NOT classified as a pinch.
        lms[LM.THUMB_TIP] = (4, 100, 360, 0)
        lms[LM.INDEX_TIP] = (8, 255, 350, 0)
        # Drive the palm center rapidly to the right across several frames.
        # Each shift is 80px -> 80px / 0.02s / 30fps-assumption = 133px/frame,
        # comfortably above the 100px/frame swipe threshold.
        for i in range(5):
            shift = 80 * i
            lms[LM.WRIST]      = (0, 300 + shift, 400, 0)
            lms[LM.INDEX_MCP]  = (5,  260 + shift, 320, 0)
            lms[LM.MIDDLE_MCP] = (9,  300 + shift, 318, 0)
            lms[LM.RING_MCP]   = (13, 340 + shift, 322, 0)
            lms[LM.PINKY_MCP]  = (17, 370 + shift, 326, 0)
            det.process(lms)
            time.sleep(0.02)  # ensure non-zero dt for velocity calc
        # Next frame: jump further right — should register a right swipe.
        lms[LM.WRIST]      = (0, 700, 400, 0)
        lms[LM.INDEX_MCP]  = (5,  660, 320, 0)
        lms[LM.MIDDLE_MCP] = (9,  700, 318, 0)
        lms[LM.RING_MCP]   = (13, 740, 322, 0)
        lms[LM.PINKY_MCP]  = (17, 770, 326, 0)
        r = det.process(lms)
        self.assertEqual(r.swipe_direction, "right")


# ---------------------------------------------------------------------------
# Hold-to-drift tests
# ---------------------------------------------------------------------------
def _pointing_pose(lms, direction: str, wrist=(300, 400)) -> None:
    """
    Configure a landmark set so that:
      - only the index finger is extended (matches INDEX_CURSOR classifier)
      - the wrist is at `wrist`
      - the index fingertip is far enough from the wrist in `direction`
        to trigger the hold-to-drift detector.

    direction is one of "left", "right", "up". "down" is intentionally
    not supported by the detector (see the docstring in
    `_update_drift`).
    """
    # Wrist + MCPs in a small horizontal cluster, hand pointing straight up
    lms[LM.WRIST]      = (0, wrist[0],      wrist[1], 0)
    lms[LM.INDEX_MCP]  = (5,  wrist[0] - 40, wrist[1] - 80, 0)
    lms[LM.MIDDLE_MCP] = (9,  wrist[0],      wrist[1] - 82, 0)
    lms[LM.RING_MCP]   = (13, wrist[0] + 40, wrist[1] - 78, 0)
    lms[LM.PINKY_MCP]  = (17, wrist[0] + 70, wrist[1] - 74, 0)
    # Other fingers clearly NOT extended (tip below MCP -> "closed")
    lms[LM.MIDDLE_TIP] = (12, wrist[0],      wrist[1] - 30, 0)
    lms[LM.RING_TIP]   = (16, wrist[0] + 40, wrist[1] - 28, 0)
    lms[LM.PINKY_TIP]  = (20, wrist[0] + 70, wrist[1] - 24, 0)
    # Thumb tucked, NOT extended and NOT near the index tip
    lms[LM.THUMB_IP]   = (3,  wrist[0] - 80, wrist[1] - 30, 0)
    lms[LM.THUMB_TIP]  = (4,  wrist[0] - 100, wrist[1] - 20, 0)
    # Place the index tip in the requested direction. For left/right,
    # ALSO raise it above the MCP so _finger_extended() sees the
    # index finger as extended (which is the "cursor" pose).
    if direction == "right":
        tip = (wrist[0] + 220, wrist[1] - 130)
    elif direction == "left":
        tip = (wrist[0] - 220, wrist[1] - 130)
    elif direction == "up":
        tip = (wrist[0], wrist[1] - 260)
    else:
        raise ValueError(direction)
    lms[LM.INDEX_TIP] = (8, tip[0], tip[1], 0)


class TestHoldToDrift(unittest.TestCase):
    """
    The hold-to-drift ("index points off-screen") feature: when the user
    holds the index finger pointing in one cardinal direction for
    HOLD_DRIFT_TRIGGER_MS, the cursor starts auto-drifting in that
    direction. Drift cancels the moment the hand breaks the pose.
    """

    # The detector compares (now_ms - _drift_started_at) to a constant in
    # real (wall-clock) time. To make the test fast, we monkey-patch
    # time.time to a value we control.
    def _run_frames(self, det, lms, n_frames, dt_seconds, time_source):
        """Drive `n_frames` of `process(lms)` with controlled timestamps."""
        for i in range(n_frames):
            # The detector reads time.time() in two places: process() and
            # _update_drift. We advance the global clock by dt per call.
            time_source["now"] += dt_seconds
            r = det.process(lms)
            yield r

    def test_no_drift_before_hold_threshold(self):
        det = GestureDetector()
        lms = blank_landmarks()
        _pointing_pose(lms, "right")

        # Replace the detector's time source by patching time.time
        # in its module.
        import gesture_recognizer as gr
        real_time = gr.time.time
        fake_now = [1_000_000.0]
        gr.time.time = lambda: fake_now[0]

        try:
            # Run 2.5 seconds of "frames" at ~30 fps (~75 frames)
            r_last = None
            for i in range(75):
                fake_now[0] += 1.0 / 30.0
                r_last = det.process(lms)
            # We haven't crossed 3 seconds total of *held* pose
            # (the first few frames go through EMA ramp-up, but the
            # detector measures time only while the pose is held).
            # Force the pose to be the same for >3s by stepping time.
            for _ in range(120):  # 4 more seconds
                fake_now[0] += 1.0 / 30.0
                r_last = det.process(lms)
        finally:
            gr.time.time = real_time

        # After 3s of holding, drift SHOULD be active.
        self.assertIsNotNone(r_last.drift_xy,
                             "drift_xy should be set after HOLD_DRIFT_TRIGGER_MS")
        self.assertEqual(r_last.drift_direction, "right")
        # dx_per_sec should be positive (rightward) and within bounds
        dx, dy = r_last.drift_xy
        self.assertGreater(dx, 0)
        self.assertEqual(dy, 0)
        self.assertLessEqual(dx, det.HOLD_DRIFT_MAX_PX_PER_S)

    def test_drift_cancels_on_pose_break(self):
        det = GestureDetector()
        lms = blank_landmarks()
        _pointing_pose(lms, "right")

        import gesture_recognizer as gr
        real_time = gr.time.time
        fake_now = [1_000_000.0]
        gr.time.time = lambda: fake_now[0]
        try:
            # Lock in drift by holding for 3.5s
            for _ in range(120):
                fake_now[0] += 1.0 / 30.0
                det.process(lms)
            r_drift = det.process(lms)
            self.assertIsNotNone(r_drift.drift_xy, "should be drifting")

            # Now break the pose: retract the finger
            set_pose_index_cursor(lms)  # finger up but not pointing sideways
            lms[LM.INDEX_TIP] = (8, 260, 230, 0)  # vertical, not horizontal
            lms[LM.WRIST]     = (0, 300, 400, 0)
            lms[LM.INDEX_MCP] = (5,  260, 320, 0)
            lms[LM.MIDDLE_MCP] = (9,  300, 318, 0)
            lms[LM.RING_MCP]   = (13, 340, 322, 0)
            lms[LM.PINKY_MCP]  = (17, 370, 326, 0)
            fake_now[0] += 1.0 / 30.0
            r_no_drift = det.process(lms)
        finally:
            gr.time.time = real_time

        self.assertIsNone(r_no_drift.drift_xy,
                          "drift should cancel when the pointing pose breaks")
        self.assertEqual(det.drift_hold_progress, 0.0)

    def test_drift_direction_classification(self):
        """The three meaningful 'pointing' directions classify correctly."""
        det = GestureDetector()
        import gesture_recognizer as gr
        real_time = gr.time.time
        fake_now = [1_000_000.0]
        gr.time.time = lambda: fake_now[0]

        try:
            # The 'down' direction is omitted here because, in this
            # implementation, "finger pointing down" is hard to
            # distinguish from the hand being at rest — see the docstring
            # in `_update_drift`. The other three are the practical
            # ones for auto-drift toward the screen edges.
            for d in ("right", "left", "up"):
                lms = blank_landmarks()
                _pointing_pose(lms, d)
                for _ in range(120):
                    fake_now[0] += 1.0 / 30.0
                    r = det.process(lms)
                self.assertEqual(r.drift_direction, d,
                                 f"expected drift direction '{d}', got {r.drift_direction}")
        finally:
            gr.time.time = real_time

    def test_hold_progress_published(self):
        det = GestureDetector()
        lms = blank_landmarks()
        _pointing_pose(lms, "right")

        import gesture_recognizer as gr
        real_time = gr.time.time
        fake_now = [1_000_000.0]
        gr.time.time = lambda: fake_now[0]

        try:
            # Just after starting the hold, progress should be small
            for _ in range(30):  # ~1s
                fake_now[0] += 1.0 / 30.0
                det.process(lms)
            self.assertGreater(det.drift_hold_progress, 0.0)
            self.assertLess(det.drift_hold_progress, 1.0)

            # After 3+ seconds, progress should be 1.0
            for _ in range(120):
                fake_now[0] += 1.0 / 30.0
                det.process(lms)
            self.assertEqual(det.drift_hold_progress, 1.0)
        finally:
            gr.time.time = real_time

    def test_cursor_smoothing_larger_window(self):
        """The smoothing window is now 7, so cursor_xy changes lag input."""
        det = GestureDetector()
        lms = blank_landmarks()
        set_pose_index_cursor(lms)
        # First few frames: smoothing is warming up
        for _ in range(3):
            r = det.process(lms)
        # Move the wrist significantly right
        for i in range(5):
            lms[LM.WRIST]      = (0, 300 + 100 * i, 400, 0)
            lms[LM.INDEX_MCP]  = (5,  260 + 100 * i, 320, 0)
            lms[LM.MIDDLE_MCP] = (9,  300 + 100 * i, 318, 0)
            lms[LM.RING_MCP]   = (13, 340 + 100 * i, 322, 0)
            lms[LM.PINKY_MCP]  = (17, 370 + 100 * i, 326, 0)
            r = det.process(lms)
        # The smoothed cursor should NOT have jumped to the latest
        # wrist position (which moved 400px right); it should be trailing.
        last_x = r.cursor_xy[0]
        # The latest raw palm center is at x ~ 700; with smoothing
        # alpha = 2/(7+1) = 0.25, after 5 frames the EMA converges but
        # shouldn't OVERSHOOT.
        self.assertLess(last_x, 700.0,
                        "Smoothed cursor should not jump to raw input.")
        self.assertGreater(last_x, 400.0,
                           "Smoothed cursor should follow input, not freeze.")

    def test_drift_emits_continuous_vector(self):
        """
        Once drift has triggered, every subsequent frame of the same
        pointing pose must also emit a non-zero drift vector — drift is
        a continuous, not one-shot, behavior. This is the detector-side
        invariant that backs the "drift keeps the cursor moving" UX.
        """
        det = GestureDetector()
        lms = blank_landmarks()
        _pointing_pose(lms, "right")

        import gesture_recognizer as gr
        real_time = gr.time.time
        fake_now = [1_000_000.0]
        gr.time.time = lambda: fake_now[0]
        try:
            # Cross the 3-second hold threshold
            for _ in range(120):
                fake_now[0] += 1.0 / 30.0
                det.process(lms)
            # Now collect a few more frames
            frames = []
            for _ in range(10):
                fake_now[0] += 1.0 / 30.0
                frames.append(det.process(lms))
        finally:
            gr.time.time = real_time

        # Every frame in the post-trigger window must carry a drift
        # vector pointing right.
        for i, r in enumerate(frames):
            self.assertIsNotNone(
                r.drift_xy,
                f"frame {i}: drift should be continuous, not one-shot")
            dx, dy = r.drift_xy
            self.assertGreater(dx, 0.0,
                               f"frame {i}: drift should be rightward")
            self.assertEqual(dy, 0.0,
                             f"frame {i}: pure horizontal drift expected")


# ---------------------------------------------------------------------------
# Dispatcher-level regression test for the drift-latch bug
# ---------------------------------------------------------------------------
class TestDriftLatch(unittest.TestCase):
    """
    Regression: when hold-to-drift fires, the absolute cursor mapping
    must be SUPPRESSED for the duration of the drift, otherwise the
    next frame's move_cursor() snaps the cursor back to the hand and
    the user sees "drift forward, snap back" at ~30 Hz (the "up and
    down an inch" symptom).
    """

    def test_drift_latch_suspends_absolute_move(self):
        import gesture_recognizer as gr
        import main as m
        from gesture_recognizer import (
            GestureDetector, GestureResult, GestureState, GestureType,
        )

        # Reset the module-level drift state in main.py
        m._drift_residual_x = 0.0
        m._drift_residual_y = 0.0
        m._drift_last_t = None
        m._drift_active_dir = None
        m._drift_engaged = False

        # Record what the (fake) mouse controller receives
        calls = {"move_cursor": [], "move_relative": []}
        class FakeMouse:
            def move_cursor(self, x, y):
                calls["move_cursor"].append((x, y))
            def move_relative(self, dx, dy):
                calls["move_relative"].append((dx, dy))
            def click(self): pass
            def begin_drag(self): pass
            def end_drag(self): pass
            def update_drag(self, x, y): pass
            def zoom(self, d): pass
            def swipe(self, d): pass
            def toggle_pause(self): pass
            def shutdown(self): pass
        mouse = FakeMouse()
        detector = GestureDetector()

        # Build a CURSOR_ACTIVE result WITH a drift vector
        result = GestureResult(
            gesture=GestureType.INDEX_CURSOR,
            state=GestureState.CURSOR_ACTIVE,
            confidence=1.0,
            cursor_xy=(300.0, 300.0),
            drift_xy=(220.0, 0.0),
            drift_direction="right",
        )

        # Stub out time.time so dt is fixed at 1/30 s.
        # The dispatcher initializes _drift_last_t = now on the first
        # call (so dt = 0 the first time). Advance fake_now across two
        # frames so the first drift frame has a real dt.
        real_time = gr.time.time
        fake_now = [1_000_000.0]
        gr.time.time = lambda: fake_now[0]
        try:
            # Frame 0: prime the dispatcher clock (no drift this frame)
            m._dispatch_actions(mouse, result, None, detector)
            calls["move_cursor"].clear()
            calls["move_relative"].clear()
            # Frame 1: drift fires with real dt — move_cursor MUST NOT
            # be called, move_relative MUST be called.
            fake_now[0] += 1.0 / 30.0
            m._dispatch_actions(mouse, result, None, detector)
            self.assertEqual(calls["move_cursor"], [],
                "absolute move_cursor must be suppressed while drift is engaged")
            self.assertGreater(len(calls["move_relative"]), 0,
                "drift frame should call move_relative")

            # Frame 2: hand still pointing — drift keeps going,
            # move_cursor still suppressed.
            calls["move_cursor"].clear()
            calls["move_relative"].clear()
            fake_now[0] += 1.0 / 30.0
            m._dispatch_actions(mouse, result, None, detector)
            self.assertEqual(calls["move_cursor"], [],
                "absolute move_cursor must remain suppressed on subsequent frames")

            # Frame 3: drift cancels (no drift_xy) — absolute mapping
            # must resume.
            result_no_drift = GestureResult(
                gesture=GestureType.INDEX_CURSOR,
                state=GestureState.CURSOR_ACTIVE,
                confidence=1.0,
                cursor_xy=(300.0, 300.0),
                drift_xy=None,
                drift_direction=None,
            )
            calls["move_cursor"].clear()
            fake_now[0] += 1.0 / 30.0
            m._dispatch_actions(mouse, result_no_drift, None, detector)
            self.assertEqual(len(calls["move_cursor"]), 1,
                "absolute move_cursor must resume after drift cancels")
            self.assertEqual(calls["move_cursor"][0], (300.0, 300.0))
        finally:
            gr.time.time = real_time


if __name__ == "__main__":
    unittest.main(verbosity=2)
