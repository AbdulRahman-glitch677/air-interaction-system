"""
gesture_recognizer.py
=====================
Core gesture detection module.

Exposes:
    GestureType  (enum of all detectable gestures)
    GestureState (enum of the finite-state machine states)
    GestureResult (dataclass returned per-frame for a detected gesture)
    GestureDetector (class encapsulating detection rules + state machine)

Design goals:
    - Stateless classification per frame (one function per gesture)
    - Stateful state-machine to prevent conflicts
    - Smoothing, debouncing, hysteresis handled here
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class GestureType(str, Enum):
    NONE = "NONE"
    INDEX_CURSOR = "INDEX_CURSOR"
    PINCH_CLICK = "PINCH_CLICK"
    TWO_FINGER_ZOOM = "TWO_FINGER_ZOOM"
    FIST_DRAG = "FIST_DRAG"
    PALM_OPEN = "PALM_OPEN"
    SWIPE = "SWIPE"


class GestureState(str, Enum):
    IDLE = "IDLE"
    CURSOR_ACTIVE = "CURSOR_ACTIVE"
    PINCHING = "PINCHING"
    DRAGGING = "DRAGGING"
    ZOOMING = "ZOOMING"
    SWIPING = "SWIPING"


# MediaPipe landmark indices (used across the module for clarity)
class LM:
    WRIST = 0
    THUMB_TIP = 4
    THUMB_IP = 3
    INDEX_MCP = 5
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_TIP = 20


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass
class GestureResult:
    """Per-frame detection outcome."""
    gesture: GestureType = GestureType.NONE
    confidence: float = 0.0
    state: GestureState = GestureState.IDLE
    # Cursor payload (only used for INDEX_CURSOR + smoothing)
    cursor_xy: Optional[Tuple[float, float]] = None
    # Zoom payload (only used for TWO_FINGER_ZOOM)
    zoom_delta: float = 0.0
    # Swipe payload (only used for SWIPE)
    swipe_direction: Optional[str] = None  # "left" or "right"
    # Click / drag flags (set on edge transitions)
    click_triggered: bool = False
    drag_active: bool = False
    drag_xy: Optional[Tuple[float, float]] = None
    pause_triggered: bool = False
    # Hold-to-drift: when the index finger is held pointing in a single
    # direction for >= HOLD_DRIFT_TRIGGER_MS, the detector emits a
    # (dx, dy) per-second drift vector here. The main loop applies it
    # to the OS cursor on top of the natural cursor position.
    drift_xy: Optional[Tuple[float, float]] = None
    drift_direction: Optional[str] = None  # "left"|"right"|"up"|"down" while drifting
    # Internal metadata
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# HandTracker is defined in hand_tracker.py; we accept landmarks generically.
# ---------------------------------------------------------------------------
Landmarks = list  # list of (id, x, y, z) tuples, x/y in pixel coords
Point = Tuple[float, float]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _to_xy(lm) -> Point:
    """Normalize a landmark tuple to (x, y) in pixels."""
    return (float(lm[1]), float(lm[2]))


def _finger_extended(landmarks, tip_id: int, mcp_id: int) -> bool:
    """
    A finger is "extended" when its tip is meaningfully above (smaller y) its MCP.
    We use a tolerance to avoid flicker when the finger is nearly straight.
    """
    tip = landmarks[tip_id]
    mcp = landmarks[mcp_id]
    return (mcp[2] - tip[2]) > 30  # positive = tip is higher on the image


def _thumb_extended(landmarks) -> bool:
    """Thumb is extended when the tip is well to the side of the index MCP."""
    tip = _to_xy(landmarks[LM.THUMB_TIP])
    index_mcp = _to_xy(landmarks[LM.INDEX_MCP])
    return _dist(tip, index_mcp) > 70


# ---------------------------------------------------------------------------
# One Euro filter — adaptive cursor smoothing (Casiez et al., CHI 2012)
# ---------------------------------------------------------------------------
class _OneEuroFilter:
    """
    Adaptive low-pass filter: at low speeds the cutoff is low (strong
    smoothing, no jitter); at high speeds the cutoff rises (light
    smoothing, no perceptible lag). Far better feel for cursor control
    than a fixed-window moving average.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007,
                 d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._t_prev = t
            return x
        dt = max(1e-3, t - self._t_prev)
        self._t_prev = t
        # Velocity estimate, itself low-passed
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        # Cutoff scales with speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


# ---------------------------------------------------------------------------
# GestureDetector
# ---------------------------------------------------------------------------
class GestureDetector:
    """
    Classifies hand landmarks into a gesture per frame and runs a small
    finite-state machine that prevents conflicting gestures from firing
    in the same frame.
    """

    # Tunables (all distances in pixels at 640x480 reference resolution)
    PINCH_PIXELS = 30.0
    DEBOUNCE_CLICK_MS = 200
    STATE_CHANGE_COOLDOWN_MS = 500

    # Smoothing window for cursor / drag. Larger windows feel smoother
    # but introduce more latency. 7 frames @ 30 fps ≈ 230 ms, which is
    # still well under human reaction time and noticeably less jittery
    # than the previous 5-frame window.
    SMOOTH_WINDOW = 7
    # Cursor velocity (px/sec) computed from the last two smoothed
    # positions; we add a small fraction of it as a predictive lead so
    # the on-screen cursor reaches the user's intended target faster
    # than the raw hand position would. Capped so a fast flick doesn't
    # overshoot wildly.
    CURSOR_PREDICT_LEAD = 0.18           # fraction of velocity to add
    CURSOR_PREDICT_MAX_PX = 60.0         # never predict more than this

    # Swipe detection. Palm must travel faster than this (px/sec).
    # The old logic compared (vel/30) against 100 "per-frame" pixels,
    # which required ~3000 px/sec hand speed — swipes never fired.
    SWIPE_MIN_VEL_PX_S = 600.0
    SWIPE_HISTORY_FRAMES = 6
    # Fire at most one swipe per this window, so a single fast motion
    # doesn't spam Alt+Left/Right on every frame.
    SWIPE_DEBOUNCE_MS = 700.0

    # Zoom stability requirement (std-dev of palm center across N frames, px)
    ZOOM_STABILITY_PX = 15.0

    # ---- Hold-to-drift ("index points off-screen") tuning ----
    # Time the user must keep the index finger pointed in a single
    # direction before the cursor starts auto-drifting in that direction.
    HOLD_DRIFT_TRIGGER_MS = 3000.0
    # Minimum fingertip-to-wrist extension (pixels) to count as "pointing"
    HOLD_DRIFT_MIN_EXTEND_PX = 90.0
    # Required straightness: cosine similarity between (wrist->tip) and the
    # mean direction of the last few frames (1.0 = perfectly aligned).
    HOLD_DRIFT_ALIGN_COS = 0.85
    # Drift speed at trigger time, in pixels-per-second on the OS cursor.
    HOLD_DRIFT_START_PX_PER_S = 220.0
    # Drift speed ramps up linearly with how long the user keeps holding,
    # up to this ceiling.
    HOLD_DRIFT_MAX_PX_PER_S = 900.0
    # Time to reach max speed (ms). After this the drift is capped.
    HOLD_DRIFT_RAMP_MS = 4000.0
    # How far off-axis the wrist can move (px) before the drift is
    # considered "broken" and cancelled.
    HOLD_DRIFT_BREAK_PX = 35.0

    def __init__(self) -> None:
        # FSM bookkeeping
        self._state: GestureState = GestureState.IDLE
        self._state_entered_at: float = 0.0

        # Click debounce
        self._last_click_at: float = 0.0

        # Cursor smoothing (EMA over the last SMOOTH_WINDOW samples)
        self._cursor_history: deque[Point] = deque(maxlen=self.SMOOTH_WINDOW)

        # Swipe history: list of (x, y, t) tuples — never cleared on emit
        # (clearing would prevent the classifier from accumulating velocity
        # over multiple frames).
        self._swipe_history: deque[Tuple[float, float, float]] = deque(
            maxlen=self.SWIPE_HISTORY_FRAMES
        )

        # Zoom stability buffer
        self._palm_history: deque[Point] = deque(maxlen=self.SMOOTH_WINDOW)

        # Drag bookkeeping
        self._drag_history: deque[Point] = deque(maxlen=self.SMOOTH_WINDOW)

        # Pause debounce + edge trigger: the palm must leave the open
        # pose before another pause can fire, so holding the palm open
        # no longer spams play/pause every debounce period.
        self._last_pause_at: float = 0.0
        self._PAUSE_DEBOUNCE_MS = 800
        self._palm_open_active: bool = False

        # Swipe debounce bookkeeping
        self._last_swipe_at: float = 0.0

        # One Euro filters for the cursor: adaptive smoothing that is
        # heavy at low speed (kills jitter) and light at high speed
        # (no perceptible lag).
        self._cursor_filter_x = _OneEuroFilter()
        self._cursor_filter_y = _OneEuroFilter()

        # ---- Hold-to-drift state ----
        # When the index finger is held pointing in a single direction,
        # these fields accumulate evidence. Once the finger has been
        # pointing the same way for HOLD_DRIFT_TRIGGER_MS, we start
        # emitting a continuous drift vector on the cursor.
        self._drift_direction: Optional[str] = None        # "left"|"right"|"up"|"down"|None
        self._drift_started_at: float = 0.0                # ms timestamp when first locked on
        self._drift_last_update_at: float = 0.0            # ms timestamp of last successful frame
        self._drift_origin: Optional[Point] = None         # wrist position when drift locked on
        # Per-frame accumulator: (dx_per_sec, dy_per_sec) emitted via GestureResult.drift_xy
        self._drift_speed_xy: Tuple[float, float] = (0.0, 0.0)
        # Smoothed EMA of the wrist->tip vector (so we don't react to jitter)
        self._pointing_vec: Optional[Tuple[float, float]] = None
        # Public, read-only progress in [0, 1] toward triggering drift.
        # 0 = not holding a direction, 1 = drift just triggered. Clamped.
        # Useful for the HUD so the user can see the 3-second countdown.
        self.drift_hold_progress: float = 0.0

        # Logging list (consumed by main loop)
        self.detection_log: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @property
    def state(self) -> GestureState:
        return self._state

    def reset(self) -> None:
        """Reset all temporal state — call when no hand is visible."""
        self._state = GestureState.IDLE
        self._cursor_history.clear()
        self._swipe_history.clear()
        self._palm_history.clear()
        self._drag_history.clear()
        # Hold-to-drift state
        self._drift_direction = None
        self._drift_origin = None
        self._drift_speed_xy = (0.0, 0.0)
        self._pointing_vec = None
        self.drift_hold_progress = 0.0
        # Palm-open edge trigger + cursor smoothing
        self._palm_open_active = False
        self._cursor_filter_x.reset()
        self._cursor_filter_y.reset()

    def process(self, landmarks) -> GestureResult:
        """
        Run detection on a single frame of landmarks.

        Parameters
        ----------
        landmarks : list of (id, x, y, z) tuples as produced by HandTracker.
                    Must contain 21 entries.

        Returns
        -------
        GestureResult describing the gesture + any action payload.
        """
        now_ms = time.time() * 1000.0
        result = GestureResult(timestamp=time.time(), state=self._state)

        if not landmarks or len(landmarks) < 21:
            # No hand visible — drop back to IDLE and emit no actions
            self.reset()
            return result

        # ---- Run all per-frame classifiers ----
        cls = {
            GestureType.PINCH_CLICK:      self._classify_pinch(landmarks),
            GestureType.INDEX_CURSOR:     self._classify_index_cursor(landmarks),
            GestureType.FIST_DRAG:        self._classify_fist(landmarks),
            GestureType.PALM_OPEN:        self._classify_palm_open(landmarks),
            GestureType.TWO_FINGER_ZOOM:  self._classify_two_finger_zoom(landmarks),
            GestureType.SWIPE:            self._classify_swipe(landmarks),
        }

        # Highest confidence wins, subject to FSM guards below
        best_type, best_conf = max(cls.items(), key=lambda kv: kv[1])

        # ---- FSM gating ----
        # Only consider a state transition if the winning gesture has
        # non-zero confidence. Otherwise we'd latch onto a low-quality
        # default and never escape it.
        if best_type == GestureType.NONE or best_conf <= 0.0:
            desired = GestureState.IDLE
        else:
            desired = self._desired_state(best_type)
        if desired != self._state:
            # Enforce a 500ms cooldown between non-IDLE state transitions
            if desired != GestureState.IDLE and self._state != GestureState.IDLE:
                if (now_ms - self._state_entered_at) < self.STATE_CHANGE_COOLDOWN_MS:
                    # Stay in the current state; suppress a new gesture entering
                    # but still emit payloads for the current state below.
                    pass
                else:
                    self._enter_state(desired, now_ms)
            else:
                # IDLE -> anything (no cooldown), or anything -> IDLE
                self._enter_state(desired, now_ms)
        result.state = self._state

        # ---- Build action payload for the active state ----
        self._populate_payload(result, landmarks, best_type, best_conf, now_ms)

        # ---- Logging ----
        if result.gesture != GestureType.NONE:
            self.detection_log.append({
                "timestamp": result.timestamp,
                "gesture":   result.gesture.value,
                "confidence": round(best_conf, 3),
                "state":     result.state.value,
            })
            # keep log bounded
            if len(self.detection_log) > 5000:
                self.detection_log = self.detection_log[-2500:]

        return result

    # ------------------------------------------------------------------
    # Classifiers — each returns a confidence in [0, 1]
    # ------------------------------------------------------------------
    def _classify_pinch(self, landmarks) -> float:
        thumb = _to_xy(landmarks[LM.THUMB_TIP])
        index = _to_xy(landmarks[LM.INDEX_TIP])
        d = _dist(thumb, index)
        if d >= self.PINCH_PIXELS:
            return 0.0
        # Confidence ramps down linearly to 0 at the threshold
        return max(0.0, 1.0 - d / self.PINCH_PIXELS)

    def _classify_index_cursor(self, landmarks) -> float:
        # Only the index finger is extended
        index_ext = _finger_extended(landmarks, LM.INDEX_TIP, LM.INDEX_MCP)
        middle_ext = _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP)
        ring_ext = _finger_extended(landmarks, LM.RING_TIP, LM.RING_MCP)
        pinky_ext = _finger_extended(landmarks, LM.PINKY_TIP, LM.PINKY_MCP)
        thumb_ext = _thumb_extended(landmarks)
        if index_ext and not middle_ext and not ring_ext and not pinky_ext and not thumb_ext:
            return 1.0
        # Partial credit if index is up and others are clearly down
        if index_ext and not (middle_ext or ring_ext or pinky_ext):
            return 0.6
        return 0.0

    def _classify_fist(self, landmarks) -> float:
        # All five fingers closed
        fingers = [
            not _finger_extended(landmarks, LM.INDEX_TIP, LM.INDEX_MCP),
            not _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP),
            not _finger_extended(landmarks, LM.RING_TIP, LM.RING_MCP),
            not _finger_extended(landmarks, LM.PINKY_TIP, LM.PINKY_MCP),
            not _thumb_extended(landmarks),
        ]
        closed = sum(fingers)
        if closed == 5:
            return 1.0
        if closed == 4:  # tolerance: one finger slightly out
            return 0.7
        return 0.0

    def _classify_palm_open(self, landmarks) -> float:
        # All five extended AND spread wide
        fingers_up = [
            _finger_extended(landmarks, LM.INDEX_TIP, LM.INDEX_MCP),
            _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP),
            _finger_extended(landmarks, LM.RING_TIP, LM.RING_MCP),
            _finger_extended(landmarks, LM.PINKY_TIP, LM.PINKY_MCP),
            _thumb_extended(landmarks),
        ]
        if not all(fingers_up):
            return 0.0
        # Spread check: tips should be reasonably far apart
        tips = [
            _to_xy(landmarks[LM.THUMB_TIP]),
            _to_xy(landmarks[LM.INDEX_TIP]),
            _to_xy(landmarks[LM.MIDDLE_TIP]),
            _to_xy(landmarks[LM.RING_TIP]),
            _to_xy(landmarks[LM.PINKY_TIP]),
        ]
        total = sum(_dist(tips[i], tips[i + 1]) for i in range(4))
        # Normalize: hand width ~ wrist to middle MCP * 2.5
        wrist = _to_xy(landmarks[LM.WRIST])
        mid_mcp = _to_xy(landmarks[LM.MIDDLE_MCP])
        hand_size = max(1.0, _dist(wrist, mid_mcp) * 2.5)
        spread_ratio = total / hand_size
        if spread_ratio > 1.3:
            return 1.0
        if spread_ratio > 1.0:
            return 0.7
        return 0.0

    def _classify_two_finger_zoom(self, landmarks) -> float:
        # Index and middle extended, others closed
        idx = _finger_extended(landmarks, LM.INDEX_TIP, LM.INDEX_MCP)
        mid = _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP)
        rng = _finger_extended(landmarks, LM.RING_TIP, LM.RING_MCP)
        pky = _finger_extended(landmarks, LM.PINKY_TIP, LM.PINKY_MCP)
        if idx and mid and not rng and not pky:
            return 1.0
        if idx and mid and not (rng and pky):
            return 0.6
        return 0.0

    def _classify_swipe(self, landmarks) -> float:
        # Swipe is determined by palm-center velocity over a short window
        palm = self._palm_center(landmarks)
        now = time.time()
        self._swipe_history.append((palm[0], palm[1], now))
        if len(self._swipe_history) < 3:
            return 0.0
        x0, _, t0 = self._swipe_history[0]
        xn, _, tn = self._swipe_history[-1]
        if tn == t0:
            return 0.0
        vel = (xn - x0) / max(1e-3, (tn - t0))  # px/sec
        if abs(vel) >= self.SWIPE_MIN_VEL_PX_S:
            return min(1.0, abs(vel) / (self.SWIPE_MIN_VEL_PX_S * 2))
        return 0.0

    # ------------------------------------------------------------------
    # FSM helpers
    # ------------------------------------------------------------------
    def _desired_state(self, best_type: GestureType) -> GestureState:
        mapping = {
            GestureType.INDEX_CURSOR:    GestureState.CURSOR_ACTIVE,
            GestureType.PINCH_CLICK:     GestureState.PINCHING,
            GestureType.FIST_DRAG:       GestureState.DRAGGING,
            GestureType.TWO_FINGER_ZOOM: GestureState.ZOOMING,
            GestureType.SWIPE:           GestureState.SWIPING,
            # PALM_OPEN and NONE keep the state machine in IDLE so it can
            # act as a global "pause" trigger without occupying the FSM.
        }
        if best_type in mapping:
            return mapping[best_type]
        return GestureState.IDLE

    def _enter_state(self, new_state: GestureState, now_ms: float) -> None:
        # Exit handlers
        if self._state == GestureState.CURSOR_ACTIVE and new_state != GestureState.CURSOR_ACTIVE:
            # Restart cursor smoothing next time so the filter doesn't
            # lerp from a stale position.
            self._cursor_filter_x.reset()
            self._cursor_filter_y.reset()
        self._state = new_state
        self._state_entered_at = now_ms

    # ------------------------------------------------------------------
    # Payload population
    # ------------------------------------------------------------------
    def _populate_payload(
        self,
        result: GestureResult,
        landmarks,
        best_type: GestureType,
        best_conf: float,
        now_ms: float,
    ) -> None:
        result.gesture = best_type
        result.confidence = best_conf

        # Always track palm center for stability / velocity features
        palm = self._palm_center(landmarks)
        self._palm_history.append(palm)

        if self._state == GestureState.CURSOR_ACTIVE:
            self._cursor_history.append(palm)
            # One Euro filter: adaptive smoothing that suppresses jitter
            # when the hand is still but stays responsive on fast moves.
            t_s = now_ms / 1000.0
            result.cursor_xy = (
                self._cursor_filter_x(palm[0], t_s),
                self._cursor_filter_y(palm[1], t_s),
            )
            # Hold-to-drift: if the index finger is held pointing in one
            # direction for HOLD_DRIFT_TRIGGER_MS, start emitting a
            # continuous drift vector on top of the natural cursor.
            drift = self._update_drift(landmarks, palm, now_ms)
            if drift is not None:
                result.drift_xy = drift
                result.drift_direction = self._drift_direction

        elif self._state == GestureState.PINCHING:
            # Edge-triggered click with 200ms debounce
            if (now_ms - self._last_click_at) >= self.DEBOUNCE_CLICK_MS:
                result.click_triggered = True
                self._last_click_at = now_ms

        elif self._state == GestureState.DRAGGING:
            self._drag_history.append(palm)
            result.drag_active = True
            result.drag_xy = self._smoothed_drag()

        elif self._state == GestureState.ZOOMING:
            # Only trigger when palm is stable (low std-dev in x/y)
            if self._palm_stable():
                idx_tip = _to_xy(landmarks[LM.INDEX_TIP])
                mid_tip = _to_xy(landmarks[LM.MIDDLE_TIP])
                d = _dist(idx_tip, mid_tip)
                # Use a 200px reference so zoom deltas are normalized
                result.zoom_delta = (d - 100.0) / 100.0  # ~ -1 .. +1
            else:
                result.zoom_delta = 0.0

        elif self._state == GestureState.SWIPING:
            if (len(self._swipe_history) >= 2
                    and (now_ms - self._last_swipe_at) >= self.SWIPE_DEBOUNCE_MS):
                x0, _, _ = self._swipe_history[0]
                xn, _, _ = self._swipe_history[-1]
                result.swipe_direction = "right" if (xn - x0) > 0 else "left"
                # Fire exactly once per physical swipe: debounce + clear
                # the history so the next swipe needs a fresh build-up
                # (the old popleft re-fired Alt+Left/Right every frame).
                self._last_swipe_at = now_ms
                self._swipe_history.clear()

        # PALM_OPEN: edge-triggered pause (not part of FSM occupation).
        # The palm must LEAVE the open pose before it can fire again, so
        # holding the hand open doesn't spam play/pause.
        if best_type == GestureType.PALM_OPEN and best_conf >= 0.7:
            if (not self._palm_open_active
                    and (now_ms - self._last_pause_at) >= self._PAUSE_DEBOUNCE_MS):
                result.pause_triggered = True
                self._last_pause_at = now_ms
            self._palm_open_active = True
        else:
            self._palm_open_active = False

    # ------------------------------------------------------------------
    # Hold-to-drift ("index points off-screen")
    # ------------------------------------------------------------------
    def _update_drift(
        self, landmarks, palm: Point, now_ms: float,
    ) -> Optional[Tuple[float, float]]:
        """
        Track the wrist->index-tip vector. When the user has been holding
        the finger pointing in one of the four cardinal directions for at
        least HOLD_DRIFT_TRIGGER_MS, return a (dx_per_sec, dy_per_sec)
        drift vector for the main loop to apply. The drift cancels the
        instant the wrist moves off-axis or the pose breaks.

        Returns None when no drift should be applied this frame.
        """
        wrist = _to_xy(landmarks[LM.WRIST])
        tip   = _to_xy(landmarks[LM.INDEX_TIP])
        vec   = (tip[0] - wrist[0], tip[1] - wrist[1])
        mag   = math.hypot(*vec)

        # Smooth the pointing vector with an EMA so a single jittery
        # frame doesn't break alignment.
        alpha = 0.4
        if self._pointing_vec is None:
            self._pointing_vec = vec
        else:
            px, py = self._pointing_vec
            self._pointing_vec = (
                alpha * vec[0] + (1 - alpha) * px,
                alpha * vec[1] + (1 - alpha) * py,
            )
        smoothed = self._pointing_vec
        sm_mag = math.hypot(*smoothed)
        if sm_mag < 1e-3:
            # Degenerate pose — cancel any in-progress drift.
            self._cancel_drift()
            return None

        # 1) Must be a clear "pointing" pose: tip is well above the wrist.
        if mag < self.HOLD_DRIFT_MIN_EXTEND_PX:
            self._cancel_drift()
            return None

        # 2) Classify the direction from the smoothed vector.
        #    Map (dx, dy) to one of "left", "right", "up". "down" is
        #    intentionally omitted: pointing the index finger down
        #    conflicts with the "index extended" check above (the tip
        #    would be below the MCP, so the gesture would not be
        #    classified as INDEX_CURSOR at all). The three remaining
        #    directions cover the practical use cases (reaching the
        #    screen edges / top corner) and are unambiguous.
        #
        #    In a mirrored camera frame, +x is to the right of the
        #    user (right side of the screen) and +y is downward.
        ux, uy = smoothed[0] / sm_mag, smoothed[1] / sm_mag
        if   abs(ux) > abs(uy):
            direction = "right" if ux > 0 else "left"
        else:
            # Only "up" is possible (uy < 0 in screen coords)
            if uy >= 0:
                self._cancel_drift()
                return None
            direction = "up"
        # Required alignment: |projection onto axis| must dominate.
        alignment = abs(ux) if direction in ("left", "right") else abs(uy)
        if alignment < self.HOLD_DRIFT_ALIGN_COS:
            self._cancel_drift()
            return None

        # 3) Track how long the user has held this direction.
        if self._drift_direction != direction:
            # Direction changed (or first detection) — start a fresh hold.
            self._drift_direction  = direction
            self._drift_started_at = now_ms
            self._drift_origin     = wrist
        else:
            # Same direction: check that the wrist hasn't drifted away
            # from where it was when the hold started. If it has, the
            # user has moved the hand, not held it steady.
            if self._drift_origin is not None:
                dx = wrist[0] - self._drift_origin[0]
                dy = wrist[1] - self._drift_origin[1]
                if math.hypot(dx, dy) > self.HOLD_DRIFT_BREAK_PX:
                    self._cancel_drift()
                    return None

        held_for_ms = now_ms - self._drift_started_at
        # Publish hold progress for the HUD (0..1 of the trigger window).
        self.drift_hold_progress = min(
            1.0, held_for_ms / self.HOLD_DRIFT_TRIGGER_MS
        )
        if held_for_ms < self.HOLD_DRIFT_TRIGGER_MS:
            return None  # still counting down — don't emit drift yet

        # 4) Compute drift speed with a gentle linear ramp.
        ramp_ms = max(1.0, self.HOLD_DRIFT_RAMP_MS)
        ramp_t  = min(1.0, (held_for_ms - self.HOLD_DRIFT_TRIGGER_MS) / ramp_ms)
        speed   = (
            self.HOLD_DRIFT_START_PX_PER_S
            + (self.HOLD_DRIFT_MAX_PX_PER_S - self.HOLD_DRIFT_START_PX_PER_S) * ramp_t
        )

        # 5) Convert the direction + speed into a per-second (dx, dy) vector.
        if direction == "right":
            dx_per_s, dy_per_s =  speed, 0.0
        elif direction == "left":
            dx_per_s, dy_per_s = -speed, 0.0
        else:  # "up" (the only remaining direction after the gate above)
            dx_per_s, dy_per_s = 0.0, -speed

        self._drift_speed_xy = (dx_per_s, dy_per_s)
        self._drift_last_update_at = now_ms
        return (dx_per_s, dy_per_s)

    def _cancel_drift(self) -> None:
        """Drop any in-progress drift hold (pose changed / hand moved)."""
        self._drift_direction = None
        self._drift_origin    = None
        self._drift_speed_xy  = (0.0, 0.0)
        self.drift_hold_progress = 0.0
        # Note: we deliberately do NOT clear _pointing_vec here, so the
        # next frame's EMA continues smoothly.

    # ------------------------------------------------------------------
    # Smoothing
    # ------------------------------------------------------------------
    def _smoothed_cursor(self) -> Point:
        """
        EMA-smoothed cursor position with a small velocity-based
        predictive lead. The lead makes the on-screen cursor "reach"
        where the hand is going instead of trailing behind it, which
        feels much more responsive without sacrificing smoothness.
        """
        if not self._cursor_history:
            return (0.0, 0.0)
        alpha = 2.0 / (self.SMOOTH_WINDOW + 1)
        ema_x, ema_y = self._cursor_history[0]
        prev_x, prev_y = ema_x, ema_y
        for p in list(self._cursor_history)[1:]:
            prev_x, prev_y = ema_x, ema_y
            ema_x = alpha * p[0] + (1 - alpha) * ema_x
            ema_y = alpha * p[1] + (1 - alpha) * ema_y

        # Predictive lead: extrapolate a fraction of the recent velocity
        # forward by one frame so the cursor arrives at the user's
        # intended target sooner.
        vx = (ema_x - prev_x) * self.CURSOR_PREDICT_LEAD
        vy = (ema_y - prev_y) * self.CURSOR_PREDICT_LEAD
        # Cap the lead so a flick doesn't overshoot wildly
        lead_mag = math.hypot(vx, vy)
        if lead_mag > self.CURSOR_PREDICT_MAX_PX:
            scale = self.CURSOR_PREDICT_MAX_PX / lead_mag
            vx *= scale
            vy *= scale
        return (ema_x + vx, ema_y + vy)

    def _smoothed_drag(self) -> Point:
        if not self._drag_history:
            return (0.0, 0.0)
        alpha = 2.0 / (self.SMOOTH_WINDOW + 1)
        ema_x, ema_y = self._drag_history[0]
        for p in list(self._drag_history)[1:]:
            ema_x = alpha * p[0] + (1 - alpha) * ema_x
            ema_y = alpha * p[1] + (1 - alpha) * ema_y
        return (ema_x, ema_y)

    def _palm_stable(self) -> bool:
        if len(self._palm_history) < self.SMOOTH_WINDOW:
            return False
        xs = [p[0] for p in self._palm_history]
        ys = [p[1] for p in self._palm_history]
        # Quick population-stddev (no numpy dep needed here)
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        var_x = sum((x - mean_x) ** 2 for x in xs) / len(xs)
        var_y = sum((y - mean_y) ** 2 for y in ys) / len(ys)
        std = math.sqrt(var_x + var_y)
        return std < self.ZOOM_STABILITY_PX

    @staticmethod
    def _palm_center(landmarks) -> Point:
        # Average of wrist + the 4 MCP joints — robust palm centroid
        ids = [LM.WRIST, LM.INDEX_MCP, LM.MIDDLE_MCP, LM.RING_MCP, LM.PINKY_MCP]
        xs = [landmarks[i][1] for i in ids]
        ys = [landmarks[i][2] for i in ids]
        return (sum(xs) / len(xs), sum(ys) / len(ys))
