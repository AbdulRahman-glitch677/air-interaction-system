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
    TWO_FINGER_CURSOR = "TWO_FINGER_CURSOR"
    LEFT_CLICK = "LEFT_CLICK"
    RIGHT_CLICK = "RIGHT_CLICK"
    DOUBLE_CLICK = "DOUBLE_CLICK"
    SCROLL = "SCROLL"
    FIST_DRAG = "FIST_DRAG"
    PINKY_NAV = "PINKY_NAV"


class GestureState(str, Enum):
    IDLE = "IDLE"
    CURSOR_ACTIVE = "CURSOR_ACTIVE"
    CLICKING = "CLICKING"
    DRAGGING = "DRAGGING"
    NAVIGATING = "NAVIGATING"
    SCROLLING = "SCROLLING"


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
    # Cursor payload
    cursor_xy: Optional[Tuple[float, float]] = None
    swipe_direction: Optional[str] = None  # "left" or "right"
    # Click / drag flags
    click_triggered: bool = False
    right_click_triggered: bool = False
    double_click_triggered: bool = False
    drag_active: bool = False
    drag_xy: Optional[Tuple[float, float]] = None
    # Scroll payload
    scroll_direction: Optional[str] = None  # "up" or "down"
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
    DOUBLE_CLICK_PIXELS = 30.0   # index+middle tip distance to trigger double click
    DEBOUNCE_CLICK_MS = 200
    DEBOUNCE_SCROLL_MS = 80      # ms between scroll ticks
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
    SWIPE_DEBOUNCE_MS = 700.0

    def __init__(self) -> None:
        # FSM bookkeeping
        self._state: GestureState = GestureState.IDLE
        self._state_entered_at: float = 0.0

        # Click / scroll debounce
        self._last_click_at: float = 0.0
        self._last_right_click_at: float = 0.0
        self._last_double_click_at: float = 0.0
        self._last_scroll_at: float = 0.0

        # Cursor smoothing (EMA over the last SMOOTH_WINDOW samples)
        self._cursor_history: deque[Point] = deque(maxlen=self.SMOOTH_WINDOW)

        # Drag bookkeeping
        self._drag_history: deque[Point] = deque(maxlen=self.SMOOTH_WINDOW)

        self._last_swipe_at: float = 0.0

        # One Euro filters for the cursor: adaptive smoothing that is
        # heavy at low speed (kills jitter) and light at high speed
        # (no perceptible lag).
        self._cursor_filter_x = _OneEuroFilter()
        self._cursor_filter_y = _OneEuroFilter()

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
        self._drag_history.clear()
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
            GestureType.DOUBLE_CLICK:      self._classify_double_click(landmarks),
            GestureType.TWO_FINGER_CURSOR: self._classify_two_finger_cursor(landmarks),
            GestureType.LEFT_CLICK:        self._classify_left_click(landmarks),
            GestureType.RIGHT_CLICK:       self._classify_right_click(landmarks),
            GestureType.SCROLL:            self._classify_scroll(landmarks),
            GestureType.FIST_DRAG:         self._classify_fist(landmarks),
            GestureType.PINKY_NAV:         self._classify_pinky_nav(landmarks),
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
    def _classify_two_finger_cursor(self, landmarks) -> float:
        # Both index AND middle extended, others closed — cursor gesture
        index_ext  = _finger_extended(landmarks, LM.INDEX_TIP,  LM.INDEX_MCP)
        middle_ext = _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP)
        ring_ext   = _finger_extended(landmarks, LM.RING_TIP,   LM.RING_MCP)
        pinky_ext  = _finger_extended(landmarks, LM.PINKY_TIP,  LM.PINKY_MCP)
        if index_ext and middle_ext and not ring_ext and not pinky_ext:
            return 1.0
        return 0.0

    def _classify_left_click(self, landmarks) -> float:
        # Index finger DOWN, middle finger UP
        index_ext  = _finger_extended(landmarks, LM.INDEX_TIP,  LM.INDEX_MCP)
        middle_ext = _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP)
        ring_ext   = _finger_extended(landmarks, LM.RING_TIP,   LM.RING_MCP)
        pinky_ext  = _finger_extended(landmarks, LM.PINKY_TIP,  LM.PINKY_MCP)
        if not index_ext and middle_ext and not ring_ext and not pinky_ext:
            return 1.0
        return 0.0

    def _classify_right_click(self, landmarks) -> float:
        # Middle finger DOWN, index finger UP
        index_ext  = _finger_extended(landmarks, LM.INDEX_TIP,  LM.INDEX_MCP)
        middle_ext = _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP)
        ring_ext   = _finger_extended(landmarks, LM.RING_TIP,   LM.RING_MCP)
        pinky_ext  = _finger_extended(landmarks, LM.PINKY_TIP,  LM.PINKY_MCP)
        if index_ext and not middle_ext and not ring_ext and not pinky_ext:
            return 1.0
        return 0.0

    def _classify_double_click(self, landmarks) -> float:
        # Index and middle tips touching, ring + pinky closed, thumb anything
        ring_ext  = _finger_extended(landmarks, LM.RING_TIP,  LM.RING_MCP)
        pinky_ext = _finger_extended(landmarks, LM.PINKY_TIP, LM.PINKY_MCP)
        if ring_ext or pinky_ext:
            return 0.0
        index_tip  = _to_xy(landmarks[LM.INDEX_TIP])
        middle_tip = _to_xy(landmarks[LM.MIDDLE_TIP])
        d = _dist(index_tip, middle_tip)
        if d < self.DOUBLE_CLICK_PIXELS:
            return 1.0  # always beat fist/scroll
        return 0.0

    def _classify_scroll(self, landmarks) -> float:
        # Four fingers closed + thumb extended — thumb up=scroll up, thumb down=scroll down
        index_ext  = _finger_extended(landmarks, LM.INDEX_TIP,  LM.INDEX_MCP)
        middle_ext = _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP)
        ring_ext   = _finger_extended(landmarks, LM.RING_TIP,   LM.RING_MCP)
        pinky_ext  = _finger_extended(landmarks, LM.PINKY_TIP,  LM.PINKY_MCP)
        thumb_ext  = _thumb_extended(landmarks)
        if not index_ext and not middle_ext and not ring_ext and not pinky_ext and thumb_ext:
            return 1.0
        return 0.0

    def _classify_fist(self, landmarks) -> float:
        # All five fingers closed including thumb — drag gesture
        index_ext  = _finger_extended(landmarks, LM.INDEX_TIP,  LM.INDEX_MCP)
        middle_ext = _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP)
        ring_ext   = _finger_extended(landmarks, LM.RING_TIP,   LM.RING_MCP)
        pinky_ext  = _finger_extended(landmarks, LM.PINKY_TIP,  LM.PINKY_MCP)
        thumb_ext  = _thumb_extended(landmarks)
        if not index_ext and not middle_ext and not ring_ext and not pinky_ext and not thumb_ext:
            return 1.0
        return 0.0

    def _classify_pinky_nav(self, landmarks) -> float:
        # Only pinky extended, all other fingers closed
        index_ext  = _finger_extended(landmarks, LM.INDEX_TIP,  LM.INDEX_MCP)
        middle_ext = _finger_extended(landmarks, LM.MIDDLE_TIP, LM.MIDDLE_MCP)
        ring_ext   = _finger_extended(landmarks, LM.RING_TIP,   LM.RING_MCP)
        pinky_ext  = _finger_extended(landmarks, LM.PINKY_TIP,  LM.PINKY_MCP)
        thumb_ext  = _thumb_extended(landmarks)
        if pinky_ext and not index_ext and not middle_ext and not ring_ext and not thumb_ext:
            return 1.0
        return 0.0

    # ------------------------------------------------------------------
    # FSM helpers
    # ------------------------------------------------------------------
    def _desired_state(self, best_type: GestureType) -> GestureState:
        mapping = {
            GestureType.TWO_FINGER_CURSOR: GestureState.CURSOR_ACTIVE,
            GestureType.LEFT_CLICK:        GestureState.CLICKING,
            GestureType.RIGHT_CLICK:       GestureState.CLICKING,
            GestureType.DOUBLE_CLICK:      GestureState.CLICKING,
            GestureType.SCROLL:            GestureState.SCROLLING,
            GestureType.FIST_DRAG:         GestureState.DRAGGING,
            GestureType.PINKY_NAV:         GestureState.NAVIGATING,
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

        palm = self._palm_center(landmarks)

        if self._state == GestureState.CURSOR_ACTIVE:
            # Cursor position = midpoint of index and middle fingertips
            index_tip  = _to_xy(landmarks[LM.INDEX_TIP])
            middle_tip = _to_xy(landmarks[LM.MIDDLE_TIP])
            midpoint   = ((index_tip[0] + middle_tip[0]) / 2.0,
                          (index_tip[1] + middle_tip[1]) / 2.0)
            self._cursor_history.append(midpoint)
            t_s = now_ms / 1000.0
            result.cursor_xy = (
                self._cursor_filter_x(midpoint[0], t_s),
                self._cursor_filter_y(midpoint[1], t_s),
            )
        elif self._state == GestureState.CLICKING:
            if best_type == GestureType.LEFT_CLICK:
                if (now_ms - self._last_click_at) >= self.DEBOUNCE_CLICK_MS:
                    result.click_triggered = True
                    self._last_click_at = now_ms
            elif best_type == GestureType.RIGHT_CLICK:
                if (now_ms - self._last_right_click_at) >= self.DEBOUNCE_CLICK_MS:
                    result.right_click_triggered = True
                    self._last_right_click_at = now_ms
            elif best_type == GestureType.DOUBLE_CLICK:
                if (now_ms - self._last_double_click_at) >= self.DEBOUNCE_CLICK_MS * 3:
                    result.double_click_triggered = True
                    self._last_double_click_at = now_ms

        elif self._state == GestureState.DRAGGING:
            self._drag_history.append(palm)
            result.drag_active = True
            result.drag_xy = self._smoothed_drag()

        elif self._state == GestureState.SCROLLING:
            if (now_ms - self._last_scroll_at) >= self.DEBOUNCE_SCROLL_MS:
                thumb_tip = _to_xy(landmarks[LM.THUMB_TIP])
                wrist     = _to_xy(landmarks[LM.WRIST])
                # Thumb above wrist = scroll up, thumb below wrist = scroll down
                result.scroll_direction = "up" if thumb_tip[1] < wrist[1] else "down"
                self._last_scroll_at = now_ms

        elif self._state == GestureState.NAVIGATING:
            if (now_ms - self._last_swipe_at) >= self.SWIPE_DEBOUNCE_MS:
                pinky_tip = _to_xy(landmarks[LM.PINKY_TIP])
                wrist     = _to_xy(landmarks[LM.WRIST])
                # Pinky tip left of wrist = Alt+Left, right of wrist = Alt+Right
                result.swipe_direction = "left" if pinky_tip[0] < wrist[0] else "right"
                self._last_swipe_at = now_ms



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

    @staticmethod
    def _palm_center(landmarks) -> Point:
        # Average of wrist + the 4 MCP joints — robust palm centroid
        ids = [LM.WRIST, LM.INDEX_MCP, LM.MIDDLE_MCP, LM.RING_MCP, LM.PINKY_MCP]
        xs = [landmarks[i][1] for i in ids]
        ys = [landmarks[i][2] for i in ids]
        return (sum(xs) / len(xs), sum(ys) / len(ys))
