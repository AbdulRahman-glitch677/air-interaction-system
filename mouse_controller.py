"""
mouse_controller.py
===================
Translates gesture outputs into real OS mouse events.

We isolate `pyautogui` / `pynput` behind a small interface so:
  * the system can be unit-tested without a display server
  * alternative backends (e.g. Linux evdev, native Win32) can be swapped in
"""

from __future__ import annotations

import logging
import math
import time
from typing import Optional, Tuple

try:
    import pyautogui  # type: ignore
    pyautogui.FAILSAFE = False
    # pyautogui sleeps for PAUSE seconds (default 0.1!) after EVERY call,
    # capping the control loop at ~10 Hz and making the cursor feel
    # choppy. Smoothing is handled upstream, so disable the implicit sleep.
    pyautogui.PAUSE = 0.0
    _HAVE_PYAUTOGUI = True
except Exception:  # pragma: no cover - exercised only when pyautogui is missing
    pyautogui = None  # type: ignore
    _HAVE_PYAUTOGUI = False


log = logging.getLogger("air_mouse")


class MouseController:
    """
    Maps the gesture detector's outputs to mouse events.

    The class is stateless apart from the current drag state — the gesture
    detector is responsible for edge-triggering and debouncing.
    """

    # The camera frame is mapped onto the full screen, with a small inset
    # so the hand has to move slightly into the frame before the cursor
    # reaches the screen edge (avoids jittery edge behavior).
    FRAME_INSET = 0.10

    def __init__(self, frame_size: Tuple[int, int], screen_size: Optional[Tuple[int, int]] = None):
        self.frame_w, self.frame_h = frame_size
        if screen_size is None and _HAVE_PYAUTOGUI:
            screen_size = pyautogui.size()
        self.screen_w, self.screen_h = screen_size or (self.frame_w, self.frame_h)
        self._is_dragging = False

    # ------------------------------------------------------------------
    def move_cursor(self, x: float, y: float) -> None:
        """Map a palm/index-finger point in the camera frame to screen coords."""
        sx = self._map(x, 0, self.frame_w, 0, self.screen_w, self.FRAME_INSET)
        sy = self._map(y, 0, self.frame_h, 0, self.screen_h, self.FRAME_INSET)
        if _HAVE_PYAUTOGUI:
            try:
                # duration=0: any nonzero duration makes pyautogui sleep
                # inside the call, blocking the camera loop. Smoothing is
                # handled by the One Euro filter in the gesture detector.
                pyautogui.moveTo(sx, sy, duration=0)
            except Exception as e:
                log.debug("moveTo failed: %s", e)

    # ------------------------------------------------------------------
    def move_relative(self, dx: int, dy: int) -> None:
        """
        Move the OS cursor by (dx, dy) pixels relative to its current
        position. Used by the hold-to-drift auto-cursor.
        """
        if dx == 0 and dy == 0:
            return
        if _HAVE_PYAUTOGUI:
            try:
                pyautogui.moveRel(dx, dy, duration=0)
            except Exception as e:
                log.debug("moveRel failed: %s", e)

    # ------------------------------------------------------------------
    def click(self) -> None:
        if _HAVE_PYAUTOGUI:
            try:
                pyautogui.click()
            except Exception as e:
                log.debug("click failed: %s", e)

    def right_click(self) -> None:
        if _HAVE_PYAUTOGUI:
            try:
                pyautogui.click(button="right")
            except Exception as e:
                log.debug("right_click failed: %s", e)

    def double_click(self) -> None:
        if _HAVE_PYAUTOGUI:
            try:
                pyautogui.doubleClick()
            except Exception as e:
                log.debug("double_click failed: %s", e)

    def scroll(self, direction: str) -> None:
        if _HAVE_PYAUTOGUI:
            try:
                pyautogui.scroll(3 if direction == "up" else -3)
            except Exception as e:
                log.debug("scroll failed: %s", e)

    # ------------------------------------------------------------------
    def begin_drag(self) -> None:
        if not self._is_dragging and _HAVE_PYAUTOGUI:
            try:
                pyautogui.mouseDown()
            except Exception as e:
                log.debug("mouseDown failed: %s", e)
        self._is_dragging = True

    def end_drag(self) -> None:
        if self._is_dragging and _HAVE_PYAUTOGUI:
            try:
                pyautogui.mouseUp()
            except Exception as e:
                log.debug("mouseUp failed: %s", e)
        self._is_dragging = False

    def update_drag(self, x: float, y: float) -> None:
        """Move the cursor (and thus the drag target) to x,y in camera coords."""
        self.move_cursor(x, y)

    # ------------------------------------------------------------------
    def zoom(self, delta_norm: float) -> None:
        """
        Apply a normalized zoom delta ([-1, 1] range) to the OS.
        On most platforms this maps to Ctrl+scroll for screen magnifiers
        or pinch-zoom inside apps. We use pyautogui.scroll which sends
        wheel events.
        """
        if not _HAVE_PYAUTOGUI:
            return
        # Positive delta = fingers spread = zoom in. We send key combos
        # that most apps interpret as zoom in/out.
        try:
            if delta_norm > 0.05:
                pyautogui.hotkey("ctrl", "+")
            elif delta_norm < -0.05:
                pyautogui.hotkey("ctrl", "-")
        except Exception as e:
            log.debug("zoom hotkey failed: %s", e)

    # ------------------------------------------------------------------
    def swipe(self, direction: str) -> None:
        """
        Trigger OS-level navigation. We map:
            left  -> Alt+Left  (browser back, slideshow prev, etc.)
            right -> Alt+Right (browser forward, slideshow next, etc.)
        """
        if not _HAVE_PYAUTOGUI:
            return
        try:
            if direction == "left":
                pyautogui.hotkey("alt", "left")
            else:
                pyautogui.hotkey("alt", "right")
        except Exception as e:
            log.debug("swipe hotkey failed: %s", e)

    # ------------------------------------------------------------------
    def toggle_pause(self) -> None:
        """
        Toggle play/pause in the foreground app. This is best-effort:
        we send the spacebar which most video apps treat as play/pause.
        """
        if not _HAVE_PYAUTOGUI:
            return
        try:
            pyautogui.press("space")
        except Exception as e:
            log.debug("pause hotkey failed: %s", e)

    # ------------------------------------------------------------------
    @staticmethod
    def _map(value: float, in_lo: float, in_hi: float,
             out_lo: float, out_hi: float, inset: float = 0.0) -> float:
        if in_hi == in_lo:
            return out_lo
        # Apply inset so we don't read from the dead border
        in_lo += inset * (in_hi - in_lo)
        in_hi -= inset * (in_hi - in_lo)
        clamped = max(in_lo, min(in_hi, value))
        t = (clamped - in_lo) / (in_hi - in_lo)
        return out_lo + t * (out_hi - out_lo)

    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        """Release any held mouse buttons. Call on program exit."""
        if self._is_dragging:
            self.end_drag()
