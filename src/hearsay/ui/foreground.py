"""Win32 foreground-window helpers for Tk toplevels."""

from __future__ import annotations

import ctypes
import logging
from typing import Any

log = logging.getLogger(__name__)


def _frame_hwnd(window: Any) -> int:
    """Handle of the window manager frame around a Tk toplevel."""
    return int(window.wm_frame(), 16)


def is_foreground(window: Any) -> bool:
    """True if *window* is the active (foreground) window. True when unsure,
    so callers never act on a failed check."""
    try:
        return ctypes.windll.user32.GetForegroundWindow() == _frame_hwnd(window)
    except Exception:
        log.debug("Foreground check failed", exc_info=True)
        return True


def bring_to_front(window: Any) -> None:
    """Raise *window* above other apps' windows and focus it.

    Windows refuses SetForegroundWindow to a background process, so a global
    hotkey would only flash the taskbar; briefly making the window topmost
    puts it in front anyway.
    """
    window.deiconify()
    window.lift()
    try:
        window.attributes("-topmost", True)
        window.after(50, lambda: window.attributes("-topmost", False))
        ctypes.windll.user32.SetForegroundWindow(_frame_hwnd(window))
    except Exception:
        log.debug("Could not bring the window to the front", exc_info=True)
    window.focus_force()
