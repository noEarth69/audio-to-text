"""Win32 keyboard output for live typing (ctypes only, no extra dependencies).

The three production dependencies of ``LiveTyper``:

- ``send_text``: types text with Unicode ``SendInput`` — never the clipboard,
  never a Return key.
- ``any_key_held``: whether any keyboard key is physically down.
- ``hearsay_focused``: whether the foreground window belongs to this process.

Injected input is flagged by Windows, and the hotkey listener ignores it, so
typed text can't trigger Hearsay's hotkeys or push-to-talk. Windows silently
blocks injected input into elevated (administrator) windows.
"""

from __future__ import annotations

import ctypes
import logging
import os
from ctypes import wintypes

log = logging.getLogger(__name__)

_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004

# Keyboard virtual-key codes: Backspace (0x08) to OEM Clear (0xFE). Below
# 0x08 are the mouse buttons and Cancel, which aren't "keys being typed".
_VK_FIRST, _VK_LAST = 0x08, 0xFE

_ULONG_PTR = ctypes.c_size_t


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", _ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    # The mouse member is the largest: it sets sizeof(INPUT) to what SendInput expects.
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


_user32 = None


def _api():
    global _user32
    if _user32 is None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
        user32.SendInput.restype = wintypes.UINT
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        user32.GetForegroundWindow.argtypes = []
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        _user32 = user32
    return _user32


def utf16_units(text: str) -> list[int]:
    """The UTF-16 code units of *text* (a non-BMP character is a surrogate pair)."""
    data = text.encode("utf-16-le")
    return [int.from_bytes(data[i:i + 2], "little") for i in range(0, len(data), 2)]


def send_text(text: str) -> None:
    """Type *text* into the focused window as one ``SendInput`` batch: a
    key-down/key-up pair per UTF-16 code unit. Control characters are
    skipped, so it can never press Return, Tab, or Escape."""
    units = [u for u in utf16_units(text) if u >= 0x20 and not 0x7F <= u < 0xA0]
    if not units:
        return
    inputs = (_INPUT * (2 * len(units)))()
    for i, unit in enumerate(units):
        for j, flags in enumerate((_KEYEVENTF_UNICODE, _KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP)):
            event = inputs[2 * i + j]
            event.type = _INPUT_KEYBOARD
            event.u.ki = _KEYBDINPUT(0, unit, flags, 0, 0)
    sent = _api().SendInput(len(inputs), inputs, ctypes.sizeof(_INPUT))
    if sent != len(inputs):
        # Blocked by an elevated foreground window (UIPI) or another input
        # blocker; Windows gives no other signal.
        log.warning("Live typing: SendInput accepted %d of %d events (error %d)",
                    sent, len(inputs), ctypes.get_last_error())


def any_key_held() -> bool:
    """True while any keyboard key is physically down. True when unsure, so
    typing waits rather than mixing with the user's keystrokes."""
    try:
        state = _api().GetAsyncKeyState
        return any(state(vk) & 0x8000 for vk in range(_VK_FIRST, _VK_LAST + 1))
    except Exception:
        log.debug("Key-held sweep failed", exc_info=True)
        return True


def hearsay_focused() -> bool:
    """True if the foreground window belongs to this process (any Hearsay
    window). False when no window has focus; True if the check itself
    fails, so text is never typed into our own fields."""
    try:
        api = _api()
        hwnd = api.GetForegroundWindow()
        if not hwnd:
            return False
        pid = wintypes.DWORD()
        api.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return pid.value == os.getpid()
    except Exception:
        log.debug("Foreground-process check failed", exc_info=True)
        return True
