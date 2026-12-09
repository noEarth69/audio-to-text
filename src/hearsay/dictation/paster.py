"""Paste dictated text at the cursor of whatever window has focus.

Saves the clipboard's text, puts the dictation on the clipboard, sends
Ctrl+V, then restores the previous text after a short delay (the target
app reads the clipboard asynchronously, so restoring at once would paste
the old text). Only text is preserved: non-text clipboard content (an
image, files) is replaced by the dictation and not restored.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from typing import Any, Callable

from hearsay.constants import PASTE_RESTORE_DELAY_S

log = logging.getLogger(__name__)


def format_paste_text(text: str | None) -> str:
    """Raw dictation as pasted: stripped, one trailing space; "" if empty."""
    stripped = (text or "").strip()
    return f"{stripped} " if stripped else ""


class Paster:
    """Clipboard-swap paste. Clipboard and key sender are injectable.

    Args:
        clipboard: Object with ``get_text() -> str | None``,
            ``set_text(str) -> bool`` and ``clear() -> bool``.
            Defaults to the Win32 clipboard.
        send_paste: Sends Ctrl+V to the focused window. Defaults to pynput.
        sleep: Delay function (injectable for tests).
        restore_delay_s: Wait between Ctrl+V and restoring the clipboard.
    """

    def __init__(
        self,
        clipboard: Any = None,
        send_paste: Callable[[], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        restore_delay_s: float = PASTE_RESTORE_DELAY_S,
    ) -> None:
        self._clipboard = clipboard or Win32Clipboard()
        self._send_paste = send_paste or send_ctrl_v
        self._sleep = sleep
        self._restore_delay_s = restore_delay_s
        self._lock = threading.Lock()  # one paste (and its restore) at a time

    def paste(self, text: str | None) -> bool:
        """Paste *text* (blocking, including the restore delay).

        Returns True if a paste was sent; empty text pastes nothing.
        """
        payload = format_paste_text(text)
        if not payload:
            return False
        with self._lock:
            previous = self._clipboard.get_text()
            if not self._clipboard.set_text(payload):
                log.error("Could not put dictation on the clipboard; nothing pasted")
                return False
            try:
                self._send_paste()
            finally:
                self._sleep(self._restore_delay_s)
                self._restore(payload, previous)
        return True

    def paste_async(
        self,
        text: str | None,
        on_done: Callable[[], None] | None = None,
        before: Callable[[], None] | None = None,
    ) -> None:
        """Paste on a background thread (never blocks the caller).

        *before* runs on that thread just ahead of the paste, and may block
        (live typing finishing an utterance); it's skipped when there is
        nothing to paste. *on_done* runs once the paste is over (after the
        restore delay, so the target app has had Ctrl+V), whether it pasted,
        failed, or had nothing to paste (then at once, on the caller's
        thread)."""
        def done() -> None:
            if on_done is not None:
                try:
                    on_done()
                except Exception:
                    log.error("Paste completion handler failed", exc_info=True)

        if not format_paste_text(text):
            done()
            return

        def run() -> None:
            try:
                if before is not None:
                    before()
                self.paste(text)
            except Exception:
                log.error("Dictation paste failed", exc_info=True)
            finally:
                done()

        threading.Thread(target=run, daemon=True, name="DictationPaste").start()

    def _restore(self, payload: str, previous: str | None) -> None:
        # If something else replaced the clipboard meanwhile, leave it alone.
        if self._clipboard.get_text() != payload:
            return
        if previous is None:
            self._clipboard.clear()
        else:
            self._clipboard.set_text(previous)


# ── Win32 implementations ───────────────────────────────────────────

_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002
_win32: tuple[Any, Any] | None = None


def _win32_api() -> tuple[Any, Any]:
    """user32/kernel32 with explicit signatures (handles are pointer-sized)."""
    global _win32
    if _win32 is None:
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = wintypes.BOOL
        user32.EmptyClipboard.argtypes = []
        user32.EmptyClipboard.restype = wintypes.BOOL
        user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
        user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
        user32.GetClipboardData.argtypes = [wintypes.UINT]
        user32.GetClipboardData.restype = wintypes.HANDLE
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.SetClipboardData.restype = wintypes.HANDLE
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.restype = wintypes.HGLOBAL
        _win32 = (user32, kernel32)
    return _win32


class Win32Clipboard:
    """Unicode-text clipboard access via ctypes."""

    _OPEN_ATTEMPTS = 10  # another app may hold the clipboard briefly
    _OPEN_RETRY_S = 0.02

    def _open(self) -> bool:
        user32, _ = _win32_api()
        for _ in range(self._OPEN_ATTEMPTS):
            if user32.OpenClipboard(None):
                return True
            time.sleep(self._OPEN_RETRY_S)
        log.warning("Clipboard is busy (held by another application)")
        return False

    def get_text(self) -> str | None:
        user32, kernel32 = _win32_api()
        if not self._open():
            return None
        try:
            if not user32.IsClipboardFormatAvailable(_CF_UNICODETEXT):
                return None
            handle = user32.GetClipboardData(_CF_UNICODETEXT)
            if not handle:
                return None
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return None
            try:
                return ctypes.wstring_at(ptr)
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()

    def set_text(self, text: str) -> bool:
        user32, kernel32 = _win32_api()
        data = text.encode("utf-16-le") + b"\x00\x00"
        handle = kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(data))
        if not handle:
            return False
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            kernel32.GlobalFree(handle)
            return False
        ctypes.memmove(ptr, data, len(data))
        kernel32.GlobalUnlock(handle)
        if not self._open():
            kernel32.GlobalFree(handle)
            return False
        try:
            user32.EmptyClipboard()
            if not user32.SetClipboardData(_CF_UNICODETEXT, handle):
                kernel32.GlobalFree(handle)  # ownership passes only on success
                return False
            return True
        finally:
            user32.CloseClipboard()

    def clear(self) -> bool:
        user32, _ = _win32_api()
        if not self._open():
            return False
        try:
            return bool(user32.EmptyClipboard())
        finally:
            user32.CloseClipboard()


_keyboard_controller: Any = None


def send_ctrl_v() -> None:
    """Send Ctrl+V to the focused window via pynput (left Ctrl, so the
    push-to-talk listener never mistakes it for the default Right Ctrl)."""
    global _keyboard_controller
    from pynput.keyboard import Controller, Key

    if _keyboard_controller is None:
        _keyboard_controller = Controller()
    kb = _keyboard_controller
    with kb.pressed(Key.ctrl_l):
        kb.press("v")
        kb.release("v")
