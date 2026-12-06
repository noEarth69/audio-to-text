"""Keep Hearsay to one running copy per Windows session.

A named mutex marks the running copy. A second launch finds the mutex taken,
sets a named event to ask the running copy to show its window, and exits.
Two copies would each own a mic stream, a Whisper model and the push-to-talk
hotkey, so one key press would paste the dictation twice.
"""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
from ctypes import wintypes
from typing import Callable

log = logging.getLogger(__name__)

# Also named in installer.iss (AppMutex), so Setup asks to close the app first.
INSTANCE_NAME = "HearsaySingleInstance"

_ERROR_ALREADY_EXISTS = 183
_WAIT_OBJECT_0 = 0
_POLL_MS = 500

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
_kernel32.CreateMutexW.restype = wintypes.HANDLE
_kernel32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
_kernel32.CreateEventW.restype = wintypes.HANDLE
_kernel32.SetEvent.argtypes = [wintypes.HANDLE]
_kernel32.SetEvent.restype = wintypes.BOOL
_kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
_kernel32.WaitForSingleObject.restype = wintypes.DWORD
_kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel32.CloseHandle.restype = wintypes.BOOL


def instance_name(frozen: bool | None = None) -> str:
    """Lock name: the installed app and a from-source run use different ones.

    A run from source is a developer test instance; it must be able to start
    while the installed app is recording a real meeting.
    """
    if frozen is None:
        frozen = bool(getattr(sys, "frozen", False))
    return INSTANCE_NAME if frozen else INSTANCE_NAME + "-dev"


class SingleInstance:
    """Named-mutex lock plus a "show your window" signal."""

    def __init__(self, name: str | None = None) -> None:
        self._name = name or instance_name()
        self._mutex: int | None = None
        self._event: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def acquire(self) -> bool:
        """Take the lock. False means another copy is already running."""
        handle = _kernel32.CreateMutexW(None, False, self._name)
        error = ctypes.get_last_error()
        if not handle:
            # Can't tell either way; running beats refusing to start.
            log.warning("Single-instance check failed (error %d); starting anyway", error)
            return True
        if error == _ERROR_ALREADY_EXISTS:
            _kernel32.CloseHandle(handle)
            return False
        self._mutex = handle
        return True

    def notify_existing(self) -> None:
        """Ask the running copy to show its window."""
        event = self._open_event()
        if event:
            _kernel32.SetEvent(event)
            _kernel32.CloseHandle(event)

    def listen(self, on_activate: Callable[[], None]) -> None:
        """Call *on_activate* (on a background thread) each time another launch signals."""
        event = self._open_event()
        if not event:
            log.warning("Could not create the show-window event; relaunching won't raise the window")
            return
        self._event = event

        def run() -> None:
            while not self._stop.is_set():
                if _kernel32.WaitForSingleObject(event, _POLL_MS) == _WAIT_OBJECT_0:
                    if self._stop.is_set():
                        break
                    try:
                        on_activate()
                    except Exception:
                        log.exception("Show-window request failed")

        self._thread = threading.Thread(target=run, daemon=True, name="SingleInstance")
        self._thread.start()

    def release(self) -> None:
        """Stop listening and give up the lock."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        for attr in ("_event", "_mutex"):
            handle = getattr(self, attr)
            if handle:
                _kernel32.CloseHandle(handle)
                setattr(self, attr, None)

    def _open_event(self) -> int | None:
        # Auto-reset: one SetEvent wakes the listener once.
        return _kernel32.CreateEventW(None, False, False, self._name + "-show")
