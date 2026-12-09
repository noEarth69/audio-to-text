"""Live typing: type finished system-audio utterances into the focused window."""

from __future__ import annotations

import collections
import logging
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Callable

from hearsay.constants import AUDIO_SOURCE_SYSTEM
from hearsay.transcription.engine import TranscriptionResult
from hearsay.utils.threading_utils import StoppableThread

log = logging.getLogger(__name__)


def format_live_text(text: str) -> str:
    """One clean line to type: control characters (CR, LF, tab, ...) become
    spaces, whitespace runs collapse, and one trailing space separates it
    from the next utterance. Empty or whitespace-only text gives ""."""
    cleaned = "".join(" " if unicodedata.category(c) == "Cc" else c for c in text)
    words = cleaned.split()
    return " ".join(words) + " " if words else ""


@dataclass
class _Item:
    """One utterance waiting to be typed; its span is in monotonic seconds."""

    text: str
    start: float
    end: float


class LiveTyper(StoppableThread):
    """Types finished system-audio utterances, one at a time, into whichever
    window has focus. Runs for the app's lifetime; idle while nothing is
    offered.

    Pure apart from its injected dependencies, so it unit-tests with fakes:

    Args:
        send_text: Types the text as keystrokes (SendInput in production).
        any_key_held: Whether any keyboard key is physically down. Typing
            waits until none is, so injected text never mixes with the user's
            own keystrokes or shortcuts.
        hearsay_focused: Whether a Hearsay window has focus. An item ready
            while one does is dropped (and logged), never typed later.
        clock: Monotonic time.

    ``offer()`` and ``clear()`` are thread-safe. ``pump()`` is one drain pass
    (the thread's loop calls it; tests call it directly). Logs record text
    lengths only, never the words.
    """

    def __init__(
        self,
        send_text: Callable[[str], None],
        any_key_held: Callable[[], bool],
        hearsay_focused: Callable[[], bool],
        clock: Callable[[], float] = time.monotonic,
        poll_s: float = 0.05,
    ) -> None:
        super().__init__(name="LiveTyper")
        self._send_text = send_text
        self._any_key_held = any_key_held
        self._hearsay_focused = hearsay_focused
        self._clock = clock
        self._poll_s = poll_s
        self._lock = threading.Lock()
        self._queue: collections.deque[_Item] = collections.deque()
        self._wake = threading.Event()

    def offer(self, result: TranscriptionResult, origin: float) -> None:
        """Queue *result* if it is final, not dictated, from system audio, and
        has text. *origin* is the monotonic time its capture's clock started
        (``window_start`` is relative to it)."""
        if result.is_partial or result.dictated or result.source != AUDIO_SOURCE_SYSTEM:
            return
        text = format_live_text(result.text)
        if not text:
            return
        start = origin + result.window_start
        end = start + (result.segments[-1].get("end", 0.0) if result.segments else 0.0)
        with self._lock:
            self._queue.append(_Item(text, start, end))
        self._wake.set()

    def clear(self) -> None:
        """Discard everything queued (live typing switched off). An item
        already being typed finishes."""
        with self._lock:
            dropped = len(self._queue)
            self._queue.clear()
        if dropped:
            log.info("Live typing: cleared %d queued item(s)", dropped)

    def pump(self) -> None:
        """Type queued items in order, as far as possible right now: stops at
        the first item that has to wait (a key is held), leaving it queued."""
        while True:
            with self._lock:
                if not self._queue:
                    return
            if self._any_key_held():
                return
            with self._lock:
                if not self._queue:
                    return  # cleared meanwhile
                item = self._queue.popleft()
            self._type(item)

    def _type(self, item: _Item) -> None:
        if self._hearsay_focused():
            log.info("Live typing: Hearsay has focus; dropped %d characters", len(item.text))
            return
        try:
            self._send_text(item.text)
            log.info("Live typing: typed %d characters", len(item.text))
        except Exception:
            log.error("Live typing: sending %d characters failed", len(item.text), exc_info=True)

    def run(self) -> None:
        while not self.stopped():
            self._wake.wait(timeout=self._poll_s)
            self._wake.clear()
            if self.stopped():
                break
            try:
                self.pump()
            except Exception:
                log.error("Live typing: drain failed", exc_info=True)

    def stop(self) -> None:
        super().stop()
        self._wake.set()
