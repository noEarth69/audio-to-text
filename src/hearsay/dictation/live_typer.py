"""Live typing: type finished system-audio utterances into the focused window."""

from __future__ import annotations

import collections
import logging
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, NamedTuple

from hearsay.constants import AUDIO_SOURCE_SYSTEM
from hearsay.transcription.engine import TranscriptionResult
from hearsay.utils.threading_utils import StoppableThread

if TYPE_CHECKING:
    from hearsay.dictation.push_to_talk import Dictation

log = logging.getLogger(__name__)

# How long a finished push-to-talk hold still filters late results (s).
HOLD_MEMORY_S = 60.0
# Longest typing waits, after a release, for the dictation's transcription (s).
# Only a safety net: the worker reports every dictation (also a failed or
# dropped one) and runs it ahead of other jobs, but a long hold on a CPU can
# take minutes.
TRANSCRIBE_WAIT_S = 300.0
# Longest a dictation's paste waits for a part-typed utterance to finish (s).
STARTED_FINISH_WAIT_S = 10.0
# Longest typing waits, once the dictation is transcribed, for its paste (s):
# the paste's own wait for a started utterance, plus time to paste.
PASTE_WAIT_S = STARTED_FINISH_WAIT_S + 10.0
# Most early paste reports kept. Each is normally consumed at once; the cap
# bounds odd ones (a repeat, or one arriving after the paste wait gave up).
_PASTED_EARLY_MAX = 8


def format_live_text(text: str) -> str:
    """One clean line to type: control characters (CR, LF, tab, ...) become
    spaces, whitespace runs collapse, and one trailing space separates it
    from the next utterance. Empty or whitespace-only text gives ""."""
    cleaned = "".join(" " if unicodedata.category(c) == "Cc" else c for c in text)
    words = cleaned.split()
    return " ".join(words) + " " if words else ""


@dataclass
class _QueuedUtterance:
    """One utterance waiting to be typed; its span is in monotonic seconds.
    ``started`` is set (under the lock) as its first character is claimed;
    from then on it is typed to the end. ``typed`` counts the characters
    already sent (only the typing thread uses it)."""

    text: str
    start: float
    end: float
    started: bool = False
    typed: int = 0


def _remove(dictations: list[Dictation], dictation: Dictation) -> bool:
    """Remove *dictation* (by identity) from *dictations*; True if it was there."""
    for i, d in enumerate(dictations):
        if d is dictation:
            del dictations[i]
            return True
    return False


@dataclass
class _PendingPaste:
    """A submitted dictation typing waits for, and when it stops waiting."""

    dictation: Dictation
    deadline: float


class _Hold(NamedTuple):
    """A finished push-to-talk hold, in monotonic seconds."""

    start: float
    end: float


class LiveTyper(StoppableThread):
    """Types finished system-audio utterances, in start-time order, into
    whichever window has focus. Runs for the app's lifetime; idle while
    nothing is offered. A result offered after a newer one has started
    typing is still typed, after it: typed text can't be reordered.

    Text goes out one character at a time, ``char_gap_s`` apart: many apps
    (Windows 11 Notepad among them) drop or blank characters when a whole
    utterance arrives as one input burst. The gates are checked before every
    character, so a key press pauses typing mid-utterance.

    Finish what's started: once an utterance's first character is typed, it
    is typed to the end, so no fragment without its trailing space is ever
    left in the target window. Every drop below (switching off, Hearsay
    focus, push-to-talk) skips only utterances that haven't started. The one
    exception is ``stop()`` (Hearsay quitting), which ends typing at once.

    Pure apart from its injected dependencies, so it unit-tests with fakes:

    Args:
        send_text: Types the text as keystrokes (SendInput in production).
        any_key_held: Whether any keyboard key is physically down. Typing
            waits until none is, so injected text never mixes with the user's
            own keystrokes or shortcuts.
        hearsay_focused: Whether a Hearsay window has focus. While one does,
            nothing is typed: queued utterances not yet started are dropped
            (and logged), never typed later, and a started one pauses until
            focus moves to another window.
        clock: Monotonic time.

    Push-to-talk wins: ``dictation_started()`` / ``dictation_finished()``
    (from the dictation controller's capture callbacks) mark a hold, and any
    system utterance not yet started whose span overlaps it is dropped, even
    one only partly inside. Speech that ended before the press is still
    typed. This filters what is typed; capture never stops. With nothing
    offered they only record the hold. After a submitted dictation, typing
    also waits for ``dictation_pasted()``, so text queued meanwhile follows
    the paste instead of splitting it. The wait follows the dictation: at
    most ``TRANSCRIBE_WAIT_S`` for its transcription, then, from
    ``dictation_transcribed()``, at most ``PASTE_WAIT_S`` for the paste. A
    started utterance is exempt: it finishes once the keys are up, and the
    paste waits for it via ``wait_for_started_to_finish()`` (at most
    ``STARTED_FINISH_WAIT_S``).

    ``offer()``, ``clear()``, ``wait_for_started_to_finish()`` and the
    dictation calls are thread-safe. ``pump()`` is one step (the thread's loop calls it; tests call it
    directly). Logs record text lengths only, never the words.
    """

    def __init__(
        self,
        send_text: Callable[[str], None],
        any_key_held: Callable[[], bool],
        hearsay_focused: Callable[[], bool],
        clock: Callable[[], float] = time.monotonic,
        poll_s: float = 0.05,
        char_gap_s: float = 0.02,
    ) -> None:
        super().__init__(name="LiveTyper")
        self._send_text = send_text
        self._any_key_held = any_key_held
        self._hearsay_focused = hearsay_focused
        self._clock = clock
        self._poll_s = poll_s
        self._char_gap_s = char_gap_s
        self._lock = threading.Lock()
        # Notified when the head item leaves the queue (wait_for_started_to_finish).
        self._head_done = threading.Condition(self._lock)
        self._queue: collections.deque[_QueuedUtterance] = collections.deque()
        self._wake = threading.Event()
        # Push-to-talk: the pending press's start, and finished holds, kept
        # HOLD_MEMORY_S past their end.
        self._pending_start: float | None = None
        self._holds: list[_Hold] = []
        # Submitted dictations not yet pasted (each with when typing stops
        # waiting for it), and ones pasted before their dictation_finished()
        # (the worker can win that race). Matched by identity.
        self._unpasted: list[_PendingPaste] = []
        self._pasted_early: list[Dictation] = []

    def dictation_started(self, started_at: float) -> None:
        """A push-to-talk capture began at monotonic time *started_at*
        (pre-roll included). Until it finishes, an item whose span ends at or
        after it is held back, and so is everything queued behind it."""
        with self._lock:
            self._pending_start = started_at

    def dictation_finished(self, dictation: Dictation | None) -> None:
        """The push-to-talk capture ended: drop every queued item not yet
        started whose span overlaps the hold and release the rest. The hold
        is the dictation's ``started``..``ended``, or press time to now for
        None (a tap, cancel or empty capture). It is remembered for ``HOLD_MEMORY_S`` so a result
        still being transcribed is dropped when offered. Without a press
        seen and with None, nothing happens.

        A submitted *dictation* also pauses typing until
        ``dictation_pasted(dictation)``, so typed text never lands in the
        middle of the paste. The wait is at most ``TRANSCRIBE_WAIT_S``, or
        ``PASTE_WAIT_S`` if the dictation is already transcribed (its text
        is set: the worker can win that race)."""
        with self._lock:
            start, self._pending_start = self._pending_start, None
            if dictation is not None:
                start, end = dictation.started, dictation.ended
                if not _remove(self._pasted_early, dictation):
                    wait = TRANSCRIBE_WAIT_S if dictation.text is None else PASTE_WAIT_S
                    self._unpasted.append(_PendingPaste(dictation, self._clock() + wait))
            elif start is None:
                return
            else:
                end = self._clock()
            self._forget_old_holds()
            self._holds.append(_Hold(start, end))
            dropped = self._drop_unstarted_where(self._overlaps_hold)
        if dropped:
            log.info("Live typing: dropped %d item(s) overlapping push-to-talk", dropped)
        self._wake.set()

    def dictation_transcribed(self, dictation: Dictation) -> None:
        """*dictation*'s transcription finished and its paste is about to
        start: typing now waits at most ``PASTE_WAIT_S`` more for it. Before
        its ``dictation_finished()`` this does nothing; that call sees the
        text instead."""
        with self._lock:
            for pending in self._unpasted:
                if pending.dictation is dictation:
                    pending.deadline = self._clock() + PASTE_WAIT_S

    def dictation_pasted(self, dictation: Dictation) -> None:
        """*dictation* was pasted, or turned out to have nothing to paste:
        once every submitted one has, typing resumes. Reporting it again
        does nothing."""
        with self._lock:
            kept = [p for p in self._unpasted if p.dictation is not dictation]
            if len(kept) == len(self._unpasted):
                if not any(d is dictation for d in self._pasted_early):
                    self._pasted_early.append(dictation)
                    del self._pasted_early[:-_PASTED_EARLY_MAX]
            self._unpasted = kept
        self._wake.set()

    def _waiting_for_paste(self) -> bool:
        """Whether a submitted dictation's paste is still due. Gives up on
        one (logged) once its deadline passes. Call with the lock held."""
        now = self._clock()
        for pending in self._unpasted:
            if now >= pending.deadline:
                stage = "transcription" if pending.dictation.text is None else "paste"
                log.warning("Live typing: dictation %s not reported in time; typing resumes",
                            stage)
        self._unpasted = [p for p in self._unpasted if now < p.deadline]
        return bool(self._unpasted)

    def _forget_old_holds(self) -> None:
        """Drop holds that ended over HOLD_MEMORY_S ago. Call with the lock held."""
        cutoff = self._clock() - HOLD_MEMORY_S
        self._holds = [hold for hold in self._holds if hold.end >= cutoff]

    def _overlaps_hold(self, item: _QueuedUtterance) -> bool:
        """Whether *item*'s span overlaps a remembered hold. Call with the
        lock held."""
        return any(item.start <= hold.end and item.end >= hold.start for hold in self._holds)

    def offer(self, result: TranscriptionResult, origin: float) -> None:
        """Queue *result* if it is final, not dictated, from system audio, has
        text, and doesn't overlap a recent push-to-talk hold. *origin* is the
        monotonic time its capture's clock started (``window_start`` is
        relative to it)."""
        if result.is_partial or result.dictated or result.source != AUDIO_SOURCE_SYSTEM:
            return
        text = format_live_text(result.text)
        if not text:
            return
        start = origin + result.window_start
        end = start + (result.segments[-1].get("end", 0.0) if result.segments else 0.0)
        item = _QueuedUtterance(text, start, end)
        with self._lock:
            self._forget_old_holds()
            if self._overlaps_hold(item):
                log.info("Live typing: dropped %d characters overlapping push-to-talk",
                         len(text))
                return
            self._insert_by_start(item)
        self._wake.set()

    def _insert_by_start(self, item: _QueuedUtterance) -> None:
        """Queue *item* in start-time order (ties keep arrival order), but
        never ahead of a started item. A System session's last results are
        offered only once its teardown drains, so newer speech from the
        standalone capture can arrive first. Call with the lock held."""
        index = len(self._queue)
        while (index > 0 and not self._queue[index - 1].started
               and self._queue[index - 1].start > item.start):
            index -= 1
        self._queue.insert(index, item)

    def clear(self) -> None:
        """Discard everything queued (live typing switched off), except an
        utterance already being typed: that one finishes, then typing stops."""
        with self._lock:
            dropped = self._drop_unstarted_where(lambda item: True)
        if dropped:
            log.info("Live typing: cleared %d queued item(s)", dropped)

    def pump(self) -> bool:
        """Type the next character if it may go now. True if there may be
        more to type straight away; False when idle or waiting for a held
        key to come up."""
        with self._lock:
            if not self._queue:
                return False
            item = self._queue[0]
        if self._any_key_held():
            return False
        if self._hearsay_focused():
            with self._lock:
                dropped = self._drop_unstarted_where(lambda item: True)
            if dropped:
                log.info("Live typing: Hearsay has focus; dropped %d item(s)", dropped)
            return False
        with self._lock:
            if not self._queue or self._queue[0] is not item:
                return True  # dropped meanwhile (switched off, push-to-talk)
            if not item.started:
                # Checked and claimed in one step, so a clear() or a release
                # can't slip in before the first character. A started item
                # never waits on push-to-talk: the paste waits for it
                # instead (wait_for_started_to_finish).
                if self._pending_start is not None and item.end >= self._pending_start:
                    return False
                if self._waiting_for_paste():
                    return False
                item.started = True
        char = item.text[item.typed]
        try:
            self._send_text(char)
        except Exception:
            self._finish(item)
            log.error("Live typing: sending failed; dropped %d characters",
                      len(item.text) - item.typed, exc_info=True)
            return True
        item.typed += 1
        if item.typed == len(item.text):
            self._finish(item)
            log.info("Live typing: typed %d characters", item.typed)
        return True

    def _drop_unstarted_where(self, drop: Callable[[_QueuedUtterance], bool]) -> int:
        """Drop every queued item not yet started that *drop* accepts; a
        started one (only ever the head) stays, so no fragment is left
        behind. Returns how many were dropped. Call with the lock held."""
        kept = [item for item in self._queue if item.started or not drop(item)]
        dropped = len(self._queue) - len(kept)
        self._queue = collections.deque(kept)
        return dropped

    def _finish(self, item: _QueuedUtterance) -> None:
        """Remove *item* from the head of the queue (unless clear() already did)."""
        with self._lock:
            if self._queue and self._queue[0] is item:
                self._queue.popleft()
                self._head_done.notify_all()

    def wait_for_started_to_finish(self, timeout: float = STARTED_FINISH_WAIT_S) -> None:
        """Block until no utterance is part-typed, so a dictation's paste
        never lands inside one. Returns at once if none is; gives up
        (logged) after *timeout*, e.g. while a key stays held."""
        with self._head_done:
            if not self._head_done.wait_for(
                    lambda: self.stopped() or not (self._queue and self._queue[0].started),
                    timeout):
                log.warning("Live typing: utterance still being typed after %.0f s; "
                            "pasting anyway", timeout)

    def run(self) -> None:
        while not self.stopped():
            try:
                busy = self.pump()
            except Exception:
                log.error("Live typing: typing step failed", exc_info=True)
                busy = False
            if busy:
                # The stop event, not _wake: a new offer mustn't cut the gap.
                self.wait(self._char_gap_s)
            else:
                self._wake.wait(timeout=self._poll_s)
                self._wake.clear()

    def stop(self) -> None:
        super().stop()
        self._wake.set()
        with self._head_done:
            self._head_done.notify_all()  # a waiting paste goes ahead
