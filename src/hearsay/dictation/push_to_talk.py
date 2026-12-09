"""Push-to-talk: a pure key state machine plus the capture/transcribe glue.

``PttStateMachine`` turns key events into start / cancel / submit decisions
and knows nothing about audio or threads. ``DictationController`` acts on
those decisions: it captures from the ``MicService`` (with pre-roll) while
the key is held and submits the audio to the ``TranscriptionWorker`` as a
top-priority ``DictationJob``.

Dictation text is never written to disk — not to a transcript, and not to
the log (only its length is logged).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from hearsay.constants import PTT_MAX_CAPTURE_S, PTT_MIN_HOLD_S, SAMPLE_RATE
from hearsay.transcription.worker import PRIORITY_PTT

log = logging.getLogger(__name__)

# Indicator states reported through DictationController's on_state
PTT_IDLE = "idle"
PTT_RECORDING = "recording"
PTT_TRANSCRIBING = "transcribing"


class PttStateMachine:
    """Hold-to-talk key logic.

    - push-to-talk key down → ``on_start()``
    - any other key down while held (e.g. Ctrl+C) → ``on_cancel()``; the
      rest of that hold is ignored
    - key up after < *min_hold_s* → ``on_cancel()`` (a stray tap)
    - key up otherwise → ``on_submit()``

    Auto-repeated key-downs of the held key are ignored. Pure: time comes
    from the injectable *clock*; callers feed it events from one thread.
    """

    IDLE = "idle"
    HELD = "held"
    CANCELLED = "cancelled"  # cancelled, waiting for the key to come up

    def __init__(
        self,
        on_start: Callable[[], None],
        on_cancel: Callable[[], None],
        on_submit: Callable[[], None],
        clock: Callable[[], float] = time.monotonic,
        min_hold_s: float = PTT_MIN_HOLD_S,
    ) -> None:
        self._on_start = on_start
        self._on_cancel = on_cancel
        self._on_submit = on_submit
        self._clock = clock
        self._min_hold_s = min_hold_s
        self._state = self.IDLE
        self._pressed_at = 0.0

    @property
    def state(self) -> str:
        return self._state

    def key_down(self, is_ptt_key: bool) -> None:
        if self._state == self.IDLE:
            if is_ptt_key:
                self._state = self.HELD
                self._pressed_at = self._clock()
                self._on_start()
        elif self._state == self.HELD:
            if not is_ptt_key:
                self._state = self.CANCELLED
                self._on_cancel()
        # CANCELLED: everything is ignored until the key comes up

    def key_up(self, is_ptt_key: bool) -> None:
        if not is_ptt_key:
            return
        if self._state == self.HELD:
            held = self._clock() - self._pressed_at
            self._state = self.IDLE
            if held < self._min_hold_s:
                self._on_cancel()
            else:
                self._on_submit()
        elif self._state == self.CANCELLED:
            self._state = self.IDLE


@dataclass
class Dictation:
    """One submitted push-to-talk capture.

    ``started`` / ``ended`` are clock (monotonic) seconds of the first
    captured sample (pre-roll included) and of the key release. ``text`` is
    set on the worker thread when its DictationJob finishes — None until then,
    and stays None if transcription failed, was dropped, or heard nothing.
    Because the job runs at push-to-talk priority, ``text`` is final before
    any later-queued session job reads it.
    """

    audio: np.ndarray
    started: float
    ended: float
    text: str | None = None


class DictationJob:
    """Transcribe one push-to-talk capture (top worker priority, VAD on).

    *on_done* receives the stripped text, or None if transcription failed or
    the job was dropped. It runs on the worker thread.
    """

    priority = PRIORITY_PTT

    def __init__(self, audio: np.ndarray, on_done: Callable[[str | None], None]) -> None:
        self._audio = audio
        self._on_done = on_done

    def run(self, engine: Any) -> None:
        text: str | None = None
        try:
            t0 = time.perf_counter()
            result = engine.transcribe(self._audio, vad_filter=True)
            text = (result.text or "").strip()
            log.info(
                "Dictation transcribed in %.1fs (%.1fs audio, %d chars)",
                time.perf_counter() - t0, len(self._audio) / SAMPLE_RATE, len(text),
            )
        except Exception:
            log.error("Dictation transcription failed", exc_info=True)
        finally:
            self._on_done(text)

    def dropped(self) -> None:
        log.error("Dictation dropped: transcription unavailable")
        self._on_done(None)


class DictationController:
    """Push-to-talk capture: key events in, transcribed text out.

    Args:
        mic_service: The app's MicService (subscribe with pre-roll,
            acquire/release so a released-when-idle mic opens on press).
        submit_job: Queues a job on the transcription worker.
        can_start: Checked on key press; False → the press does nothing
            (e.g. a session is running or no model is loaded).
        on_state: Called with PTT_IDLE / PTT_RECORDING / PTT_TRANSCRIBING
            whenever the indicator should change (any thread).
        on_text: Called with non-empty dictated text (worker thread).
        on_capture_start: Called with the clock time of the capture's first
            sample (pre-roll included) when a press starts capturing — a
            running session gates its mic segmenter from that time.
        on_capture_end: Called when capturing stops, with the submitted
            ``Dictation`` (after its job is queued), or None for a tap, a
            cancel, or a capture with no audio.
        on_done: Called once per submitted ``Dictation`` when its job ends
            (after ``on_text``, worker thread), with ``text`` set: also when
            it heard nothing, failed, or was dropped.
        clock: Time source for the state machine and capture times.

    ``key_down``/``key_up`` must be called from one thread (the key
    listener's) and return quickly — a slow low-level keyboard hook delays
    every keystroke on the system.
    """

    def __init__(
        self,
        mic_service: Any,
        submit_job: Callable[[Any], None],
        can_start: Callable[[], bool],
        on_state: Callable[[str], None],
        on_text: Callable[[str], None],
        on_capture_start: Callable[[float], None] | None = None,
        on_capture_end: Callable[[Dictation | None], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_done: Callable[[Dictation], None] | None = None,
    ) -> None:
        self._mic = mic_service
        self._submit_job = submit_job
        self._can_start = can_start
        self._on_state = on_state
        self._on_text = on_text
        self._on_capture_start = on_capture_start
        self._on_capture_end = on_capture_end
        self._on_done = on_done
        self._clock = clock
        self._started_at = 0.0
        self._machine = PttStateMachine(
            on_start=self._start, on_cancel=self._cancel, on_submit=self._submit, clock=clock,
        )
        self._lock = threading.Lock()
        self._capturing = False
        self._token: int | None = None
        self._frames: list[np.ndarray] = []
        self._captured = 0
        self._max_samples = int(PTT_MAX_CAPTURE_S * SAMPLE_RATE)
        self._pending = 0  # submitted jobs not yet finished

    @property
    def state_machine(self) -> PttStateMachine:
        return self._machine

    def key_down(self, is_ptt_key: bool) -> None:
        self._machine.key_down(is_ptt_key)

    def key_up(self, is_ptt_key: bool) -> None:
        self._machine.key_up(is_ptt_key)

    # -- state machine actions ----------------------------------------------

    def _start(self) -> None:
        try:
            allowed = self._can_start()
        except Exception:
            log.error("Push-to-talk availability check failed", exc_info=True)
            allowed = False
        if not allowed:
            log.debug("Push-to-talk pressed but unavailable; ignoring")
            return
        with self._lock:
            self._frames = []
            self._captured = 0
            self._capturing = True
        # Subscribe first so the pre-roll is grabbed before anything else;
        # acquire() opens the mic if it was released while idle.
        now = self._clock()
        self._token = self._mic.subscribe(self._on_frames, include_preroll=True)
        with self._lock:
            preroll = self._captured  # delivered synchronously by subscribe()
        self._started_at = now - preroll / SAMPLE_RATE
        self._mic.acquire()
        self._emit_state()
        self._notify(self._on_capture_start, self._started_at)

    def _cancel(self) -> None:
        if self._finish_capture() is not None:
            log.info("Push-to-talk cancelled")
            self._notify(self._on_capture_end, None)
        self._emit_state()

    def _submit(self) -> None:
        ended = self._clock()
        audio = self._finish_capture()
        if audio is None:
            return  # press was ignored (can_start was False)
        if not len(audio):
            log.warning("Push-to-talk captured no audio (is the microphone open?)")
            self._notify(self._on_capture_end, None)
            self._emit_state()
            return
        dictation = Dictation(audio=audio, started=self._started_at, ended=ended)
        with self._lock:
            self._pending += 1
        self._emit_state()
        # Queue the job before reporting the dictation: a session job placing
        # it is then queued after it, so it runs after the text is set.
        self._submit_job(DictationJob(audio, lambda text: self._job_done(dictation, text)))
        self._notify(self._on_capture_end, dictation)

    # -- capture --------------------------------------------------------------

    def _on_frames(self, frames: np.ndarray) -> None:
        """MicService subscriber (audio thread)."""
        with self._lock:
            if not self._capturing or self._captured >= self._max_samples:
                return
            frames = frames[: self._max_samples - self._captured]
            self._frames.append(frames)
            self._captured += len(frames)

    def _finish_capture(self) -> np.ndarray | None:
        """Stop capturing; the audio, or None if no capture was running."""
        with self._lock:
            if not self._capturing:
                return None
            self._capturing = False
            frames, self._frames = self._frames, []
        if self._token is not None:
            self._mic.unsubscribe(self._token)
            self._token = None
        self._mic.release()
        if not frames:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(frames).astype(np.float32, copy=False)

    def _job_done(self, dictation: Dictation, text: str | None) -> None:
        dictation.text = text
        with self._lock:
            self._pending = max(0, self._pending - 1)
        self._emit_state()
        if text:
            try:
                self._on_text(text)
            except Exception:
                log.error("Dictation text handler failed", exc_info=True)
        self._notify(self._on_done, dictation)

    @staticmethod
    def _notify(callback: Callable[..., None] | None, *args: Any) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            log.error("Push-to-talk capture handler failed", exc_info=True)

    def _emit_state(self) -> None:
        with self._lock:
            if self._capturing:
                state = PTT_RECORDING
            elif self._pending:
                state = PTT_TRANSCRIBING
            else:
                state = PTT_IDLE
        try:
            self._on_state(state)
        except Exception:
            log.error("Push-to-talk state handler failed", exc_info=True)
