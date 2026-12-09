"""AudioRecorder thread: captures loopback and/or microphone audio and cuts
it into utterances at speaker pauses (one UtteranceSegmenter per source)."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from hearsay.audio.resampler import resample
from hearsay.audio.segmenter import SpeechProb, Utterance, UtteranceSegmenter
from hearsay.constants import (
    AUDIO_SOURCE_BOTH,
    AUDIO_SOURCE_MIC,
    AUDIO_SOURCE_SYSTEM,
    ECHO_OVERLAP_TOLERANCE_S,
    PARTIAL_INTERVAL_S,
    SILENCE_ALERT_S,
    SILENCE_REALERT_S,
    SILENCE_RMS_FLOOR,
)
from hearsay.utils.threading_utils import StoppableThread

if TYPE_CHECKING:
    from hearsay.audio.mic_service import MicService
    from hearsay.dictation.push_to_talk import Dictation

log = logging.getLogger(__name__)

# Loopback-open retry policy: PortAudio -9999 "Unanticipated host error" is
# typically a transient device-busy state (e.g. the previous session's
# stream still being released by the OS). The mic's retry lives in MicService.
_OPEN_ATTEMPTS = 5
_OPEN_RETRY_DELAY_S = 2.0

_FRAMES_PER_BUFFER = 512

# A capture stream that stops (its device was unplugged) is reopened at once,
# but only counted as lost — source-lost alarm, or a failed session when it
# was the last source — after staying dead this long. Covers the gap until
# the reopen (or the app's own device-change handling) brings it back.
DEAD_STREAM_GRACE_S = 5.0

# How often the recorder thread hands captured audio to the segmenters. Small,
# so an utterance is emitted promptly once its trailing silence is reached and
# stop() takes effect quickly.
_POLL_S = 0.05


class _SourceFeed:
    """Thread-safe hand-off of captured blocks from a capture callback to the
    recorder thread, each stamped with its arrival time (monotonic seconds).

    Callbacks only append; VAD scoring and segmentation run on the recorder
    thread so capture callbacks stay quick.
    """

    def __init__(self, source: str) -> None:
        self.source = source
        self._lock = threading.Lock()
        self._blocks: list[tuple[float, np.ndarray]] = []

    def append(self, mono: np.ndarray) -> None:
        stamped = (time.monotonic(), mono)
        with self._lock:
            self._blocks.append(stamped)

    def drain(self) -> list[tuple[float, np.ndarray]]:
        with self._lock:
            blocks, self._blocks = self._blocks, []
        return blocks


class _MicHold:
    """Delay mic utterances until any system speech overlapping them is out.

    The worker's echo guard compares a mic utterance with system text whose
    wall-time span overlaps it, so that system utterance must reach the worker
    first (jobs run FIFO). Speaker echo ends on the mic at about the same time
    as on loopback, but the system segmenter may still be inside the matching
    utterance; a mic utterance is released once the system segmenter is idle or
    its in-progress utterance began after the mic utterance (plus tolerance)
    ended. Pure, so it unit-tests without devices.
    """

    def __init__(self, tolerance_s: float = ECHO_OVERLAP_TOLERANCE_S) -> None:
        self._tolerance = tolerance_s
        self._held: list[Utterance] = []

    def add(self, utterance: Utterance) -> None:
        self._held.append(utterance)

    def release(self, system_busy_since: float | None, force: bool = False) -> list[Utterance]:
        """Return (and forget) the mic utterances that may now be transcribed.

        ``system_busy_since`` is the wall start of the system segmenter's
        in-progress utterance, or None while it is idle.
        """
        ready: list[Utterance] = []
        keep: list[Utterance] = []
        for utt in self._held:
            if (force or system_busy_since is None
                    or system_busy_since > utt.wall_end + self._tolerance):
                ready.append(utt)
            else:
                keep.append(utt)
        self._held = keep
        return ready


@dataclass
class _PttEvent:
    """A push-to-talk capture starting or ending (monotonic time ``at``).

    Start: ``at`` is the capture's first sample (pre-roll included). End:
    ``at`` is the key release; ``dictation`` is the submitted capture, or
    None if it was cancelled.
    """

    at: float
    starts: bool
    dictation: Dictation | None = None


class _PttInbox:
    """Push-to-talk events from the key-listener thread to the recorder thread.

    Kept in arrival order (each capture's start, then its end). Once closed
    (recording stopped) nothing more is accepted.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[_PttEvent] = []
        self._closed = False

    def put(self, event: _PttEvent) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._events.append(event)
            return True

    def take(self, until: float | None) -> list[_PttEvent]:
        """Pop the leading events at or before *until* (None = all)."""
        with self._lock:
            n = 0
            while n < len(self._events) and (until is None or self._events[n].at <= until):
                n += 1
            due, self._events = self._events[:n], self._events[n:]
        return due

    def close(self) -> None:
        with self._lock:
            self._closed = True


class _DictationOrder:
    """Keep each dictation ahead of system speech that started after it.

    A system utterance is forwarded as soon as it ends, but a dictation only
    once its key is released and any system speech overlapping it is out
    (``_MicHold``). So while a dictation is pending — captured or held — any
    system utterance starting at or after its start is deferred, and released
    right after the dictation reaches the worker. Session-time seconds
    throughout. Pure, so it unit-tests without devices.
    """

    def __init__(self) -> None:
        self._pending: list[float] = []  # starts of dictations not yet forwarded
        self._deferred: list[Utterance] = []

    def opened(self, start: float) -> None:
        """A capture began at *start*."""
        self._pending.append(start)

    def cancelled(self) -> list[Utterance]:
        """The newest capture ended without a dictation; returns what may go now."""
        if self._pending:
            self._pending.pop()
        return self._due()

    def defer(self, utterance: Utterance) -> bool:
        """Keep *utterance* back if it must follow a pending dictation."""
        if (utterance.source == AUDIO_SOURCE_SYSTEM and self._pending
                and utterance.wall_start >= self._pending[0]):
            self._deferred.append(utterance)
            return True
        return False

    def placed(self) -> list[Utterance]:
        """The oldest pending dictation was forwarded; returns what may go now."""
        if self._pending:
            self._pending.pop(0)
        return self._due()

    def drain(self) -> list[Utterance]:
        """Recording stopped: everything still deferred, in order."""
        self._pending.clear()
        return self._due()

    def _due(self) -> list[Utterance]:
        limit = self._pending[0] if self._pending else float("inf")
        due = [u for u in self._deferred if u.wall_start < limit]
        self._deferred = [u for u in self._deferred if u.wall_start >= limit]
        return due


class _SilenceMonitor:
    """Decide when to raise a 'no audio captured' alert during a session.

    A session whose device is muted, unplugged, blocked, or wedged opens
    cleanly and reports 'active' while delivering no audio — otherwise
    invisible until the session ends. This tracks wall-clock time since the
    last non-silent capture block and signals an alert after ``alert_s`` of silence,
    then re-signals every ``repeat_s`` while capture stays silent. Pure and
    time-injected (all times are monotonic seconds passed in) so it unit-tests
    without threads or hardware.
    """

    def __init__(self, alert_s: float, repeat_s: float) -> None:
        self._alert_s = alert_s
        self._repeat_s = repeat_s
        self.last_audio = 0.0
        self._last_alert: float | None = None

    def start(self, now: float) -> None:
        self.last_audio = now
        self._last_alert = None

    def note_audio(self, now: float) -> None:
        """Record that non-silent audio arrived, re-arming the alert."""
        self.last_audio = now
        self._last_alert = None

    def should_alert(self, now: float) -> bool:
        """True when the caller should raise (or repeat) the no-audio alert."""
        if now - self.last_audio < self._alert_s:
            return False
        if self._last_alert is None or (now - self._last_alert) >= self._repeat_s:
            self._last_alert = now
            return True
        return False


class _Loopback:
    """The session's system-audio (WASAPI loopback) stream, reopenable on a
    new output device mid-session. Recorder thread only.

    Each open uses a fresh PyAudio instance: PortAudio enumerates devices
    only on its first initialisation, so a headset plugged in mid-session is
    invisible until every instance has been terminated.
    """

    def __init__(self, recorder: AudioRecorder, feed: _SourceFeed) -> None:
        self._recorder = recorder
        self._feed = feed
        self._pa: Any = None
        self._stream: Any = None

    def open(self) -> None:
        import pyaudiowpatch as pyaudio

        rec = self._recorder
        rec._resolve_loopback_device()
        self._pa = pyaudio.PyAudio()
        self._stream = rec._open_loopback_stream(self._pa, self._feed)

    def reopen(self) -> None:
        """Close, re-resolve the device (the configured one, else the current
        default output) and open again. On failure the stream stays closed
        (is_active() False), which the capture loop treats as a dead source."""
        self.close()
        self._recorder.loopback_device_index = None  # resolve afresh
        try:
            self.open()
            log.info("System-audio capture reopened on device %s",
                     self._recorder.loopback_device_index)
        except Exception:
            if not self._recorder.stopped():
                log.error("Could not reopen system-audio capture", exc_info=True)
            self.close()

    def is_active(self) -> bool:
        return self._stream is not None and AudioRecorder._stream_active(self._stream)

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            AudioRecorder._close_stream(stream)
        pa, self._pa = self._pa, None
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                log.debug("PyAudio terminate failed", exc_info=True)


class AudioRecorder(StoppableThread):
    """Record audio and hand per-source Utterances to a sink.

    All capture is callback-driven; callbacks only stamp and queue blocks.
    The thread's own loop wakes every ~50 ms, runs each source's queued audio
    through its UtteranceSegmenter (Silero VAD), and forwards finished
    utterances — so text can follow a pause within about a second, and
    stop() takes effect quickly even when no system audio is playing
    (blocking loopback reads used to hang for tens of seconds).

    The loopback stream is opened per session here; microphone audio comes
    from the app-lifetime MicService, which this recorder subscribes to for
    the session's duration (it never opens the mic itself).

    In Both mode, mic utterances are held back until any system utterance
    overlapping them has been forwarded (see ``_MicHold``), so the worker's
    time-overlap echo guard sees the system text first.

    Args:
        on_utterance: Sink called from this thread with each finished
            Utterance (e.g. a transcription session's submit method). Must
            not block for long, or stop() latency suffers.
        source: One of 'system', 'microphone', 'both'.
        loopback_device_index: PyAudioWPatch device index for loopback
            (None = resolve loopback_device_name at open time).
        loopback_device_name: Configured system-audio device name (empty =
            default speakers).
        mic_service: The app's MicService; required for 'microphone' and
            'both' sources.
        on_fatal: Called from this thread when recording dies and no
            further audio will be captured. Not called for user stops.
        on_source_lost: Called from this thread with the source name when one
            source of a Both session stops for good (e.g. system audio could
            not be reopened on a new output) while the other keeps recording.
        on_no_audio: Called from this thread when the session has captured no
            audio for SILENCE_ALERT_S (device muted, unplugged, blocked, or
            wedged). Recording continues so it recovers if the device returns;
            called again every SILENCE_REALERT_S while still silent.
        speech_prob_factory: Builds one speech-probability function per
            source (default: a streaming Silero VAD). Injectable for tests.
    """

    def __init__(
        self,
        on_utterance: Callable[[Utterance], None],
        source: str = AUDIO_SOURCE_SYSTEM,
        loopback_device_index: int | None = None,
        loopback_channels: int = 2,
        loopback_rate: int = 48000,
        loopback_device_name: str = "",
        mic_service: MicService | None = None,
        on_fatal: Callable[[Exception], None] | None = None,
        on_no_audio: Callable[[], None] | None = None,
        on_source_lost: Callable[[str], None] | None = None,
        speech_prob_factory: Callable[[], SpeechProb] | None = None,
    ) -> None:
        super().__init__(name="AudioRecorder")
        self.on_utterance = on_utterance
        self.source = source
        self.loopback_device_index = loopback_device_index
        self.loopback_channels = loopback_channels
        self.loopback_rate = loopback_rate
        self.loopback_device_name = loopback_device_name
        self.mic_service = mic_service
        self.on_fatal = on_fatal
        self.on_no_audio = on_no_audio
        self.on_source_lost = on_source_lost
        self.speech_prob_factory = speech_prob_factory
        self._ptt = _PttInbox()
        self._capture_origin: float | None = None
        # Set by reopen_loopback(); the capture loop reopens loopback on it.
        self._loopback_reopen = threading.Event()

    @property
    def capture_origin(self) -> float | None:
        """Monotonic time the capture's clock started: every utterance's
        ``wall_start`` (and so every result's ``window_start``) is relative to
        it. None until capture begins, which is before the first utterance."""
        return self._capture_origin

    # ── Push-to-talk (any thread; quick, never blocks) ─────────────

    def begin_dictation(self, started_at: float) -> None:
        """A push-to-talk capture began; ``started_at`` (monotonic) is its first
        sample, pre-roll included.

        The mic segmenter is gated from then on: mic speech before it is still
        transcribed, from it onwards the dictation owns the audio. Applied in
        capture-time order on the recorder thread. System audio is never gated.
        """
        self._ptt.put(_PttEvent(started_at, starts=True))

    def end_dictation(self, ended_at: float, dictation: Dictation | None) -> None:
        """The capture ended at ``ended_at`` (monotonic key release): ungate the
        mic and, unless it was cancelled (None), place *dictation* in the
        session as a dictated Local utterance at its wall-clock position."""
        if not self._ptt.put(_PttEvent(ended_at, starts=False, dictation=dictation)) and dictation:
            log.warning("Recording already stopped; dictation not added to the transcript")

    def reopen_loopback(self) -> None:
        """The default output device changed: reopen system-audio capture on
        it (any thread; done on the recorder thread within ~50 ms). Only a
        recorder following the default device (no configured loopback name)
        moves; no-op for a Mic-only session."""
        self._loopback_reopen.set()

    def run(self) -> None:
        log.info("AudioRecorder started (source=%s)", self.source)
        try:
            if self.source == AUDIO_SOURCE_SYSTEM:
                self._record_loopback()
            elif self.source == AUDIO_SOURCE_MIC:
                self._record_mic()
            elif self.source == AUDIO_SOURCE_BOTH:
                self._record_both()
            else:
                raise ValueError(f"Unknown audio source: {self.source!r}")
        except Exception as exc:
            log.error("AudioRecorder crashed", exc_info=True)
            if not self.stopped() and self.on_fatal is not None:
                try:
                    self.on_fatal(exc)
                except Exception:
                    log.error("on_fatal callback failed", exc_info=True)
        log.info("AudioRecorder stopped")

    # ── Capture modes ──────────────────────────────────────────────

    def _record_loopback(self) -> None:
        """Record system audio via WASAPI loopback (callback mode)."""
        feed = _SourceFeed(AUDIO_SOURCE_SYSTEM)
        loopback = _Loopback(self, feed)
        try:
            loopback.open()
            self._capture([feed], [loopback.is_active], on_reopen_loopback=loopback.reopen)
        finally:
            loopback.close()

    def _record_mic(self) -> None:
        """Record the microphone by subscribing to the app's MicService."""
        if not self._await_mic():
            if self.stopped():
                return
            raise RuntimeError("Microphone stream could not be opened")
        feed = _SourceFeed(AUDIO_SOURCE_MIC)
        token = self.mic_service.subscribe(feed.append)
        try:
            self._capture([feed], [self.mic_service.is_active])
        finally:
            self.mic_service.unsubscribe(token)

    def _await_mic(self) -> bool:
        """Ask the MicService to (re)open the mic if needed; wait, honouring stop."""
        if self.mic_service is None:
            raise RuntimeError("No microphone service configured")
        opened = self.mic_service.ensure_open()
        while not self.stopped():
            try:
                return bool(opened.result(timeout=0.5))
            except FutureTimeout:
                continue
        return False

    def _record_both(self) -> None:
        """Record system audio and microphone as separate tagged streams.

        Loopback is opened here through PyAudioWPatch; the mic comes from the
        app-lifetime MicService (sounddevice, on its own thread — the two
        libraries conflict when initialised on one thread). Nothing is mixed:
        each source has its own segmenter and the worker transcribes its
        utterances separately so transcripts can label who was speaking. If one source
        fails, recording continues with the other rather than losing the
        session.
        """
        mic_token: int | None = None
        lb_feed = _SourceFeed(AUDIO_SOURCE_SYSTEM)
        loopback = _Loopback(self, lb_feed)
        try:
            feeds: list[_SourceFeed] = []
            alive: list[Callable[[], bool]] = []
            reopen_loopback: Callable[[], None] | None = None
            try:
                loopback.open()
                feeds.append(lb_feed)
                alive.append(loopback.is_active)
                reopen_loopback = loopback.reopen
            except Exception:
                if self.stopped():
                    return
                log.error(
                    "System-audio capture unavailable — continuing with mic only",
                    exc_info=True,
                )

            try:
                mic_ok = self._await_mic()
            except Exception:
                log.error("Microphone service unavailable", exc_info=True)
                mic_ok = False
            if mic_ok:
                mic_feed = _SourceFeed(AUDIO_SOURCE_MIC)
                mic_token = self.mic_service.subscribe(mic_feed.append)
                feeds.append(mic_feed)
                alive.append(self.mic_service.is_active)
            elif not self.stopped():
                log.error("Microphone capture unavailable — continuing with system audio only")

            if self.stopped():
                return
            if not feeds:
                raise RuntimeError("Neither system audio nor microphone could be opened")

            self._capture(feeds, alive, on_reopen_loopback=reopen_loopback)
        finally:
            loopback.close()
            if mic_token is not None:
                self.mic_service.unsubscribe(mic_token)

    # ── Stream helpers ─────────────────────────────────────────────

    def _resolve_loopback_device(self) -> None:
        if self.loopback_device_index is not None:
            return
        from hearsay.audio import devices

        dev = devices.resolve_loopback(self.loopback_device_name)
        if dev is None and self.loopback_device_name:
            log.warning(
                "Configured system-audio device %r not found; using default",
                self.loopback_device_name,
            )
        if dev is None:
            dev = devices.get_default_loopback()
        if dev is None:
            raise RuntimeError("No loopback device found")
        self.loopback_device_index = dev.index
        self.loopback_channels = dev.channels
        self.loopback_rate = dev.sample_rate

    def _open_loopback_stream(self, p: Any, feed: _SourceFeed) -> Any:
        import pyaudiowpatch as pyaudio

        rate, channels = self.loopback_rate, self.loopback_channels

        def callback(in_data, frame_count, time_info, status_flags):
            try:
                audio = np.frombuffer(in_data, dtype=np.int16)
                feed.append(resample(audio, rate, channels))
            except Exception:
                log.error("Error in loopback callback", exc_info=True)
            return (None, pyaudio.paContinue)

        return self._open_with_retry(
            lambda: p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=self.loopback_device_index,
                frames_per_buffer=_FRAMES_PER_BUFFER,
                stream_callback=callback,
            ),
            what="system-audio (loopback) stream",
        )

    def _open_with_retry(self, open_fn: Callable[[], Any], what: str) -> Any:
        last_exc: Exception | None = None
        for attempt in range(1, _OPEN_ATTEMPTS + 1):
            try:
                return open_fn()
            except Exception as exc:
                last_exc = exc
                log.warning(
                    "Opening %s failed (attempt %d/%d): %s",
                    what, attempt, _OPEN_ATTEMPTS, exc,
                )
                if attempt < _OPEN_ATTEMPTS and self.wait(timeout=_OPEN_RETRY_DELAY_S):
                    break  # stop requested while retrying
        raise RuntimeError(
            f"Could not open {what} after {_OPEN_ATTEMPTS} attempts"
        ) from last_exc

    @staticmethod
    def _close_stream(stream: Any) -> None:
        try:
            stream.stop_stream()
            stream.close()
        except Exception:
            log.debug("Error closing stream", exc_info=True)

    @staticmethod
    def _stream_active(stream: Any) -> bool:
        try:
            if hasattr(stream, "is_active"):
                return bool(stream.is_active())
            return bool(getattr(stream, "active", True))
        except Exception:
            return False

    @staticmethod
    def _check_alive(is_alive: Callable[[], bool]) -> bool:
        try:
            return bool(is_alive())
        except Exception:
            return False

    # ── Segmentation ───────────────────────────────────────────────

    def _capture(
        self,
        feeds: list[_SourceFeed],
        alive_checks: list[Callable[[], bool]],
        on_reopen_loopback: Callable[[], None] | None = None,
    ) -> None:
        """Run every source's captured audio through its segmenter until stopped.

        feeds are ordered system-first. alive_checks[i] reports whether
        feeds[i]'s source is still capturing; when every source has gone dead
        the session fails (-> on_fatal). on_reopen_loopback runs here when
        reopen_loopback() was requested (the segmenter just sees a short gap).
        """
        session_start = time.monotonic()
        self._capture_origin = session_start
        make_prob = self.speech_prob_factory
        if make_prob is None:
            from hearsay.audio.segmenter import SileroSpeechProb
            make_prob = SileroSpeechProb

        hold = _MicHold()
        order = _DictationOrder()
        has_system = any(f.source == AUDIO_SOURCE_SYSTEM for f in feeds)

        def forward(utterance: Utterance) -> None:
            self._forward(utterance)
            if utterance.dictated:
                for later in order.placed():
                    self._forward(later)

        def route(utterance: Utterance) -> None:
            if not utterance.final:
                # Display-only: no echo check or dictation ordering applies,
                # and holding it back would only make it stale.
                self._forward(utterance)
                return
            if order.defer(utterance):
                return
            if has_system and utterance.source == AUDIO_SOURCE_MIC:
                hold.add(utterance)
            else:
                forward(utterance)

        # Greyed in-progress text is a Both-mode feature only.
        partial_s = PARTIAL_INTERVAL_S if self.source == AUDIO_SOURCE_BOTH else None
        segmenters = {
            f.source: UtteranceSegmenter(
                f.source, on_utterance=route, speech_prob=make_prob(),
                partial_interval_s=partial_s,
            )
            for f in feeds
        }
        system_seg = segmenters.get(AUDIO_SOURCE_SYSTEM)
        mic_seg = segmenters.get(AUDIO_SOURCE_MIC)

        def release(force: bool = False) -> None:
            busy = system_seg.utterance_start if system_seg is not None else None
            for utterance in hold.release(busy, force=force):
                forward(utterance)

        def apply_ptt(until: float | None) -> None:
            """Act on the push-to-talk events due by *until* (monotonic; None = all)."""
            for event in self._ptt.take(until):
                at = event.at - session_start
                log.debug("Push-to-talk capture %s at %.2fs",
                          "started" if event.starts else "ended", at)
                if event.starts:
                    order.opened(at)
                    if mic_seg is not None:
                        mic_seg.set_gated(True, cutoff=at)
                    continue
                if mic_seg is not None:
                    mic_seg.set_gated(False)
                dictation = event.dictation
                if dictation is None:
                    for later in order.cancelled():
                        self._forward(later)
                    continue
                route(Utterance(
                    source=AUDIO_SOURCE_MIC,
                    wall_start=dictation.started - session_start,
                    audio=dictation.audio,
                    dictation=dictation,
                ))

        dead_warned: set[int] = set()
        dead_since: dict[int, float] = {}  # first seen dead, still in its grace period
        silence = _SilenceMonitor(SILENCE_ALERT_S, SILENCE_REALERT_S)
        silence.start(session_start)

        try:
            while not self.stopped():
                self.wait(timeout=_POLL_S)
                now = time.monotonic()
                self._pump(feeds, segmenters, silence, session_start, now, apply_ptt)
                apply_ptt(now)
                release()

                if self._loopback_reopen.is_set():
                    self._loopback_reopen.clear()
                    if on_reopen_loopback is not None:
                        on_reopen_loopback()

                for i, is_alive in enumerate(alive_checks):
                    source = feeds[i].source if i < len(feeds) else "?"
                    if self._check_alive(is_alive):
                        if i in dead_since or i in dead_warned:
                            log.info("Capture stream %d (%s) is active again", i, source)
                        dead_since.pop(i, None)
                        dead_warned.discard(i)
                        continue
                    if i in dead_warned:
                        continue
                    if i not in dead_since:
                        # Its device went away (headset unplugged): reopen it on
                        # the current device instead of failing the session.
                        dead_since[i] = now
                        log.warning("Capture stream %d (%s) stopped; reopening it", i, source)
                        self._reopen_source(source, on_reopen_loopback)
                        if self._check_alive(is_alive):
                            dead_since.pop(i, None)
                            continue
                    if now - dead_since[i] < DEAD_STREAM_GRACE_S:
                        continue
                    del dead_since[i]
                    dead_warned.add(i)
                    log.warning("Capture stream %d (%s) is no longer active", i, source)
                    if (self.on_source_lost is not None and not self.stopped()
                            and len(dead_warned) < len(alive_checks)):
                        try:
                            self.on_source_lost(source)
                        except Exception:
                            log.error("on_source_lost callback failed", exc_info=True)
                if alive_checks and len(dead_warned) == len(alive_checks) and not self.stopped():
                    raise RuntimeError("All capture streams stopped unexpectedly")

                # Silent-capture watchdog: a stream can stay "active" while the
                # device delivers no audio (muted, unplugged, blocked, or
                # wedged). Alert loudly but keep recording so the session
                # recovers if the device returns.
                if self.on_no_audio and not self.stopped() and silence.should_alert(now):
                    log.warning(
                        "No audio captured for %.0fs (source=%s) — alerting user",
                        now - silence.last_audio, self.source,
                    )
                    try:
                        self.on_no_audio()
                    except Exception:
                        log.error("on_no_audio callback failed", exc_info=True)
        finally:
            # Flush in-progress utterances so the tail of the recording isn't lost.
            self._pump(feeds, segmenters, silence, session_start, None, apply_ptt)
            self._ptt.close()
            apply_ptt(None)
            for seg in segmenters.values():
                seg.flush()
            release(force=True)
            for later in order.drain():  # e.g. stopped while the key was held
                self._forward(later)

    def _reopen_source(
        self, source: str, on_reopen_loopback: Callable[[], None] | None,
    ) -> None:
        """Start reopening a stopped source. Loopback reopens here (this
        thread owns it); the mic is reopened by its MicService, in the
        background, with a refreshed device list."""
        try:
            if source == AUDIO_SOURCE_SYSTEM and on_reopen_loopback is not None:
                on_reopen_loopback()
            elif source == AUDIO_SOURCE_MIC and self.mic_service is not None:
                self.mic_service.reopen(refresh_devices=True)
        except Exception:
            log.error("Reopening the %s stream failed", source, exc_info=True)

    @staticmethod
    def _pump(
        feeds: list[_SourceFeed],
        segmenters: dict[str, UtteranceSegmenter],
        silence: _SilenceMonitor,
        session_start: float,
        now: float | None,
        before_mic_block: Callable[[float], None],
    ) -> None:
        """Feed each source's queued blocks to its segmenter (system first).

        Every block with audible RMS re-arms the silent-capture watchdog. With
        ``now`` given, time the stream did not deliver counts as silence, so a
        loopback that goes quiet still ends its utterance.

        ``before_mic_block(stamp)`` runs before each mic block, so push-to-talk
        events apply to the mic segmenter in capture-time order.
        """
        for feed in feeds:
            seg = segmenters[feed.source]
            is_mic = feed.source == AUDIO_SOURCE_MIC
            for stamp, block in feed.drain():
                if is_mic:
                    before_mic_block(stamp)
                if len(block):
                    rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))
                    if rms >= SILENCE_RMS_FLOOR:
                        silence.note_audio(stamp)
                seg.feed(block, end_time=stamp - session_start)
            if now is not None:
                seg.advance_to(now - session_start)

    def _forward(self, utterance: Utterance) -> None:
        log.debug(
            "%s emitted (%s, start=%.1fs, %.1fs)",
            "Utterance" if utterance.final else "Partial",
            utterance.source, utterance.wall_start, utterance.duration,
        )
        try:
            self.on_utterance(utterance)
        except Exception:
            log.error("on_utterance sink failed; dropped a %s utterance",
                      utterance.source, exc_info=True)
