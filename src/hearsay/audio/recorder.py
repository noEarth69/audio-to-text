"""AudioRecorder thread: captures loopback and/or microphone audio and cuts
it into utterances at speaker pauses (one UtteranceSegmenter per source)."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from hearsay.audio.resampler import resample
from hearsay.audio.segmenter import SpeechProb, Utterance, UtteranceSegmenter
from hearsay.constants import (
    AUDIO_SOURCE_BOTH,
    AUDIO_SOURCE_MIC,
    AUDIO_SOURCE_SYSTEM,
    ECHO_OVERLAP_TOLERANCE_S,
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
        self.speech_prob_factory = speech_prob_factory
        # Push-to-talk input from the key-listener thread, consumed by _capture
        self._ptt_lock = threading.Lock()
        self._gate_events: list[tuple[float, bool]] = []  # (monotonic time, gated)
        self._dictations: list[Dictation] = []
        self._ptt_closed = False

    # ── Push-to-talk (any thread) ──────────────────────────────────

    def gate_mic(self, gated: bool, at: float) -> None:
        """Start (``gated=True``) or stop gating the mic segmenter.

        ``at`` is monotonic time: on gate-on, the dictation's first sample
        (pre-roll included) — mic speech before it is still transcribed, from
        it onwards the dictation owns the audio; on gate-off, the key release.
        Applied in capture-time order on the recorder thread. System audio is
        never gated.
        """
        with self._ptt_lock:
            self._gate_events.append((at, gated))

    def add_dictation(self, dictation: Dictation) -> None:
        """Place a push-to-talk dictation in this session's utterance stream.

        It is forwarded as a dictated Local utterance at its wall-clock
        position, held like mic speech until overlapping system speech is out.
        """
        with self._ptt_lock:
            if not self._ptt_closed:
                self._dictations.append(dictation)
                return
        log.warning("Recording already stopped; dictation not added to the transcript")

    def _take_gate_events(self, until: float | None) -> list[tuple[float, bool]]:
        """Pop the gate events at or before *until* (None = all), oldest first."""
        with self._ptt_lock:
            if until is None:
                due, self._gate_events = self._gate_events, []
            else:
                due = [e for e in self._gate_events if e[0] <= until]
                self._gate_events = [e for e in self._gate_events if e[0] > until]
        return sorted(due, key=lambda e: e[0])

    def _take_dictations(self, close: bool = False) -> list[Dictation]:
        with self._ptt_lock:
            taken, self._dictations = self._dictations, []
            self._ptt_closed = self._ptt_closed or close
        return taken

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
        import pyaudiowpatch as pyaudio

        p = pyaudio.PyAudio()
        try:
            self._resolve_loopback_device()
            feed = _SourceFeed(AUDIO_SOURCE_SYSTEM)
            stream = self._open_loopback_stream(p, feed)
            try:
                self._capture([feed], [lambda: self._stream_active(stream)])
            finally:
                self._close_stream(stream)
        finally:
            p.terminate()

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
        import pyaudiowpatch as pyaudio

        p = pyaudio.PyAudio()
        mic_token: int | None = None
        try:
            feeds: list[_SourceFeed] = []
            alive: list[Callable[[], bool]] = []
            stream = None
            try:
                self._resolve_loopback_device()
                lb_feed = _SourceFeed(AUDIO_SOURCE_SYSTEM)
                stream = self._open_loopback_stream(p, lb_feed)
                feeds.append(lb_feed)
                alive.append(lambda: self._stream_active(stream))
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

            try:
                self._capture(feeds, alive)
            finally:
                if stream is not None:
                    self._close_stream(stream)
        finally:
            if mic_token is not None:
                self.mic_service.unsubscribe(mic_token)
            p.terminate()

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
    ) -> None:
        """Run every source's captured audio through its segmenter until stopped.

        feeds are ordered system-first. alive_checks[i] reports whether
        feeds[i]'s source is still capturing; when every source has gone dead
        the session fails (-> on_fatal).
        """
        session_start = time.monotonic()
        make_prob = self.speech_prob_factory
        if make_prob is None:
            from hearsay.audio.segmenter import SileroSpeechProb
            make_prob = SileroSpeechProb

        hold = _MicHold()
        has_system = any(f.source == AUDIO_SOURCE_SYSTEM for f in feeds)

        def route(utterance: Utterance) -> None:
            if has_system and utterance.source == AUDIO_SOURCE_MIC:
                hold.add(utterance)
            else:
                self._forward(utterance)

        segmenters = {
            f.source: UtteranceSegmenter(f.source, on_utterance=route, speech_prob=make_prob())
            for f in feeds
        }
        system_seg = segmenters.get(AUDIO_SOURCE_SYSTEM)

        def release(force: bool = False) -> None:
            busy = system_seg.utterance_start if system_seg is not None else None
            for utterance in hold.release(busy, force=force):
                self._forward(utterance)

        def place_dictations(close: bool = False) -> None:
            for d in self._take_dictations(close):
                route(Utterance(
                    source=AUDIO_SOURCE_MIC,
                    wall_start=d.started - session_start,
                    audio=d.audio,
                    dictation=d,
                ))

        dead_warned: set[int] = set()
        silence = _SilenceMonitor(SILENCE_ALERT_S, SILENCE_REALERT_S)
        silence.start(session_start)

        try:
            while not self.stopped():
                self.wait(timeout=_POLL_S)
                now = time.monotonic()
                self._pump(feeds, segmenters, silence, session_start, now)
                place_dictations()
                release()

                for i, is_alive in enumerate(alive_checks):
                    if i not in dead_warned and not self._check_alive(is_alive):
                        dead_warned.add(i)
                        log.warning("Capture stream %d (%s) is no longer active",
                                    i, feeds[i].source if i < len(feeds) else "?")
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
            self._pump(feeds, segmenters, silence, session_start, None)
            place_dictations(close=True)
            for seg in segmenters.values():
                seg.flush()
            release(force=True)

    def _pump(
        self,
        feeds: list[_SourceFeed],
        segmenters: dict[str, UtteranceSegmenter],
        silence: _SilenceMonitor,
        session_start: float,
        now: float | None,
    ) -> None:
        """Feed each source's queued blocks to its segmenter (system first).

        Every block with audible RMS re-arms the silent-capture watchdog. With
        ``now`` given, time the stream did not deliver counts as silence, so a
        loopback that goes quiet still ends its utterance.

        Push-to-talk gate events apply to the mic segmenter before the first
        block captured after them; ``now=None`` (stop) applies all that remain.
        """
        for feed in feeds:
            seg = segmenters[feed.source]
            gates = feed.source == AUDIO_SOURCE_MIC
            for stamp, block in feed.drain():
                if gates:
                    self._apply_gates(seg, stamp, session_start)
                if len(block):
                    rms = float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))
                    if rms >= SILENCE_RMS_FLOOR:
                        silence.note_audio(stamp)
                seg.feed(block, end_time=stamp - session_start)
            if gates:
                self._apply_gates(seg, now, session_start)
            if now is not None:
                seg.advance_to(now - session_start)

    def _apply_gates(
        self, seg: UtteranceSegmenter, until: float | None, session_start: float,
    ) -> None:
        for at, gated in self._take_gate_events(until):
            log.debug("Mic segmenter %s at %.2fs", "gated" if gated else "ungated",
                      at - session_start)
            seg.set_gated(gated, cutoff=at - session_start)

    def _forward(self, utterance: Utterance) -> None:
        log.debug(
            "Utterance emitted (%s, start=%.1fs, %.1fs)",
            utterance.source, utterance.wall_start, utterance.duration,
        )
        try:
            self.on_utterance(utterance)
        except Exception:
            log.error("on_utterance sink failed; dropped a %s utterance",
                      utterance.source, exc_info=True)
