"""AudioRecorder thread: captures loopback and/or microphone audio in chunks."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from hearsay.audio.resampler import resample
from hearsay.constants import (
    AUDIO_SOURCE_BOTH,
    AUDIO_SOURCE_MIC,
    AUDIO_SOURCE_SYSTEM,
    CHUNK_DURATION_S,
    OVERLAP_DURATION_S,
    SAMPLE_RATE,
    SILENCE_ALERT_S,
    SILENCE_REALERT_S,
    SILENCE_RMS_FLOOR,
)
from hearsay.utils.threading_utils import StoppableThread

if TYPE_CHECKING:
    from hearsay.audio.mic_service import MicService

log = logging.getLogger(__name__)

# Loopback-open retry policy: PortAudio -9999 "Unanticipated host error" is
# typically a transient device-busy state (e.g. the previous session's
# stream still being released by the OS). The mic's retry lives in MicService.
_OPEN_ATTEMPTS = 5
_OPEN_RETRY_DELAY_S = 2.0

_OVERLAP_SAMPLES = int(OVERLAP_DURATION_S * SAMPLE_RATE)

# Windows shorter than this are dropped (Whisper hallucinates on slivers).
_MIN_WINDOW_SAMPLES = SAMPLE_RATE  # 1 second

_FRAMES_PER_BUFFER = 512


@dataclass
class AudioChunk:
    """One wall-clock window of captured audio, split per source.

    parts maps source name ('system'/'microphone') to 16kHz mono float32
    audio, ordered system-first so the transcription worker can use the system text
    to filter microphone echo. Sources that were silent for the whole
    window are omitted.
    """

    index: int
    window_start: float  # seconds since recording started
    parts: dict[str, np.ndarray]


class _SourceBuffer:
    """Thread-safe frame accumulator for one capture stream.

    Capture callbacks append; the recorder thread cuts a window every
    CHUNK_DURATION_S. Each cut is prefixed with the previous window's
    tail (OVERLAP_DURATION_S) so words spanning a boundary transcribe
    intact; the transcription worker strips the duplicated text afterwards.
    """

    def __init__(self, source: str, overlap_samples: int = _OVERLAP_SAMPLES) -> None:
        self.source = source
        self._overlap = overlap_samples
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._tail = np.empty(0, dtype=np.float32)

    def append(self, mono: np.ndarray) -> None:
        with self._lock:
            self._frames.append(mono)

    def cut(self) -> np.ndarray:
        """Drain buffered audio; empty when nothing arrived since the last cut."""
        with self._lock:
            if not self._frames:
                return np.empty(0, dtype=np.float32)
            new = np.concatenate(self._frames)
            self._frames.clear()
            data = np.concatenate([self._tail, new]) if len(self._tail) else new
            if self._overlap > 0:
                self._tail = data[-self._overlap:].copy()
            return data


class _SilenceMonitor:
    """Decide when to raise a 'no audio captured' alert during a session.

    A session whose device is muted, unplugged, blocked, or wedged opens
    cleanly and reports 'active' while delivering no audio — otherwise
    invisible until the session ends. This tracks wall-clock time since the
    last non-silent window and signals an alert after ``alert_s`` of silence,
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
    """Record audio and hand per-source AudioChunk windows to a sink.

    All capture is callback-driven; the thread's own loop only waits on
    the stop event and cuts a window every CHUNK_DURATION_S of wall
    clock, so stop() takes effect within ~0.5s even when no system audio
    is playing (blocking loopback reads used to hang for tens of seconds).

    The loopback stream is opened per session here; microphone audio comes
    from the app-lifetime MicService, which this recorder subscribes to for
    the session's duration (it never opens the mic itself).

    Args:
        on_chunk: Sink called from this thread with each AudioChunk window
            (e.g. a transcription session's submit method). Must not block
            for long, or stop() latency suffers.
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
    """

    def __init__(
        self,
        on_chunk: Callable[[AudioChunk], None],
        source: str = AUDIO_SOURCE_SYSTEM,
        loopback_device_index: int | None = None,
        loopback_channels: int = 2,
        loopback_rate: int = 48000,
        loopback_device_name: str = "",
        mic_service: MicService | None = None,
        on_fatal: Callable[[Exception], None] | None = None,
        on_no_audio: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(name="AudioRecorder")
        self.on_chunk = on_chunk
        self.source = source
        self.loopback_device_index = loopback_device_index
        self.loopback_channels = loopback_channels
        self.loopback_rate = loopback_rate
        self.loopback_device_name = loopback_device_name
        self.mic_service = mic_service
        self.on_fatal = on_fatal
        self.on_no_audio = on_no_audio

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
            buf = _SourceBuffer(AUDIO_SOURCE_SYSTEM)
            stream = self._open_loopback_stream(p, buf)
            try:
                self._capture_windows([buf], [lambda: self._stream_active(stream)])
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
        buf = _SourceBuffer(AUDIO_SOURCE_MIC)
        token = self.mic_service.subscribe(buf.append)
        try:
            self._capture_windows([buf], [self.mic_service.is_active])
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
        each source keeps its own buffer and the worker transcribes them
        separately so transcripts can label who was speaking. If one source
        fails, recording continues with the other rather than losing the
        session.
        """
        import pyaudiowpatch as pyaudio

        p = pyaudio.PyAudio()
        mic_token: int | None = None
        try:
            buffers: list[_SourceBuffer] = []
            alive: list[Callable[[], bool]] = []
            stream = None
            try:
                self._resolve_loopback_device()
                lb_buf = _SourceBuffer(AUDIO_SOURCE_SYSTEM)
                stream = self._open_loopback_stream(p, lb_buf)
                buffers.append(lb_buf)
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
                mic_buf = _SourceBuffer(AUDIO_SOURCE_MIC)
                mic_token = self.mic_service.subscribe(mic_buf.append)
                buffers.append(mic_buf)
                alive.append(self.mic_service.is_active)
            elif not self.stopped():
                log.error("Microphone capture unavailable — continuing with system audio only")

            if self.stopped():
                return
            if not buffers:
                raise RuntimeError("Neither system audio nor microphone could be opened")

            try:
                self._capture_windows(buffers, alive)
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

    def _open_loopback_stream(self, p: Any, buf: _SourceBuffer) -> Any:
        import pyaudiowpatch as pyaudio

        rate, channels = self.loopback_rate, self.loopback_channels

        def callback(in_data, frame_count, time_info, status_flags):
            try:
                audio = np.frombuffer(in_data, dtype=np.int16)
                buf.append(resample(audio, rate, channels))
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

    # ── Window cutting ─────────────────────────────────────────────

    def _capture_windows(
        self,
        buffers: list[_SourceBuffer],
        alive_checks: list[Callable[[], bool]],
    ) -> None:
        """Cut a window from every source buffer each CHUNK_DURATION_S of wall clock.

        alive_checks[i] reports whether buffers[i]'s source is still capturing;
        when every source has gone dead the session fails (-> on_fatal).
        """
        session_start = time.monotonic()
        window_open = 0.0  # elapsed seconds when the current window began
        chunk_index = 0
        dead_warned: set[int] = set()
        silence = _SilenceMonitor(SILENCE_ALERT_S, SILENCE_REALERT_S)
        silence.start(session_start)

        while not self.stopped():
            self.wait(timeout=0.5)
            now = time.monotonic()

            for i, is_alive in enumerate(alive_checks):
                if i not in dead_warned and not self._check_alive(is_alive):
                    dead_warned.add(i)
                    log.warning("Capture stream %d (%s) is no longer active",
                                i, buffers[i].source if i < len(buffers) else "?")
            if alive_checks and len(dead_warned) == len(alive_checks) and not self.stopped():
                raise RuntimeError("All capture streams stopped unexpectedly")

            # Silent-capture watchdog: a stream can stay "active" while the
            # device delivers no audio (muted, unplugged, blocked, or wedged).
            # Alert loudly but keep recording so the session recovers if the
            # device returns.
            if self.on_no_audio and not self.stopped() and silence.should_alert(now):
                log.warning(
                    "No audio captured for %.0fs (source=%s) — alerting user",
                    now - silence.last_audio, self.source,
                )
                try:
                    self.on_no_audio()
                except Exception:
                    log.error("on_no_audio callback failed", exc_info=True)

            elapsed = now - session_start
            if elapsed - window_open < CHUNK_DURATION_S:
                continue
            if self._emit_window(buffers, chunk_index, window_open):
                silence.note_audio(now)
            chunk_index += 1
            window_open = elapsed

        # Flush the final partial window so the tail of the recording isn't lost.
        self._emit_window(buffers, chunk_index, window_open)

    def _emit_window(
        self,
        buffers: list[_SourceBuffer],
        chunk_index: int,
        window_start: float,
    ) -> bool:
        """Emit one window's non-silent audio. Returns True if any was captured."""
        parts: dict[str, np.ndarray] = {}
        for buf in buffers:
            data = buf.cut()
            if len(data) < _MIN_WINDOW_SAMPLES:
                continue
            rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
            if rms < SILENCE_RMS_FLOOR:
                continue
            parts[buf.source] = data

        if not parts:
            return False

        chunk = AudioChunk(index=chunk_index, window_start=window_start, parts=parts)
        log.debug(
            "Window %d emitted (start=%.0fs, %s)",
            chunk_index, window_start,
            ", ".join(f"{s}={len(a)}" for s, a in parts.items()),
        )
        try:
            self.on_chunk(chunk)
        except Exception:
            log.error("on_chunk sink failed; dropped window %d", chunk_index, exc_info=True)
        return True
