"""MicService: one app-lifetime microphone stream, fanned out to subscribers."""

from __future__ import annotations

import logging
import queue
import threading
from collections import deque
from concurrent.futures import Future
from typing import Any, Callable

import numpy as np

from hearsay.audio.resampler import resample
from hearsay.constants import SAMPLE_RATE
from hearsay.utils.threading_utils import StoppableThread

log = logging.getLogger(__name__)

# Open/start retry policy (same as the loopback stream's): a stale cached
# device handle or a transiently busy device usually clears within seconds.
MIC_OPEN_ATTEMPTS = 5
_OPEN_RETRY_DELAY_S = 2.0

PREROLL_S = 0.5  # audio kept from before a subscriber attaches

FrameCallback = Callable[[np.ndarray], None]


def _resolve_wasapi_input(name: str) -> tuple[int | None, int]:
    """Resolve a configured mic name to (sounddevice index, native sample rate).

    Tries the configured name, then the default WASAPI input — falling back
    to PortAudio's own default at 44.1 kHz only if nothing resolves.
    """
    from hearsay.audio import devices

    dev = devices.resolve_input_device(name)
    if dev is None and name:
        log.warning("Configured microphone %r not found; using default input", name)
    if dev is None:
        dev = devices.get_default_input_device()
    if dev is None:
        log.warning("No input device resolved; using PortAudio default at 44100Hz")
        return None, 44100
    index = dev.index if (dev.index is not None and dev.index >= 0) else None
    log.info("Microphone: %s (sd index=%s, rate=%d)", dev.name, index, dev.sample_rate)
    return index, dev.sample_rate


class _PreRoll:
    """Ring buffer holding the most recent ``capacity`` samples."""

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._blocks: deque[np.ndarray] = deque()
        self._size = 0

    def append(self, block: np.ndarray) -> None:
        self._blocks.append(block)
        self._size += len(block)
        while self._blocks and self._size - len(self._blocks[0]) >= self._capacity:
            self._size -= len(self._blocks.popleft())

    def snapshot(self) -> np.ndarray:
        if not self._blocks:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(self._blocks)[-self._capacity:]

    def clear(self) -> None:
        self._blocks.clear()
        self._size = 0


class _CommandThread(StoppableThread):
    """Runs submitted callables one at a time, resolving their futures.

    stop() only raises the stop flag (so in-progress retries give up); the
    thread keeps draining commands until finish() queues the end sentinel.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name=name)
        self._commands: queue.Queue = queue.Queue()

    def submit(self, fn: Callable[[], Any]) -> Future:
        future: Future = Future()
        self._commands.put((fn, future))
        return future

    def finish(self) -> None:
        self._commands.put(None)

    def run(self) -> None:
        while True:
            item = self._commands.get()
            if item is None:
                break
            fn, future = item
            try:
                future.set_result(fn())
            except Exception as exc:
                log.error("Mic service command failed", exc_info=True)
                future.set_exception(exc)
        # Commands that raced in behind finish() never run: resolve them as
        # "not open" so nobody waits on them forever.
        while True:
            try:
                item = self._commands.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                item[1].set_result(False)


class MicService:
    """The app's single microphone stream.

    Opened once at app start and kept open for the app's lifetime — unless
    *release_when_idle* is set, in which case the stream is opened only while
    a user holds it (``acquire()``/``release()``: push-to-talk capture, a
    session) and closed again when the last one lets go. Captured
    audio is resampled to 16 kHz mono float32 and handed to every subscriber
    (a session's recorder, push-to-talk capture). The last PREROLL_S of
    audio is kept so a new subscriber can start slightly in the past.

    All stream operations (open, start, close, PortAudio re-init) run on one
    owner thread. That keeps sounddevice's COM/PortAudio state off the
    session recorder's thread, which opens the loopback stream through
    PyAudioWPatch — mixing the two libraries on one thread conflicts.

    Args:
        device_name: Configured mic name ("" = system default).
        sd_module: sounddevice module (injectable for tests).
        resolve_device: Maps a device name to (sounddevice index, sample rate).
        retry_delay_s: Pause between failed open attempts.
        release_when_idle: Keep the stream closed while nobody has acquired it.
    """

    def __init__(
        self,
        device_name: str = "",
        *,
        sd_module: Any = None,
        resolve_device: Callable[[str], tuple[int | None, int]] | None = None,
        retry_delay_s: float = _OPEN_RETRY_DELAY_S,
        release_when_idle: bool = False,
    ) -> None:
        self._device_name = device_name
        self._sd = sd_module
        self._resolve = resolve_device or _resolve_wasapi_input
        self._retry_delay_s = retry_delay_s

        self._lock = threading.Lock()
        self._subscribers: dict[int, FrameCallback] = {}
        self._next_token = 0
        self._preroll = _PreRoll(int(PREROLL_S * SAMPLE_RATE))

        self._stream: Any = None
        # True while reopen() swaps devices: subscribers stay attached and the
        # stream is about to come back, so it must not read as dead.
        self._swapping = False
        self._thread: _CommandThread | None = None
        # Owner-thread state: how many users hold the mic (acquire/release),
        # and whether the stream closes when that count drops to zero.
        self._release_when_idle = release_when_idle
        self._users = 0

    # ── Lifecycle ──────────────────────────────────────────────────

    def start(self) -> Future:
        """Start the owner thread and begin opening the stream (non-blocking).

        Returns the open's future (True once the stream is running). With
        release_when_idle and no users, nothing opens and it resolves False.
        """
        if self._thread is None:
            self._thread = _CommandThread(name="MicService")
            self._thread.start()
        return self._submit(self._open_unless_idle)

    def stop(self, timeout: float = 5.0) -> None:
        """Close the stream and end the owner thread."""
        thread = self._thread
        if thread is None:
            return
        thread.stop()  # abort any open retry in progress
        done = thread.submit(self._close_stream)
        thread.finish()
        try:
            done.result(timeout=timeout)
        except Exception:
            log.warning("Mic service did not close cleanly", exc_info=True)
        thread.join(timeout=timeout)
        self._thread = None
        self._users = 0

    def ensure_open(self) -> Future:
        """Open the stream if it isn't running. Resolves to True when open."""
        return self._submit(self._open_if_needed)

    def reopen(self, device_name: str | None = None, refresh_devices: bool = False) -> Future:
        """Swap to *device_name* (or re-open the current one).

        Subscribers stay attached and resume receiving from the new stream.
        With *refresh_devices*, PortAudio re-enumerates first — needed after a
        device was plugged in or removed, or the name would resolve against
        the stale list (silently falling back to the default mic).
        Resolves to True when the new stream is open.
        """
        def swap() -> bool:
            if device_name is not None:
                self._device_name = device_name
            if self._idle_closed():
                self._close_stream()
                if refresh_devices:
                    self._reinitialize_sounddevice(self._sd_module())
                return True  # nothing to reopen; the next acquire() opens it
            self._swapping = True
            try:
                self._close_stream()
                if refresh_devices:
                    self._reinitialize_sounddevice(self._sd_module())
                return self._open_with_retry()
            finally:
                self._swapping = False
        return self._submit(swap)

    def acquire(self) -> Future:
        """Register a user of the mic and open the stream if needed.

        Pair every call with release(). Resolves to True when open.
        """
        def do_acquire() -> bool:
            self._users += 1
            return self._open_if_needed()
        return self._submit(do_acquire)

    def release(self) -> Future:
        """Drop a user registered by acquire(); with release_when_idle, the
        stream closes when the last user lets go."""
        def do_release() -> None:
            self._users = max(0, self._users - 1)
            if self._idle_closed():
                self._close_stream()
                log.info("Microphone released (idle)")
        return self._submit(do_release)

    def set_release_when_idle(self, enabled: bool) -> Future:
        """Change the idle policy: close the idle stream now, or open it."""
        def apply() -> bool:
            self._release_when_idle = enabled
            if self._idle_closed():
                self._close_stream()
                return False
            return self._open_if_needed()
        return self._submit(apply)

    @property
    def release_when_idle(self) -> bool:
        return self._release_when_idle

    @property
    def device_name(self) -> str:
        return self._device_name

    def is_active(self) -> bool:
        """True while the stream runs — or is being swapped by reopen()."""
        if self._swapping:
            return True
        stream = self._stream
        if stream is None:
            return False
        try:
            return bool(getattr(stream, "active", True))
        except Exception:
            return False

    # ── Subscribers ────────────────────────────────────────────────

    def subscribe(self, callback: FrameCallback, include_preroll: bool = False) -> int:
        """Attach *callback*; it receives every frame captured from now on.

        With include_preroll, the last PREROLL_S of audio is delivered first,
        with no gap or overlap before the live frames. Callbacks run on the
        audio thread and must be quick. Returns a token for unsubscribe().
        """
        with self._lock:
            if include_preroll:
                pre = self._preroll.snapshot()
                if len(pre):
                    callback(pre)
            token = self._next_token
            self._next_token += 1
            self._subscribers[token] = callback
            return token

    def unsubscribe(self, token: int) -> None:
        with self._lock:
            self._subscribers.pop(token, None)

    def _deliver(self, mono: np.ndarray) -> None:
        with self._lock:
            self._preroll.append(mono)
            targets = list(self._subscribers.values())
        for callback in targets:
            try:
                callback(mono)
            except Exception:
                log.error("Mic subscriber failed", exc_info=True)

    # ── Owner thread ───────────────────────────────────────────────

    def _submit(self, fn: Callable[[], Any]) -> Future:
        if self._thread is None:
            future: Future = Future()
            future.set_exception(RuntimeError("MicService is not started"))
            return future
        return self._thread.submit(fn)

    def _stopping(self) -> bool:
        return self._thread is None or self._thread.stopped()

    def _sd_module(self) -> Any:
        if self._sd is None:
            import sounddevice as sd
            self._sd = sd
        return self._sd

    def _idle_closed(self) -> bool:
        """Owner thread: True when the stream should stay closed right now."""
        return self._release_when_idle and self._users == 0

    def _open_unless_idle(self) -> bool:
        if self._idle_closed():
            return False
        return self._open_if_needed()

    def _open_if_needed(self) -> bool:
        if self.is_active():
            return True
        self._close_stream()  # a dead stream (device vanished) is replaced
        return self._open_with_retry()

    def _open_with_retry(self) -> bool:
        """Open *and start* the stream, recovering from a stale audio backend.

        The device list PortAudio caches when the process starts can go stale if
        a device changes state mid-run — a USB webcam that sleeps or is re-seated,
        or the app having started while the device was briefly unavailable. That
        surfaces as a PaErrorCode -9999 "Unanticipated host error" when the stream
        *starts* (not when it opens), and it persists until PortAudio
        re-enumerates. So on each failed attempt we terminate + re-initialize
        sounddevice's PortAudio, re-resolve the device (its index may change), and
        retry — letting the app self-heal instead of needing a manual restart.
        """
        sd = self._sd_module()
        for attempt in range(1, MIC_OPEN_ATTEMPTS + 1):
            if self._stopping():
                return False
            stream = None
            try:
                index, rate = self._resolve(self._device_name)
                stream = sd.InputStream(
                    device=index,
                    samplerate=rate,
                    channels=1,  # PortAudio/WASAPI downmixes multi-channel mics
                    dtype="float32",
                    callback=self._make_callback(rate),
                )
                stream.start()  # a stale device handle raises -9999 here, not on open
                self._stream = stream
                return True
            except Exception as exc:
                log.warning(
                    "Opening microphone stream failed (attempt %d/%d): %s",
                    attempt, MIC_OPEN_ATTEMPTS, exc,
                )
                if stream is not None:
                    self._close_sd_stream(stream)
                if attempt < MIC_OPEN_ATTEMPTS:
                    self._reinitialize_sounddevice(sd)
                    if self._thread is None or self._thread.wait(timeout=self._retry_delay_s):
                        return False
        log.error("Could not open microphone stream after %d attempts", MIC_OPEN_ATTEMPTS)
        return False

    def _make_callback(self, rate: int) -> Callable:
        def callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            try:
                self._deliver(resample(indata.copy(), rate, 1))
            except Exception:
                log.error("Error in mic callback", exc_info=True)
        return callback

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            self._close_sd_stream(stream)
        with self._lock:
            self._preroll.clear()  # never splice pre-roll across streams/devices

    @staticmethod
    def _reinitialize_sounddevice(sd: Any) -> None:
        """Terminate + re-init sounddevice's PortAudio to refresh the device list."""
        try:
            sd._terminate()
            sd._initialize()
            log.info("Re-initialized audio backend to refresh the device list")
        except Exception:
            log.warning("Could not re-initialize audio backend", exc_info=True)

    @staticmethod
    def _close_sd_stream(stream: Any) -> None:
        """Stop and close a sounddevice stream."""
        try:
            stream.stop()
        except Exception:
            log.debug("sounddevice stream stop failed", exc_info=True)
        try:
            stream.close()
        except Exception:
            log.debug("sounddevice stream close failed", exc_info=True)
