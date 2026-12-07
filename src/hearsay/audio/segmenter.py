"""UtteranceSegmenter: cut one source's audio stream into utterances at pauses.

Each capture source (system loopback, microphone) gets its own segmenter.
Audio is fed in arbitrary-sized 16 kHz mono blocks; the segmenter reframes it
into 512-sample (32 ms) frames, scores each frame with a speech-probability
function (Silero VAD v6, bundled with faster-whisper, by default) and runs a
small state machine:

- idle -> speech when a frame's probability reaches ``on_threshold``;
- while in speech, a frame at or above ``off_threshold`` counts as speech
  (hysteresis), anything below counts as silence;
- after ``min_silence_s`` of silence the utterance ends: it is emitted with
  ``pad_s`` of audio before the first speech frame and after the last one;
- utterances with less than ``min_speech_s`` of speech are discarded (blips);
- an utterance reaching ``max_utterance_s`` is force-cut at the lowest-energy
  frame within its last ``force_cut_window_s`` and the remainder carries on as
  the next utterance, so a speaker who never pauses still produces text.

Pure apart from the default VAD: the probability function is injectable, so
the state machine unit-tests with scripted probabilities (no ONNX runtime).

While push-to-talk holds the mic (``set_gated``), audio is dropped: the
dictation transcribes it instead. Speech before the dictation's first sample
is still emitted, so nothing is lost or transcribed twice.

With ``partial_interval_s`` set (Both mode only), the segmenter also emits
in-progress snapshots as ``Utterance(final=False)``: about every interval of
speech, the utterance so far (from its pre-pad up to the current frame),
taken on a speech frame so trailing silence never repeats one. The final
utterance follows as usual; partials are display-only.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from hearsay.constants import (
    SAMPLE_RATE,
    VAD_FORCE_CUT_WINDOW_S,
    VAD_FRAME_SAMPLES,
    VAD_MAX_UTTERANCE_S,
    VAD_MIN_SILENCE_S,
    VAD_MIN_SPEECH_S,
    VAD_OFF_THRESHOLD,
    VAD_ON_THRESHOLD,
    VAD_PAD_S,
)

if TYPE_CHECKING:
    from hearsay.dictation.push_to_talk import Dictation

log = logging.getLogger(__name__)

SpeechProb = Callable[[np.ndarray], float]

# A capture stream can stall (WASAPI loopback delivers nothing while nothing
# plays). When the wall clock runs more than this ahead of the audio received,
# the missing time is treated as silence so an utterance still ends on time.
# Comfortably above normal callback jitter so live speech is never split.
_GAP_TOLERANCE_S = 0.3


@dataclass
class Utterance:
    """One stretch of speech from one source.

    ``wall_start`` is seconds since the session started (wall clock) of the
    first sample of ``audio`` (16 kHz mono float32, padding included).
    ``final`` is False only for in-progress partial snapshots. ``dictation``
    is set for push-to-talk audio captured during a session: it was already
    transcribed (top priority) and its text is used as is.
    """

    source: str
    wall_start: float
    audio: np.ndarray
    final: bool = True
    dictation: Dictation | None = None

    @property
    def dictated(self) -> bool:
        return self.dictation is not None

    @property
    def duration(self) -> float:
        return len(self.audio) / SAMPLE_RATE

    @property
    def wall_end(self) -> float:
        return self.wall_start + self.duration


@dataclass
class _Frame:
    audio: np.ndarray
    start: float  # wall-clock seconds
    rms: float
    speech: bool


class UtteranceSegmenter:
    """Per-source streaming VAD state machine (see module docstring).

    Args:
        source: Source tag stamped on every Utterance ('system'/'microphone').
        on_utterance: Called synchronously (from ``feed``/``flush``) with each
            finished Utterance.
        speech_prob: Maps one 512-sample frame to a speech probability in
            [0, 1]. Stateful VADs are fine: frames arrive strictly in order.
            Defaults to a fresh Silero VAD (``SileroSpeechProb``).
        start_time: Wall-clock time (session seconds) of the first sample.
        partial_interval_s: Emit an in-progress ``Utterance(final=False)``
            about this often while speech continues. None (default) = never.
    """

    def __init__(
        self,
        source: str,
        on_utterance: Callable[[Utterance], None],
        speech_prob: SpeechProb | None = None,
        start_time: float = 0.0,
        on_threshold: float = VAD_ON_THRESHOLD,
        off_threshold: float = VAD_OFF_THRESHOLD,
        min_silence_s: float = VAD_MIN_SILENCE_S,
        pad_s: float = VAD_PAD_S,
        min_speech_s: float = VAD_MIN_SPEECH_S,
        max_utterance_s: float = VAD_MAX_UTTERANCE_S,
        force_cut_window_s: float = VAD_FORCE_CUT_WINDOW_S,
        partial_interval_s: float | None = None,
        sample_rate: int = SAMPLE_RATE,
        frame_samples: int = VAD_FRAME_SAMPLES,
    ) -> None:
        self.source = source
        self._on_utterance = on_utterance
        self._prob = speech_prob if speech_prob is not None else SileroSpeechProb()
        self._on = on_threshold
        self._off = off_threshold
        self._sr = sample_rate
        self._n = frame_samples
        self._frame_s = frame_samples / sample_rate

        def frames(seconds: float) -> int:
            return max(1, math.ceil(seconds * sample_rate / frame_samples - 1e-9))

        self._silence_frames = frames(min_silence_s)
        self._pad_frames = frames(pad_s)
        self._min_speech_frames = frames(min_speech_s)
        self._max_frames = frames(max_utterance_s)
        self._cut_window_frames = frames(force_cut_window_s)
        # Silence filled in for a stalled stream: enough to end an utterance.
        self._max_gap_fill = (self._silence_frames + self._pad_frames + 1) * frame_samples

        self._t = start_time  # wall time of the next frame's first sample
        self._pending = np.empty(0, dtype=np.float32)  # < one frame of audio
        self._ring: deque[_Frame] = deque(maxlen=self._pad_frames)  # pre-pad while idle
        self._frames: list[_Frame] = []  # current utterance (empty = idle)
        self._last_speech = -1  # index in _frames of the last speech frame
        self._silence_run = 0
        self._gated = False

        self._partial_interval = partial_interval_s
        self._partial_due = math.inf  # wall time the next partial is due

    # ── public API ─────────────────────────────────────────────────

    @property
    def in_utterance(self) -> bool:
        return bool(self._frames)

    @property
    def utterance_start(self) -> float | None:
        """Wall start of the in-progress utterance, or None while idle."""
        return self._frames[0].start if self._frames else None

    @property
    def clock(self) -> float:
        """Wall time up to which audio has been received."""
        return self._t + len(self._pending) / self._sr

    def set_gated(self, gated: bool, cutoff: float | None = None) -> None:
        """Start or stop dropping audio while push-to-talk owns the mic.

        Gating closes the in-progress utterance at ``cutoff`` (wall time of the
        dictation's first sample; None = keep everything received): speech
        before it is emitted as usual, audio from it onwards is discarded.
        While gated, every frame is dropped. Ungating resumes from silence,
        with no pre-pad taken from the gated audio.
        """
        if gated == self._gated:
            return
        self._gated = gated
        if gated and self._frames:
            frames = self._frames
            if cutoff is not None:
                frames = [f for f in frames if f.start + self._frame_s <= cutoff + 1e-9]
            self._reset_utterance()
            speech = [i for i, f in enumerate(frames) if f.speech]
            if speech:
                self._emit(frames[:speech[-1] + 1 + self._pad_frames])
        self._ring.clear()

    def feed(self, samples: np.ndarray, end_time: float | None = None) -> None:
        """Push captured audio. ``end_time`` (session seconds when the block's
        last sample was captured) lets the segmenter notice stream stalls; omit
        it to rely on the sample count alone."""
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if end_time is not None:
            self.advance_to(end_time - len(samples) / self._sr)
        self._pending = np.concatenate([self._pending, samples]) if len(self._pending) else samples
        self._drain_pending()

    def advance_to(self, now: float) -> None:
        """Treat any time between the received audio and ``now`` as silence.

        Call periodically with the current session time so an utterance ends
        even when its stream stops delivering audio (WASAPI loopback goes quiet
        when nothing is playing). Small lags within normal jitter are ignored.
        """
        gap = now - self.clock
        if gap <= _GAP_TOLERANCE_S:
            return
        gap_samples = int(round(gap * self._sr))
        fill = min(gap_samples, self._max_gap_fill) if self._frames else 0
        if fill:
            self._pending = np.concatenate([self._pending, np.zeros(fill, np.float32)])
            self._drain_pending()
        if len(self._pending):  # complete the partial frame so timing stays exact
            pad = self._n - len(self._pending)
            self._pending = np.concatenate([self._pending, np.zeros(pad, np.float32)])
            fill += pad
            self._drain_pending()
        skipped = gap_samples - fill
        if skipped > 0:
            # The fill above always ends an utterance, so we are idle here;
            # the pre-pad ring must not splice audio from before the gap.
            self._ring.clear()
            self._t += skipped / self._sr

    def flush(self) -> None:
        """End of stream: emit the in-progress utterance (if it holds enough speech)."""
        if len(self._pending):
            pad = self._n - len(self._pending)
            self._pending = np.concatenate([self._pending, np.zeros(pad, np.float32)])
            self._drain_pending()
        if self._frames:
            self._end_utterance()

    # ── state machine ──────────────────────────────────────────────

    def _drain_pending(self) -> None:
        n = self._n
        full = len(self._pending) // n
        for i in range(full):
            self._process(self._pending[i * n:(i + 1) * n])
        self._pending = self._pending[full * n:].copy()

    def _process(self, audio: np.ndarray) -> None:
        start = self._t
        self._t += self._frame_s
        prob = float(self._prob(audio))  # scored even when gated: keeps VAD state in step
        if self._gated:
            return
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))

        if not self._frames:
            if prob < self._on:
                self._ring.append(_Frame(audio, start, rms, False))
                return
            self._frames = list(self._ring)
            self._ring.clear()
            self._frames.append(_Frame(audio, start, rms, True))
            self._last_speech = len(self._frames) - 1
            self._silence_run = 0
            self._arm_partial(start)
            return

        speech = prob >= self._off
        self._frames.append(_Frame(audio, start, rms, speech))
        if speech:
            self._last_speech = len(self._frames) - 1
            self._silence_run = 0
        else:
            self._silence_run += 1

        if self._silence_run >= self._silence_frames:
            self._end_utterance()
        elif len(self._frames) >= self._max_frames:
            self._force_cut()
        elif speech and self._t >= self._partial_due - 1e-9:
            self._partial_due = self._t + self._partial_interval
            self._emit(self._frames, final=False)

    def _end_utterance(self) -> None:
        """Close the utterance after its last speech frame (+ post-pad)."""
        cut = min(len(self._frames), self._last_speech + 1 + self._pad_frames)
        utterance, rest = self._frames[:cut], self._frames[cut:]
        self._reset_utterance()
        self._ring.extend(rest)  # trailing silence seeds the next pre-pad
        self._emit(utterance)

    def _reset_utterance(self) -> None:
        self._frames = []
        self._last_speech = -1
        self._silence_run = 0
        self._ring.clear()
        self._partial_due = math.inf

    def _arm_partial(self, speech_start: float) -> None:
        """Schedule the first partial of an utterance whose speech began at *speech_start*."""
        if self._partial_interval is not None:
            self._partial_due = speech_start + self._partial_interval

    def _force_cut(self) -> None:
        """Split a too-long utterance at the quietest frame of its last stretch.

        Frames before the quietest one are emitted; the quietest frame starts
        the next utterance, which continues in the speech state.
        """
        window_start = max(1, len(self._frames) - self._cut_window_frames)
        k = min(range(window_start, len(self._frames)), key=lambda i: self._frames[i].rms)
        head, tail = self._frames[:k], self._frames[k:]
        log.debug("Force-cut %s utterance at %.2fs", self.source, tail[0].start)
        self._frames = tail
        speech_idx = [i for i, f in enumerate(tail) if f.speech]
        self._last_speech = speech_idx[-1] if speech_idx else -1
        self._silence_run = len(tail) - 1 - self._last_speech
        self._arm_partial(tail[0].start)
        self._emit(head)

    def _emit(self, frames: list[_Frame], final: bool = True) -> None:
        if sum(f.speech for f in frames) < self._min_speech_frames:
            return
        utterance = Utterance(
            source=self.source,
            wall_start=frames[0].start,
            audio=np.concatenate([f.audio for f in frames]),
            final=final,
        )
        try:
            self._on_utterance(utterance)
        except Exception:
            log.error("Utterance sink failed (%s)", self.source, exc_info=True)


class SileroSpeechProb:
    """Streaming Silero VAD v6 (the model bundled with faster-whisper).

    Scores one 512-sample 16 kHz frame per call, carrying the LSTM state and
    the 64-sample context between calls, as faster-whisper's batch VAD does
    across its frames.
    """

    _CONTEXT = 64

    def __init__(self) -> None:
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self._CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._context, frame.astype(np.float32, copy=False)])[None, :]
        out, self._h, self._c = self._session.run(
            None, {"input": x, "h": self._h, "c": self._c},
        )
        self._context = frame[-self._CONTEXT:].astype(np.float32, copy=True)
        return float(np.asarray(out).reshape(-1)[0])
