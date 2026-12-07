"""TranscriptionWorker: one app-lifetime thread that owns the Whisper engine.

The engine is loaded once when the worker starts and stays loaded for the
app's lifetime. Work arrives as jobs on a priority queue — anything with a
``priority`` (lower runs first) and a ``run(engine)`` method; jobs of equal
priority run FIFO. A job may also define ``dropped()``, called instead of
``run`` when the job can't run (no engine loaded, worker stopping).

Recording sessions talk to the worker through a ``WorkerSession``: it
submits the recorder's final utterances as FINAL-priority jobs (FIFO), keeps
the recent system text its time-overlap echo guard needs, and delivers
source-tagged ``TranscriptionResult``s only to that session's result queue.

In-progress partial utterances (Both mode) never delay finals: each source
keeps only its latest partial, run by at most one PARTIAL-priority job, so it
waits while any final is queued; a partial whose source has had a final
submitted since is stale and dropped without transcribing.
"""

from __future__ import annotations

import difflib
import itertools
import logging
import queue
import string
import threading
import time
from typing import Any, Callable, Protocol

from hearsay.audio.segmenter import Utterance
from hearsay.constants import (
    AUDIO_SOURCE_MIC,
    AUDIO_SOURCE_SYSTEM,
    ECHO_OVERLAP_TOLERANCE_S,
)
from hearsay.transcription.engine import TranscriptionResult
from hearsay.utils.threading_utils import StoppableThread

log = logging.getLogger(__name__)

PRIORITY_CONTROL = 0  # engine reload
PRIORITY_PTT = 1
PRIORITY_FINAL = 2
PRIORITY_PARTIAL = 3


class Job(Protocol):
    """Unit of work for the worker. ``dropped()`` is optional."""

    priority: int

    def run(self, engine: Any) -> None: ...


class TranscriptionWorker(StoppableThread):
    """App-lifetime daemon thread that owns the TranscriptionEngine.

    Args:
        engine: TranscriptionEngine (not yet loaded; the worker loads it).
        on_loaded: Called from the worker thread after a successful load.
        on_load_failed: Called from the worker thread with the exception
            when a load fails. The worker keeps running; jobs that need the
            engine are dropped (logged) until a successful ``reload()``.
    """

    _POLL_S = 0.2

    def __init__(
        self,
        engine: Any,
        on_loaded: Callable[[], None] | None = None,
        on_load_failed: Callable[[Exception], None] | None = None,
    ) -> None:
        super().__init__(name="TranscriptionWorker")
        self._engine = engine
        self._loaded = False
        self._on_loaded = on_loaded
        self._on_load_failed = on_load_failed
        self._jobs: queue.PriorityQueue = queue.PriorityQueue()
        self._seq = itertools.count()
        self._submit_lock = threading.Lock()
        self._accepting = True

    # -- public API ---------------------------------------------------------

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def engine(self) -> Any:
        return self._engine

    def submit(self, job: Job) -> None:
        """Queue *job*. Safe from any thread; dropped if the worker has stopped."""
        with self._submit_lock:
            if self._accepting:
                self._jobs.put((job.priority, next(self._seq), job))
                return
        _drop(job, "worker stopped")

    def reload(self, engine: Any) -> None:
        """Swap in *engine* (top priority): unload the old one, load the new one."""
        self.submit(_ReloadJob(self, engine))

    def open_session(self, result_queue: queue.Queue, echo_guard: bool = True) -> WorkerSession:
        """A new session; *echo_guard* is off on a headset (see WorkerSession)."""
        return WorkerSession(self, result_queue, echo_guard=echo_guard)

    # -- thread body --------------------------------------------------------

    def run(self) -> None:
        log.info("TranscriptionWorker started")
        self._load(self._engine)
        while not self.stopped():
            try:
                _, _, job = self._jobs.get(timeout=self._POLL_S)
            except queue.Empty:
                continue
            self._run_job(job)

        with self._submit_lock:
            self._accepting = False
        while True:
            try:
                _, _, job = self._jobs.get_nowait()
            except queue.Empty:
                break
            _drop(job, "worker stopped")
        self._unload()
        log.info("TranscriptionWorker stopped")

    def _run_job(self, job: Job) -> None:
        if getattr(job, "needs_engine", True) and not self._loaded:
            log.error("No transcription model loaded; dropping %s", type(job).__name__)
            _drop(job, "no model loaded")
            return
        try:
            job.run(self._engine)
        except Exception:
            log.error("Transcription job %s failed", type(job).__name__, exc_info=True)

    def _load(self, engine: Any) -> None:
        self._engine = engine
        try:
            engine.load()
        except Exception as exc:
            log.error("Failed to load transcription model", exc_info=True)
            _call_safely(self._on_load_failed, exc)
            return
        self._loaded = True
        _call_safely(self._on_loaded)

    def _unload(self) -> None:
        if not self._loaded:
            return
        self._loaded = False
        try:
            self._engine.unload()
        except Exception:
            log.warning("Engine unload failed", exc_info=True)

    def _swap_engine(self, engine: Any) -> None:
        self._unload()
        self._load(engine)


class _ReloadJob:
    priority = PRIORITY_CONTROL
    needs_engine = False

    def __init__(self, worker: TranscriptionWorker, engine: Any) -> None:
        self._worker = worker
        self._engine = engine

    def run(self, engine: Any) -> None:
        self._worker._swap_engine(self._engine)


def _drop(job: Any, reason: str) -> None:
    dropped = getattr(job, "dropped", None)
    if dropped is not None:
        try:
            dropped()
        except Exception:
            log.warning("Job drop hook failed (%s)", reason, exc_info=True)


def _tag_segments(result: TranscriptionResult, source: str) -> list[dict]:
    """The result's non-empty segments, each tagged with its capture source."""
    return [{**seg, "source": source} for seg in result.segments if seg["text"].strip()]


def _call_safely(callback: Callable | None, *args: Any) -> None:
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:
        log.error("Worker callback failed", exc_info=True)


class WorkerSession:
    """One recording session's view of the worker.

    Holds the session's result queue and the recent system-audio text the
    echo guard compares mic utterances against, so nothing bleeds across
    sessions.
    """

    _MIN_ECHO_WORDS = 4    # minimum length before a mic segment can be dropped as echo
    _ECHO_MATCH_RATIO = 0.8  # fraction of mic words matching system text => echo
    _SYSTEM_HISTORY_S = 60.0  # how far back system text is kept for the echo guard

    def __init__(
        self, worker: TranscriptionWorker, result_queue: queue.Queue, echo_guard: bool = True,
    ) -> None:
        self._worker = worker
        self._result_queue = result_queue
        # Off on a headset: no speaker audio reaches the mic, so a mic
        # utterance that repeats remote words is the user's own speech.
        self._echo_guard = echo_guard
        # Transcribed system utterances: (wall_start, wall_end, normalized words)
        self._system_history: list[tuple[float, float, list[str]]] = []
        self._cond = threading.Condition()
        self._pending = 0
        self._submitted = 0
        self._closed = False
        # Partials, per source: the latest one not yet run, the count of
        # finals submitted (a partial taken before a later final is stale),
        # and whether a partial is on screen (an empty final must clear it).
        self._latest_partial: dict[str, tuple[Utterance, int]] = {}
        self._finals_by_source: dict[str, int] = {}
        self._partial_shown: set[str] = set()

    def set_echo_guard(self, enabled: bool) -> None:
        """Turn the echo guard on (speakers) or off (headset). Applies to
        utterances submitted from now on — ones already queued were captured
        on the previous output and keep its setting."""
        with self._cond:
            self._echo_guard = enabled

    def submit_utterance(self, utterance: Utterance) -> None:
        """Queue one utterance for transcription. Safe from any thread.

        Final utterances run FIFO, so a system utterance submitted before a
        mic utterance is transcribed (and visible to the echo guard) first.
        A partial (``final=False``) replaces any partial of its source still
        waiting, and runs only when no final is queued.
        """
        source = utterance.source
        with self._cond:
            if self._closed:
                if utterance.final:
                    log.warning("Session closed; ignoring a %s utterance", source)
                return
            if not utterance.final:
                queued = source in self._latest_partial
                self._latest_partial[source] = (utterance, self._finals_by_source.get(source, 0))
                if queued:
                    return  # the waiting job will pick up this newer partial
                self._pending += 1
                job: Job = _PartialJob(self, source)
            else:
                self._finals_by_source[source] = self._finals_by_source.get(source, 0) + 1
                self._pending += 1
                job = _UtteranceJob(self, utterance, self._submitted, self._echo_guard)
                self._submitted += 1
        self._worker.submit(job)

    def close(self, timeout: float = 60.0) -> bool:
        """Stop accepting work and wait for this session's queued and in-flight
        jobs to finish. The worker keeps running. True if fully drained."""
        deadline = time.monotonic() + timeout
        with self._cond:
            self._closed = True
            while self._pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
        return True

    def _job_done(self) -> None:
        with self._cond:
            self._pending -= 1
            self._cond.notify_all()

    # -- utterance processing -----------------------------------------------

    def _process_partial(self, engine: Any, source: str) -> None:
        """Transcribe *source*'s latest partial unless a final superseded it."""
        with self._cond:
            utterance, finals_seen = self._latest_partial.pop(source)
            if self._closed or self._finals_by_source.get(source, 0) != finals_seen:
                return
        # Greedy: a partial is replaced anyway, and while it runs a final
        # that arrives must wait, so it should be as quick as possible.
        result = engine.transcribe(utterance.audio, vad_filter=False, beam_size=1)
        segments = _tag_segments(result, source)
        with self._cond:
            if self._finals_by_source.get(source, 0) != finals_seen:
                return  # a final arrived while this ran; it supersedes the partial
        if not segments:
            return
        text = " ".join(s["text"].strip() for s in segments)
        log.debug("Partial (%s, %.1fs audio): %s", source, utterance.duration, text[:80])
        self._partial_shown.add(source)
        self._result_queue.put(TranscriptionResult(
            text=text,
            segments=segments,
            language=result.language or "en",
            language_probability=result.language_probability,
            chunk_index=-1,
            window_start=utterance.wall_start,
            is_partial=True,
            source=source,
        ))

    def _forget_partial(self, source: str) -> None:
        """Its job was dropped (no model / worker stopping): nothing will run it."""
        with self._cond:
            self._latest_partial.pop(source, None)

    def _clear_partial(self, source: str) -> None:
        """A final for *source* produced no text: clear its partial on screen."""
        if source in self._partial_shown:
            self._partial_shown.discard(source)
            self._result_queue.put(TranscriptionResult(
                text="", segments=[], language="", language_probability=0.0,
                chunk_index=-1, is_partial=True, source=source,
            ))

    def _process_utterance(
        self, engine: Any, utterance: Utterance, index: int, echo_guard: bool = True,
    ) -> None:
        """Transcribe one utterance and enqueue a source-tagged result."""
        if utterance.dictation is not None:
            self._place_dictation(utterance, index)
            return
        source = utterance.source
        delivered = False
        try:
            t0 = time.perf_counter()
            # Already cut at pauses by the segmenter: Whisper's own VAD would
            # only trim the padding the segmenter deliberately kept.
            result = engine.transcribe(utterance.audio, chunk_index=index, vad_filter=False)
            segments = _tag_segments(result, source)

            if source == AUDIO_SOURCE_SYSTEM and segments:
                self._remember_system(utterance, result.text)
            elif source == AUDIO_SOURCE_MIC and segments and echo_guard:
                system_words = self._overlapping_system_words(utterance)
                if system_words:
                    segments = [
                        seg for seg in segments
                        if not self._is_echo(seg["text"], system_words)
                    ]

            elapsed = time.perf_counter() - t0
            text = " ".join(s["text"].strip() for s in segments)
            log.info(
                "Utterance %d (%s, %.1fs audio) transcribed in %.1fs: %s",
                index,
                source,
                utterance.duration,
                elapsed,
                text[:80] if text else "(empty)",
            )
            if not segments:
                return

            self._result_queue.put(TranscriptionResult(
                text=text,
                segments=segments,
                language=result.language or "en",
                language_probability=result.language_probability,
                chunk_index=index,
                window_start=utterance.wall_start,
                source=source,
            ))
            self._partial_shown.discard(source)
            delivered = True
        except Exception:
            log.error("Transcription failed for utterance %d", index, exc_info=True)
        finally:
            if not delivered:
                self._clear_partial(source)

    def _place_dictation(self, utterance: Utterance, index: int) -> None:
        """Put a push-to-talk dictation into the session's results.

        It was transcribed once already, by its top-priority DictationJob —
        queued before this job, so its text is final here. Never echo-checked:
        the user chose to dictate it.
        """
        text = (utterance.dictation.text or "").strip()
        if not text:
            log.info("Dictation %d produced no text; nothing to place", index)
            self._clear_partial(utterance.source)
            return
        log.info("Dictation %d placed at %.1fs (%d chars)", index, utterance.wall_start, len(text))
        self._result_queue.put(TranscriptionResult(
            text=text,
            segments=[{"start": 0.0, "end": utterance.duration, "text": text,
                       "source": utterance.source}],
            language="",
            language_probability=0.0,
            chunk_index=index,
            window_start=utterance.wall_start,
            dictated=True,
            source=utterance.source,
        ))
        self._partial_shown.discard(utterance.source)

    def _remember_system(self, utterance: Utterance, text: str) -> None:
        words = self._normalized_words(text)
        if not words:
            return
        self._system_history.append((utterance.wall_start, utterance.wall_end, words))
        horizon = utterance.wall_end - self._SYSTEM_HISTORY_S
        self._system_history = [h for h in self._system_history if h[1] >= horizon]

    def _overlapping_system_words(self, utterance: Utterance) -> list[str]:
        """System words from utterances whose span overlaps *utterance* (±tolerance)."""
        lo = utterance.wall_start - ECHO_OVERLAP_TOLERANCE_S
        hi = utterance.wall_end + ECHO_OVERLAP_TOLERANCE_S
        words: list[str] = []
        for start, end, sys_words in sorted(self._system_history):
            if start <= hi and end >= lo:
                words.extend(sys_words)
        return words

    @staticmethod
    def _normalize(word: str) -> str:
        """Strip leading/trailing punctuation for comparison."""
        return word.strip(string.punctuation)

    @classmethod
    def _normalized_words(cls, text: str) -> list[str]:
        return [w for w in (cls._normalize(t).lower() for t in text.split()) if w]

    def _is_echo(self, text: str, system_words: list[str]) -> bool:
        """True if *text* mostly repeats overlapping system audio.

        Without headphones the microphone picks up the speakers, so remote
        speech shows up a second time on the mic stream — usually with
        small recognition differences ("fox" heard as "box"), so matching
        is fuzzy: if >= _ECHO_MATCH_RATIO of the mic segment's words match
        the system text in order, it is treated as echo. Short segments
        (< _MIN_ECHO_WORDS words) are never dropped so genuine brief
        replies like "yes, exactly" survive.
        """
        words = self._normalized_words(text)
        if len(words) < self._MIN_ECHO_WORDS or not system_words:
            return False
        matcher = difflib.SequenceMatcher(None, words, system_words, autojunk=False)
        matched = sum(block.size for block in matcher.get_matching_blocks())
        if matched / len(words) >= self._ECHO_MATCH_RATIO:
            log.debug("Dropped mic echo segment: %s", text[:60])
            return True
        return False


class _UtteranceJob:
    """One utterance for one session (FINAL priority)."""

    priority = PRIORITY_FINAL

    def __init__(
        self, session: WorkerSession, utterance: Utterance, index: int, echo_guard: bool,
    ) -> None:
        self._session = session
        self._utterance = utterance
        self._index = index
        self._echo_guard = echo_guard

    def run(self, engine: Any) -> None:
        try:
            self._session._process_utterance(
                engine, self._utterance, self._index, self._echo_guard)
        finally:
            self._session._job_done()

    def dropped(self) -> None:
        log.error("Dropped utterance %d: transcription unavailable", self._index)
        self._session._job_done()


class _PartialJob:
    """Transcribe one source's latest partial (PARTIAL priority, display only)."""

    priority = PRIORITY_PARTIAL

    def __init__(self, session: WorkerSession, source: str) -> None:
        self._session = session
        self._source = source

    def run(self, engine: Any) -> None:
        try:
            self._session._process_partial(engine, self._source)
        finally:
            self._session._job_done()

    def dropped(self) -> None:
        self._session._forget_partial(self._source)
        self._session._job_done()
