"""TranscriptionWorker: one app-lifetime thread that owns the Whisper engine.

The engine is loaded once when the worker starts and stays loaded for the
app's lifetime. Work arrives as jobs on a priority queue — anything with a
``priority`` (lower runs first) and a ``run(engine)`` method; jobs of equal
priority run FIFO. A job may also define ``dropped()``, called instead of
``run`` when the job can't run (no engine loaded, worker stopping).

Recording sessions talk to the worker through a ``WorkerSession``: it
submits the recorder's windows as FINAL-priority jobs, keeps that session's
per-source dedup state, and delivers merged, source-tagged
``TranscriptionResult``s only to that session's result queue.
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

from hearsay.audio.recorder import AudioChunk
from hearsay.constants import AUDIO_SOURCE_MIC, AUDIO_SOURCE_SYSTEM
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

    def open_session(self, result_queue: queue.Queue) -> WorkerSession:
        return WorkerSession(self, result_queue)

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


def _call_safely(callback: Callable | None, *args: Any) -> None:
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:
        log.error("Worker callback failed", exc_info=True)


class WorkerSession:
    """One recording session's view of the worker.

    Holds the session's per-source overlap-dedup state and result queue,
    so nothing bleeds across sessions.
    """

    _TAIL_WORD_COUNT = 15  # words kept from previous chunk for overlap matching
    _MIN_MATCH_WORDS = 2   # minimum overlap length to avoid false positives
    _MIN_ECHO_WORDS = 4    # minimum length before a mic segment can be dropped as echo
    _ECHO_MATCH_RATIO = 0.8  # fraction of mic words matching system text => echo

    def __init__(self, worker: TranscriptionWorker, result_queue: queue.Queue) -> None:
        self._worker = worker
        self._result_queue = result_queue
        self._prev_tails: dict[str, list[str]] = {}  # source -> tail words
        self._cond = threading.Condition()
        self._pending = 0
        self._closed = False

    def submit_window(self, chunk: AudioChunk) -> None:
        """Queue one recorder window for transcription. Safe from any thread."""
        with self._cond:
            if self._closed:
                log.warning("Session closed; ignoring chunk %d", chunk.index)
                return
            self._pending += 1
        self._worker.submit(_WindowJob(self, chunk))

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

    # -- window processing --------------------------------------------------

    def _process_window(self, engine: Any, chunk: AudioChunk) -> None:
        """Transcribe each source in one window and enqueue a merged result."""
        try:
            t0 = time.perf_counter()
            tagged_segments: list[dict] = []
            language: str | None = None
            language_probability = 0.0
            system_words: list[str] = []

            for source, audio in chunk.parts.items():
                result = engine.transcribe(audio, chunk_index=chunk.index)
                if not result.text:
                    continue
                if language is None:
                    language = result.language
                    language_probability = result.language_probability

                original_words = result.text.split()
                prev_tail = self._prev_tails.get(source, [])
                if prev_tail:
                    result = self._deduplicate(result, prev_tail)
                self._prev_tails[source] = original_words[-self._TAIL_WORD_COUNT:]
                if not result.text:
                    continue

                segments = [{**seg, "source": source} for seg in result.segments]
                if source == AUDIO_SOURCE_MIC and system_words:
                    segments = [
                        seg for seg in segments
                        if not self._is_echo(seg["text"], system_words)
                    ]
                if source == AUDIO_SOURCE_SYSTEM:
                    system_words = self._normalized_words(result.text)
                tagged_segments.extend(segments)

            elapsed = time.perf_counter() - t0
            tagged_segments = [s for s in tagged_segments if s["text"].strip()]
            tagged_segments.sort(key=lambda s: s["start"])
            merged_text = " ".join(s["text"].strip() for s in tagged_segments)

            log.info(
                "Chunk %d transcribed in %.1fs: %s",
                chunk.index,
                elapsed,
                merged_text[:80] if merged_text else "(empty)",
            )
            if not tagged_segments:
                return

            self._result_queue.put(TranscriptionResult(
                text=merged_text,
                segments=tagged_segments,
                language=language or "en",
                language_probability=language_probability,
                chunk_index=chunk.index,
                window_start=chunk.window_start,
            ))
        except Exception:
            log.error("Transcription failed for chunk %d", chunk.index, exc_info=True)

    @staticmethod
    def _normalize(word: str) -> str:
        """Strip leading/trailing punctuation for comparison."""
        return word.strip(string.punctuation)

    @classmethod
    def _normalized_words(cls, text: str) -> list[str]:
        return [w for w in (cls._normalize(t).lower() for t in text.split()) if w]

    def _is_echo(self, text: str, system_words: list[str]) -> bool:
        """True if *text* mostly repeats this window's system audio.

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

    def _deduplicate(
        self,
        result: TranscriptionResult,
        prev_tail: list[str],
    ) -> TranscriptionResult:
        """Remove overlapping prefix from *result* that duplicates the tail of the previous chunk."""
        new_words = result.text.split()
        if len(new_words) < self._MIN_MATCH_WORDS:
            return result

        # Find the longest prefix of new_words that matches a suffix of prev_tail.
        best = 0
        for length in range(self._MIN_MATCH_WORDS, min(len(prev_tail), len(new_words)) + 1):
            suffix = prev_tail[-length:]
            prefix = new_words[:length]
            tail = [self._normalize(w).lower() for w in suffix]
            head = [self._normalize(w).lower() for w in prefix]
            # All words after the first must match exactly; the first word of the
            # new chunk may be truncated (e.g. "replaced" -> "placed") so allow a
            # suffix-of-word match when the fragment is at least 3 characters.
            first_ok = tail[0] == head[0] or (len(head[0]) >= 3 and tail[0].endswith(head[0]))
            if first_ok and tail[1:] == head[1:]:
                best = length

        if best == 0:
            return result

        stripped_words = new_words[best:]
        log.info(
            "Chunk %d: stripped %d overlapping words: %s",
            result.chunk_index,
            best,
            " ".join(new_words[:best]),
        )

        if not stripped_words:
            return TranscriptionResult(
                text="",
                segments=[],
                language=result.language,
                language_probability=result.language_probability,
                chunk_index=result.chunk_index,
            )

        # Rebuild text and trim leading segments that were fully covered by the overlap.
        new_text = " ".join(stripped_words)
        chars_removed = len(" ".join(new_words[:best])) + 1  # +1 for the space after
        trimmed_segments = []
        for seg in result.segments:
            seg_text = seg["text"]
            if chars_removed >= len(seg_text):
                chars_removed -= len(seg_text) + 1  # +1 for joining space
                continue
            if chars_removed > 0:
                seg = {**seg, "text": seg_text[chars_removed:].lstrip()}
                chars_removed = 0
            trimmed_segments.append(seg)

        return TranscriptionResult(
            text=new_text,
            segments=trimmed_segments if trimmed_segments else result.segments,
            language=result.language,
            language_probability=result.language_probability,
            chunk_index=result.chunk_index,
        )


class _WindowJob:
    """One recorder window for one session (FINAL priority)."""

    priority = PRIORITY_FINAL

    def __init__(self, session: WorkerSession, chunk: AudioChunk) -> None:
        self._session = session
        self._chunk = chunk

    def run(self, engine: Any) -> None:
        try:
            self._session._process_window(engine, self._chunk)
        finally:
            self._session._job_done()

    def dropped(self) -> None:
        log.error("Dropped chunk %d: transcription unavailable", self._chunk.index)
        self._session._job_done()
