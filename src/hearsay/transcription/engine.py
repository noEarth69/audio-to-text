"""TranscriptionEngine: wraps faster-whisper for inference."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from hearsay.constants import DEFAULT_BEAM_SIZE
from hearsay.utils.paths import get_models_dir

log = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    """Result from transcribing one utterance (or other audio clip)."""

    text: str
    segments: list[dict]  # [{start, end, text, source?}, ...]
    language: str
    language_probability: float
    chunk_index: int
    window_start: float = 0.0  # wall-clock start of the audio, seconds since recording started
    is_partial: bool = False  # in-progress text, superseded by a final; never written
    dictated: bool = False  # push-to-talk dictation rather than session audio
    # Capture source of a session result ('system'/'microphone'); "" otherwise.
    # A partial with no text clears that source's shown partial.
    source: str = ""


class TranscriptionEngine:
    """Wraps faster-whisper WhisperModel for inference."""

    def __init__(
        self,
        model_name: str = "small.en",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "en",
        vad_filter: bool = True,
        beam_size: int = DEFAULT_BEAM_SIZE,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.vad_filter = vad_filter
        # Read on every transcribe() call, so assigning a new value takes
        # effect on the next job without reloading the model.
        self.beam_size = beam_size
        self._model = None

    def load(self) -> None:
        """Load the Whisper model into memory."""
        from faster_whisper import WhisperModel

        log.info(
            "Loading model '%s' (device=%s, compute=%s)",
            self.model_name,
            self.device,
            self.compute_type,
        )
        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            download_root=str(get_models_dir()),
        )
        log.info("Model loaded successfully")

    def transcribe(
        self,
        audio: np.ndarray,
        chunk_index: int = 0,
        vad_filter: bool | None = None,
        beam_size: int | None = None,
    ) -> TranscriptionResult:
        """Transcribe a float32 16kHz mono audio array.

        Args:
            audio: Audio data as float32 numpy array at 16kHz.
            chunk_index: Index of this chunk (for ordering).
            vad_filter: Override the engine's Whisper VAD setting for this
                call (None = use ``self.vad_filter``). Session utterances are
                already cut at pauses, so they pass False; push-to-talk
                passes True.
            beam_size: Override the engine's beam size for this call (None =
                ``self.beam_size``). Partials pass 1: greedy is fastest.

        Returns:
            TranscriptionResult with text and segment details.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        segments_iter, info = self._model.transcribe(
            audio,
            beam_size=max(1, int(self.beam_size if beam_size is None else beam_size)),
            # Each job is independent audio; carrying the previous text
            # forward only invites repetition loops across utterances.
            condition_on_previous_text=False,
            language=self.language if self.language else None,
            vad_filter=self.vad_filter if vad_filter is None else vad_filter,
            vad_parameters={"min_silence_duration_ms": 500},
        )

        segments = []
        texts = []
        for seg in segments_iter:
            segments.append({
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
            })
            texts.append(seg.text.strip())

        full_text = " ".join(texts)
        log.debug(
            "Chunk %d: %d segments, lang=%s (%.2f), text=%s",
            chunk_index,
            len(segments),
            info.language,
            info.language_probability,
            full_text[:100],
        )

        return TranscriptionResult(
            text=full_text,
            segments=segments,
            language=info.language,
            language_probability=info.language_probability,
            chunk_index=chunk_index,
        )

    def unload(self) -> None:
        """Free model memory."""
        self._model = None
        log.info("Model unloaded")
