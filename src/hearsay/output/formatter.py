"""Timestamp and duration formatting for transcripts."""

from __future__ import annotations

import re
from datetime import datetime

from hearsay.constants import PARAGRAPH_GAP_S, SOURCE_LABELS


def format_timestamp(seconds: float) -> str:
    """Format seconds into H:MM:SS or M:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


BREAK_NONE = "none"            # very first text, no source: nothing before it
BREAK_SPACE = "space"          # continues the current paragraph
BREAK_PARAGRAPH = "paragraph"  # same source, new paragraph
BREAK_LABEL = "label"          # source switch: new paragraph with a speaker label


class ParagraphBreaks:
    """Where each piece of transcript text starts relative to the one before.

    Shared by the markdown transcript and the live view so both break the
    same way: a source switch gets a label; within a source, a
    ``PARAGRAPH_GAP_S`` pause or a push-to-talk dictation (which is its own
    paragraph, as is the speech after it) starts a new paragraph; anything
    else continues the paragraph. Times are wall-clock session seconds.
    """

    def __init__(self) -> None:
        self._last_source: str | None = None
        self._last_end: float | None = None
        self._last_dictated = False

    @property
    def last_end(self) -> float | None:
        """Wall-clock end of the last placed piece (None before the first)."""
        return self._last_end

    def peek(self, source: str | None, start: float, opens_dictation: bool = False) -> str:
        """The break a piece starting at *start* would get (state unchanged)."""
        if source and source != self._last_source:
            return BREAK_LABEL
        if self._last_end is None:
            return BREAK_NONE
        if (opens_dictation or self._last_dictated
                or start - self._last_end >= PARAGRAPH_GAP_S):
            return BREAK_PARAGRAPH
        return BREAK_SPACE

    def place(self, source: str | None, start: float, end: float,
              dictated: bool = False, opens_dictation: bool = False) -> str:
        """Record a piece and return its break (see ``peek``)."""
        kind = self.peek(source, start, opens_dictation)
        if source:
            self._last_source = source
        self._last_end = end
        self._last_dictated = dictated
        return kind


def format_live_header(source: str | None, start: float) -> str:
    """Opening of a live-view paragraph: ``[m:ss] [Label] ``."""
    ts = format_timestamp(start)
    label = SOURCE_LABELS.get(source or "")
    return f"[{ts}] [{label}] " if label else f"[{ts}] "


def format_duration(seconds: float) -> str:
    """Format a total duration like '1h 23m' or '5m 30s'."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m}m"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def make_title(prefix: str = "Transcript") -> str:
    """Generate a transcript title with current date/time."""
    now = datetime.now()
    return f"{prefix} - {now:%Y-%m-%d %H:%M}"


# --- Post-processing helpers ---

# Filler words removed for English transcripts (whole-word, case-insensitive)
_FILLER_RE = re.compile(
    r"\b(?:um|uh|er|erm|hmm)\b[,]?",
    re.IGNORECASE,
)


def _remove_fillers(text: str) -> str:
    """Strip filler words (English only)."""
    return _FILLER_RE.sub("", text)


def _remove_duplicate_phrases(text: str) -> str:
    """Collapse adjacent identical 3-8 word sequences to one occurrence."""
    for n in range(8, 2, -1):  # longest first to catch bigger duplicates
        pattern = re.compile(
            r"(\b(?:\S+\s+){" + str(n - 1) + r"}\S+)"  # capture n words
            r"(?:\s+\1)+",  # one or more adjacent repetitions
            re.IGNORECASE,
        )
        text = pattern.sub(r"\1", text)
    return text


def _capitalize_paragraph_starts(text: str) -> str:
    """Uppercase the first letter after each paragraph break."""
    parts = text.split("\n\n")
    return "\n\n".join(
        p[0].upper() + p[1:] if p and p[0].islower() else p
        for p in parts
    )


def _collapse_whitespace(text: str) -> str:
    """Normalize spaces and newlines."""
    # Collapse runs of spaces (not newlines) to a single space
    text = re.sub(r"[^\S\n]+", " ", text)
    # Collapse 3+ newlines to double newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing spaces per line
    text = re.sub(r" +\n", "\n", text)
    return text.strip()


def clean_transcript_text(body: str, language: str = "en") -> str:
    """Run all post-processing cleanup on transcript body text."""
    if language.startswith("en"):
        body = _remove_fillers(body)
    body = _remove_duplicate_phrases(body)
    body = _collapse_whitespace(body)
    body = _capitalize_paragraph_starts(body)
    return body
