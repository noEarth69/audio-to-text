"""LiveLayout: lay out the main window's live transcript as paragraphs.

The live view reads like the saved transcript: a speaker's text flows in one
paragraph, and a new paragraph — opened with ``[m:ss] [Label]`` — starts
only on a source switch, a pause of ``PARAGRAPH_GAP_S`` or more, or a
dictation (``ParagraphBreaks``). Greyed in-progress text (Both mode
partials) sits after the final text: inline at the end of the current
paragraph when it continues that speaker, otherwise as its own paragraph.

Pure (no Tk): the window appends what ``final`` returns and redraws the
greyed region from ``partial``/``greyed`` after every change.
"""

from __future__ import annotations

from hearsay.output.formatter import (
    BREAK_SPACE,
    ParagraphBreaks,
    format_live_header,
)
from hearsay.transcription.engine import TranscriptionResult

_DICTATED = "(dictated) "


class LiveLayout:
    """Layout state for one session's live transcript."""

    def __init__(self) -> None:
        self._breaks = ParagraphBreaks()
        self._partials: dict[str, TranscriptionResult] = {}  # source -> latest
        self._started = False  # any text shown yet (later paragraphs need a gap)

    def final(self, result: TranscriptionResult) -> str:
        """Text to append for a final result; it replaces its source's greyed text."""
        if result.source:
            self._partials.pop(result.source, None)
        out: list[str] = []
        first = True
        for seg in result.segments:
            text = seg["text"].strip()
            if not text:
                continue
            source = seg.get("source") or result.source
            start = result.window_start + seg["start"]
            kind = self._breaks.place(
                source, start, result.window_start + seg["end"],
                dictated=result.dictated, opens_dictation=result.dictated and first,
            )
            out.append(" " if kind == BREAK_SPACE else self._open(source, start))
            if result.dictated and first:
                out.append(_DICTATED)
            out.append(text)
            first = False
        return "".join(out)

    def partial(self, result: TranscriptionResult) -> str:
        """Record a partial (empty text clears its source); returns the greyed text."""
        if result.text.strip():
            self._partials[result.source] = result
        else:
            self._partials.pop(result.source, None)
        return self.greyed()

    def greyed(self) -> str:
        """The greyed region: inline continuation first, then other speakers."""
        inline: list[str] = []
        others: list[tuple[str, float, str]] = []
        for source, result in self._partials.items():
            start = result.window_start + (result.segments[0]["start"] if result.segments else 0.0)
            text = result.text.strip()
            if self._breaks.peek(source, start) == BREAK_SPACE:
                inline.append(" " + text)
            else:
                others.append((source, start, text))
        pieces = inline
        shown = self._started or bool(inline)
        for source, start, text in others:
            pieces.append(("\n\n" if shown else "") + format_live_header(source, start) + text)
            shown = True
        return "".join(pieces)

    def _open(self, source: str | None, start: float) -> str:
        """Start a new paragraph (blank line before it unless it is the first)."""
        gap = "\n\n" if self._started else ""
        self._started = True
        return gap + format_live_header(source, start)
