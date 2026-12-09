"""Fast logic tests for live typing (system audio typed into the focused window).

Fakes only — no audio hardware, no Whisper model, no real keystrokes:

    python tests/test_live_typer.py

Covers: the live-typing formatter, which results are typed (final, system,
not dictated, non-empty), first-in-first-out typing, waiting while a key is
held, dropping an item while Hearsay has focus, and clear().
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hearsay.constants import AUDIO_SOURCE_MIC, AUDIO_SOURCE_SYSTEM
from hearsay.dictation.live_typer import LiveTyper, format_live_text
from hearsay.transcription.engine import TranscriptionResult

FAILURES = []


def check(cond, msg):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {msg}")
    if not cond:
        FAILURES.append(msg)


print("Formatter")
check(format_live_text("Hello world.") == "Hello world. ", "one trailing space is appended")
check(format_live_text("  Hello  ") == "Hello ", "surrounding whitespace is stripped")
check(format_live_text("one\ntwo\r\nthree\tfour") == "one two three four ",
      "LF, CRLF and tab become single spaces")
check(format_live_text("a   \n\n  b") == "a b ", "whitespace runs collapse to one space")
check(format_live_text("bell\x07here\x1bnow") == "bell here now ",
      "other control characters become spaces")
check(format_live_text("") == "", "empty text gives an empty string")
check(format_live_text(" \r\n\t ") == "", "whitespace-only text gives an empty string")
check(format_live_text("café 東京 👋") == "café 東京 👋 ", "non-ASCII text passes through")
_out = format_live_text("x\ny\rz\t\x00\x7f\x85w")
check(not any(ord(c) < 32 or 127 <= ord(c) < 160 for c in _out),
      "no control characters remain in the output")


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class FakeDesktop:
    """The OS side of live typing: what was typed, which keys are down,
    and whether a Hearsay window has focus."""

    def __init__(self):
        self.typed = []
        self.key_held = False
        self.focused = False

    def typer(self, clock=None):
        return LiveTyper(
            send_text=self.typed.append,
            any_key_held=lambda: self.key_held,
            hearsay_focused=lambda: self.focused,
            clock=clock or FakeClock(),
        )


def result(text, source=AUDIO_SOURCE_SYSTEM, partial=False, dictated=False, start=0.0, length=1.0):
    return TranscriptionResult(
        text=text,
        segments=[{"start": 0.0, "end": length, "text": text}] if text else [],
        language="en", language_probability=1.0, chunk_index=0,
        window_start=start, is_partial=partial, dictated=dictated, source=source,
    )


print("Routing")
_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Final system."), origin=50.0)
_t.offer(result("Partial system", partial=True), origin=50.0)
_t.offer(result("Mic speech.", source=AUDIO_SOURCE_MIC), origin=50.0)
_t.offer(result("Dictated.", source=AUDIO_SOURCE_MIC, dictated=True), origin=50.0)
_t.offer(result("Dictated system?", dictated=True), origin=50.0)
_t.offer(result(""), origin=50.0)
_t.offer(result(" \n "), origin=50.0)
_t.pump()
check(_d.typed == ["Final system. "], "only the final, non-dictated system result with text is typed")

print("Order and waiting for held keys")
_d = FakeDesktop()
_t = _d.typer()
_d.key_held = True
for _i, _word in enumerate(["One.", "Two.", "Three."]):
    _t.offer(result(_word, start=_i * 2.0), origin=50.0)
_t.pump()
check(_d.typed == [], "nothing is typed while a key is held")
_t.pump()
check(_d.typed == [], "still nothing on a later pass while the key stays held")
_d.key_held = False
_t.pump()
check(_d.typed == ["One. ", "Two. ", "Three. "], "after release everything is typed, first in first out")


class KeyReleasedAfter:
    """any_key_held that reports a key down for the first *n* checks."""

    def __init__(self, n):
        self.n = n

    def __call__(self):
        self.n -= 1
        return self.n >= 0


_typed = []
_t = LiveTyper(send_text=_typed.append, any_key_held=KeyReleasedAfter(1),
               hearsay_focused=lambda: False, clock=FakeClock())
_t.offer(result("First."), origin=50.0)
_t.offer(result("Second.", start=2.0), origin=50.0)
_t.pump()
check(_typed == [], "an item offered while a key is held waits, it is not dropped")
_t.pump()
check(_typed == ["First. ", "Second. "], "the waiting item is typed in order once the key is up")

print("Hearsay has focus")
_d = FakeDesktop()
_t = _d.typer()
_d.focused = True
_t.offer(result("Into our own window?"), origin=50.0)
_t.pump()
check(_d.typed == [], "nothing is typed while a Hearsay window has focus")
_d.focused = False
_t.pump()
check(_d.typed == [], "the item dropped while Hearsay had focus is not typed later")
_t.offer(result("Next one."), origin=50.0)
_t.pump()
check(_d.typed == ["Next one. "], "typing resumes with the next item once focus moves away")

print("clear()")
_d = FakeDesktop()
_t = _d.typer()
_d.key_held = True
_t.offer(result("Queued one."), origin=50.0)
_t.offer(result("Queued two."), origin=50.0)
_t.clear()
_d.key_held = False
_t.pump()
check(_d.typed == [], "clear() discards queued items")
_t.offer(result("After clear."), origin=50.0)
_t.pump()
check(_d.typed == ["After clear. "], "items offered after clear() are typed")

print("Thread")
_d = FakeDesktop()
_t = LiveTyper(send_text=_d.typed.append, any_key_held=lambda: _d.key_held,
               hearsay_focused=lambda: _d.focused, poll_s=0.01)
_t.start()
_t.offer(result("Threaded."), origin=50.0)
_deadline = time.monotonic() + 2.0
while not _d.typed and time.monotonic() < _deadline:
    time.sleep(0.01)
check(_d.typed == ["Threaded. "], "the running typer types an offered item on its own thread")
_t.stop()
_t.join(timeout=2.0)
check(not _t.is_alive(), "stop() ends the typer's thread")

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print(" -", f)
    sys.exit(1)
print("ALL CHECKS PASSED")
