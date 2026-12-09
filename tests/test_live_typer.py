"""Fast logic tests for live typing (system audio typed into the focused window).

Fakes only — no audio hardware, no Whisper model, no real keystrokes:

    python tests/test_live_typer.py

Covers: the live-typing formatter, which results are typed (final, system,
not dictated, non-empty), start-time-ordered typing one character at a time
(so a late-offered session tail still goes first),
waiting while a key is held (also mid-utterance), dropping text while
Hearsay has focus, clear(), push-to-talk dropping overlapping system speech
and typing waiting for the dictation's paste (with the paster's and the
dictation controller's completion callbacks), a started utterance always
finishing (Hearsay focus, clear(), push-to-talk, and the paste waiting for
it), and the paced typing thread;
the live-typing
hotkey (default, validation, key routing, config load and fallback,
and the upgrade substitute for a taken Ctrl+Alt+T with its one-time notice).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hearsay.constants import AUDIO_SOURCE_MIC, AUDIO_SOURCE_SYSTEM
from hearsay.dictation.live_typer import (
    PASTE_WAIT_S,
    STARTED_FINISH_WAIT_S,
    TRANSCRIBE_WAIT_S,
    LiveTyper,
    format_live_text,
)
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
    """The OS side of live typing: what was typed (one entry per send),
    which keys are down, and whether a Hearsay window has focus."""

    def __init__(self):
        self.sends = []
        self.key_held = False
        self.focused = False
        self.clock = FakeClock()

    @property
    def text(self):
        return "".join(self.sends)

    def typer(self, **kwargs):
        return LiveTyper(
            send_text=self.sends.append,
            any_key_held=lambda: self.key_held,
            hearsay_focused=lambda: self.focused,
            clock=self.clock,
            **kwargs,
        )


def drain(typer, limit=10_000):
    """Pump until the typer has nothing it can type right now."""
    while typer.pump() and limit:
        limit -= 1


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
drain(_t)
check(_d.text == "Final system. ", "only the final, non-dictated system result with text is typed")

print("One character per send")
_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Hi 👋"), origin=50.0)
check(_t.pump() and _d.sends == ["H"], "one pump types exactly one character")
drain(_t)
check(_d.sends == ["H", "i", " ", "👋", " "],
      "every send is a single character (a non-BMP character is not split)")
check(_t.pump() is False, "pump() reports False when there is nothing to type")

print("Order and waiting for held keys")
_d = FakeDesktop()
_t = _d.typer()
_d.key_held = True
for _i, _word in enumerate(["One.", "Two.", "Three."]):
    _t.offer(result(_word, start=_i * 2.0), origin=50.0)
check(_t.pump() is False and _d.text == "", "nothing is typed while a key is held")
drain(_t)
check(_d.text == "", "still nothing on a later pass while the key stays held")
_d.key_held = False
drain(_t)
check(_d.text == "One. Two. Three. ", "after release everything is typed, first in first out")

_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Hello there."), origin=50.0)
for _ in range(5):
    _t.pump()
_d.key_held = True
drain(_t)
check(_d.text == "Hello", "a key pressed mid-utterance pauses typing at that character")
_d.key_held = False
drain(_t)
check(_d.text == "Hello there. ", "typing resumes where it paused once the key is up")

# A System session's tail is offered after its teardown drains, so newer
# standalone-capture speech (another origin) can arrive first (#26).
_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Session A.", start=10.0), origin=50.0)  # spans 60..61
for _ in range(3):
    _t.pump()
_t.offer(result("Standalone.", start=2.0), origin=70.0)  # spans 72..73
_t.offer(result("Session B.", start=15.0), origin=50.0)  # spans 65..66, arrives late
_t.offer(result("Session C.", start=15.0), origin=50.0)  # same start: arrival order
drain(_t)
check(_d.text == "Session A. Session B. Session C. Standalone. ",
      "a late result is typed in start-time order, after the part-typed one")

print("Hearsay has focus")
_d = FakeDesktop()
_t = _d.typer()
_d.focused = True
_t.offer(result("Into our own window?"), origin=50.0)
drain(_t)
check(_d.text == "", "nothing is typed while a Hearsay window has focus")
_d.focused = False
drain(_t)
check(_d.text == "", "the item dropped while Hearsay had focus is not typed later")
_t.offer(result("Next one."), origin=50.0)
drain(_t)
check(_d.text == "Next one. ", "typing resumes with the next item once focus moves away")

_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Halfway there."), origin=50.0)
_t.offer(result("Later."), origin=50.0)
for _ in range(7):
    _t.pump()
_d.focused = True
drain(_t)
check(_d.text == "Halfway", "Hearsay gaining focus mid-utterance pauses it (nothing typed into Hearsay)")
_t.offer(result("While focused."), origin=50.0)
drain(_t)
_d.focused = False
drain(_t)
check(_d.text == "Halfway there. ",
      "the started utterance finishes once focus leaves; queued ones are dropped")
_t.offer(result("Next."), origin=50.0)
drain(_t)
check(_d.text == "Halfway there. Next. ", "typing carries on with later utterances")

print("clear()")
_d = FakeDesktop()
_t = _d.typer()
_d.key_held = True
_t.offer(result("Queued one."), origin=50.0)
_t.offer(result("Queued two."), origin=50.0)
_t.clear()
_d.key_held = False
drain(_t)
check(_d.text == "", "clear() discards queued items")
_t.offer(result("After clear."), origin=50.0)
drain(_t)
check(_d.text == "After clear. ", "items offered after clear() are typed")

_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Stop me now."), origin=50.0)
_t.offer(result("Not this one."), origin=50.0)
for _ in range(4):
    _t.pump()
_t.clear()
drain(_t)
check(_d.text == "Stop me now. ",
      "clear() mid-utterance finishes the started one and discards the rest")

print("Push-to-talk overrides overlapping system speech")
from hearsay.dictation.push_to_talk import Dictation  # noqa: E402

# Spans are origin + start .. + length; origin 50 puts them on the clock's
# scale (press at 98, release at 101).
_d = FakeDesktop()
_t = _d.typer()
_t.dictation_started(98.0)
_t.offer(result("Spans the press.", start=47.0, length=2.0), origin=50.0)  # 97..99
drain(_t)
check(_d.text == "", "an item spanning the press is held back while the dictation is pending")
_dx = Dictation(audio=None, started=98.0, ended=101.0)
_t.dictation_finished(_dx)
_t.dictation_pasted(_dx)
drain(_t)
check(_d.text == "", "an item spanning the press is dropped once the dictation finishes")

_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Cut off here.", start=46.0, length=3.0), origin=50.0)  # 96..99
_t.offer(result("Overlaps too.", start=48.0, length=2.0), origin=50.0)  # 98..100
for _ in range(3):
    _t.pump()
_d.key_held = True  # the push-to-talk key
_t.dictation_started(98.0)
drain(_t)
check(_d.text == "Cut", "an item being typed pauses while the push-to-talk key is held")
_dx = Dictation(audio=None, started=98.0, ended=101.0)
_d.key_held = False
_t.dictation_finished(_dx)
drain(_t)
check(_d.text == "Cut off here. ",
      "a partly typed item overlapping the hold finishes after release, before the paste")
_t.dictation_pasted(_dx)
drain(_t)
check(_d.text == "Cut off here. ", "a queued item overlapping the hold is still dropped")

_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Before.", start=40.0, length=5.0), origin=50.0)  # 90..95
_t.dictation_started(98.0)
_t.offer(result("Inside.", start=49.0, length=1.0), origin=50.0)  # 99..100
_t.offer(result("After.", start=52.0, length=1.0), origin=50.0)  # 102..103
drain(_t)
check(_d.text == "Before. ", "an item that ended before the press is typed while the dictation is pending")
_dx = Dictation(audio=None, started=98.0, ended=101.0)
_t.dictation_finished(_dx)
_t.dictation_pasted(_dx)
drain(_t)
check(_d.text == "Before. After. ",
      "an item fully inside the hold is dropped; one starting after release is typed after it finishes")

_d = FakeDesktop()
_t = _d.typer()
_d.clock.t = 98.0
_t.dictation_started(98.0)
_t.offer(result("Inside.", start=48.5, length=1.0), origin=50.0)  # 98.5..99.5
_t.offer(result("Later.", start=51.5, length=1.0), origin=50.0)  # 101.5..102.5
drain(_t)
check(_d.text == "", "items overlapping or after a pending press wait")
_d.clock.t = 101.0
_t.dictation_finished(None)
drain(_t)
check(_d.text == "Later. ",
      "a cancelled or empty dictation (None) holds from press to now, then releases the rest")

_d = FakeDesktop()
_t = _d.typer()
_t.dictation_started(98.0)
_dx = Dictation(audio=None, started=98.0, ended=101.0)
_t.dictation_finished(_dx)
_t.dictation_pasted(_dx)
_d.clock.t = 130.0
_t.offer(result("Late.", start=47.0, length=2.0), origin=50.0)  # 97..99, arrives after the hold
drain(_t)
check(_d.text == "", "a late result overlapping a past hold is dropped")
_t.offer(result("Fresh.", start=75.0, length=2.0), origin=50.0)  # 125..127
drain(_t)
check(_d.text == "Fresh. ", "a late result not overlapping a past hold is typed")
_d.clock.t = 200.0
_t.offer(result("Stale.", start=47.0, length=2.0), origin=50.0)
drain(_t)
check(_d.text == "Fresh. Stale. ", "holds are forgotten after about 60 s")

print("Typing waits for the dictation's paste")
_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Queued before.", start=40.0, length=5.0), origin=50.0)  # 90..95
_t.dictation_started(98.0)
_dx = Dictation(audio=None, started=98.0, ended=101.0)
_t.dictation_finished(_dx)
_t.offer(result("After release.", start=52.0, length=1.0), origin=50.0)  # 102..103
drain(_t)
check(_d.text == "", "after release, nothing is typed until the dictation is pasted")
_t.dictation_pasted(_dx)
drain(_t)
check(_d.text == "Queued before. After release. ",
      "once it is pasted, held-back text is typed in order")

_d = FakeDesktop()
_t = _d.typer()
_d.clock.t = 101.0
_t.dictation_started(98.0)
_t.dictation_finished(Dictation(audio=None, started=98.0, ended=101.0))
_t.offer(result("Stuck?", start=52.0, length=1.0), origin=50.0)
_d.clock.t = 101.0 + TRANSCRIBE_WAIT_S - 1.0
drain(_t)
check(_d.text == "", "still waiting for a slow transcription shortly before its safety net")
_d.clock.t = 101.0 + TRANSCRIBE_WAIT_S + 1.0
drain(_t)
check(_d.text == "Stuck? ", "a dictation that never reports back stops blocking typing")

# Review P3: a slow transcription must not use up the wait for the paste.
_d = FakeDesktop()
_t = _d.typer()
_d.clock.t = 101.0
_t.dictation_started(98.0)
_dx = Dictation(audio=None, started=98.0, ended=101.0)
_t.dictation_finished(_dx)
_t.offer(result("Queued.", start=52.0, length=1.0), origin=50.0)  # 102..103
_d.clock.t = 101.0 + 30.0  # e.g. a long hold on a CPU
_dx.text = "dictated"
_t.dictation_transcribed(_dx)
_d.clock.t += PASTE_WAIT_S - 1.0  # the paste is still waiting for its turn
drain(_t)
check(_d.text == "", "after a slow transcription, typing still waits for the paste")
_t.dictation_pasted(_dx)
drain(_t)
check(_d.text == "Queued. ", "typing resumes once the paste reports back")

_d = FakeDesktop()
_t = _d.typer()
_d.clock.t = 101.0
_t.dictation_started(98.0)
_dx = Dictation(audio=None, started=98.0, ended=101.0)
_t.dictation_finished(_dx)
_t.offer(result("Stuck?", start=52.0, length=1.0), origin=50.0)
_d.clock.t = 140.0
_dx.text = "dictated"
_t.dictation_transcribed(_dx)
_d.clock.t = 140.0 + PASTE_WAIT_S + 1.0
drain(_t)
check(_d.text == "Stuck? ", "a paste that never reports back stops blocking PASTE_WAIT_S after transcription")
check(PASTE_WAIT_S > STARTED_FINISH_WAIT_S,
      "the paste wait outlasts the paste's own wait for a started utterance")

_d = FakeDesktop()
_t = _d.typer()
_d.clock.t = 101.0
_dx = Dictation(audio=None, started=98.0, ended=101.0, text="dictated")
_t.dictation_started(98.0)
_t.dictation_transcribed(_dx)  # the worker finished before the capture-end callback ran
_t.dictation_finished(_dx)
_t.offer(result("Stuck?", start=52.0, length=1.0), origin=50.0)
_d.clock.t = 101.0 + PASTE_WAIT_S + 1.0
drain(_t)
check(_d.text == "Stuck? ",
      "a dictation transcribed before its capture-end callback waits only PASTE_WAIT_S")

_d = FakeDesktop()
_t = _d.typer()
_d.clock.t = 101.0
_t.dictation_started(98.0)
_t.dictation_finished(None)
_t.offer(result("No paste coming.", start=52.0, length=1.0), origin=50.0)
drain(_t)
check(_d.text == "No paste coming. ", "a cancelled or empty capture (None) doesn't wait for a paste")

_d = FakeDesktop()
_t = _d.typer()
_first, _second = (Dictation(audio=None, started=p, ended=p + 2.0) for p in (98.0, 104.0))
for _dx in (_first, _second):
    _t.dictation_started(_dx.started)
    _t.dictation_finished(_dx)
_t.offer(result("Later.", start=58.0, length=1.0), origin=50.0)  # 108..109
_t.dictation_pasted(_first)
_t.dictation_pasted(_first)
drain(_t)
check(_d.text == "", "with two dictations submitted, the first one's paste (even twice) is not enough")
_t.dictation_pasted(_second)
drain(_t)
check(_d.text == "Later. ", "typing resumes after both are pasted")

_d = FakeDesktop()
_t = _d.typer()
_dx = Dictation(audio=None, started=98.0, ended=101.0)
_t.dictation_started(98.0)
_t.dictation_pasted(_dx)  # the worker finished before the capture-end callback ran
_t.dictation_finished(_dx)
_t.offer(result("Right after.", start=52.0, length=1.0), origin=50.0)  # 102..103
drain(_t)
check(_d.text == "Right after. ", "a paste reported before its dictation finished doesn't block typing")

print("Races at an utterance's first character")


def _racing_typer(desktop, race):
    """A typer whose key check runs *race* once: another thread acting
    between pump()'s first look at the queue and its send."""
    pending = [race]

    def any_key_held():
        if pending:
            pending.pop()()
        return False

    return LiveTyper(send_text=desktop.sends.append, any_key_held=any_key_held,
                     hearsay_focused=lambda: False, clock=desktop.clock)


_d = FakeDesktop()
_t = _racing_typer(_d, lambda: _t.clear())
_t.offer(result("Switched off."), origin=50.0)
drain(_t)
check(_d.text == "", "switching off just as an utterance would start types none of it")

_d = FakeDesktop()
_dx = Dictation(audio=None, started=98.0, ended=101.0)
_t = _racing_typer(_d, lambda: (_t.dictation_started(98.0), _t.dictation_finished(_dx)))
_t.offer(result("After.", start=52.0, length=1.0), origin=50.0)  # 102..103
drain(_t)
check(_d.text == "", "a release just as an utterance would start holds it back for the paste")
_t.dictation_pasted(_dx)
drain(_t)
check(_d.text == "After. ", "it is typed once the dictation is pasted")

print("The paste waits for a started utterance")
import threading  # noqa: E402

_d = FakeDesktop()
_t = _d.typer()
_t.offer(result("Not started."), origin=50.0)
_t0 = time.monotonic()
_t.wait_for_started_to_finish(timeout=2.0)
check(time.monotonic() - _t0 < 0.5, "wait_for_started_to_finish() returns at once when nothing is part-typed")

_t.pump()
_returned = threading.Event()
threading.Thread(target=lambda: (_t.wait_for_started_to_finish(timeout=5.0), _returned.set()),
                 daemon=True).start()
check(not _returned.wait(0.2), "wait_for_started_to_finish() blocks while an utterance is part-typed")
drain(_t)
check(_returned.wait(2.0), "wait_for_started_to_finish() returns once that utterance is finished")

_d.key_held = True
_t.offer(result("Stuck."), origin=50.0)
_d.key_held = False
_t.pump()
_d.key_held = True
_t0 = time.monotonic()
_t.wait_for_started_to_finish(timeout=0.2)
check(0.15 < time.monotonic() - _t0 < 1.5, "wait_for_started_to_finish() gives up after its timeout")

print("Paster reports when a paste is done")

from hearsay.dictation.paster import Paster  # noqa: E402


class _FakeClipboard:
    def __init__(self):
        self.text = None

    def get_text(self):
        return self.text

    def set_text(self, text):
        self.text = text
        return True

    def clear(self):
        self.text = None
        return True


_events = []
_done = threading.Event()
_paster = Paster(clipboard=_FakeClipboard(), send_paste=lambda: _events.append("ctrl+v"),
                 sleep=lambda s: None)
_paster.paste_async("Hello", on_done=lambda: (_events.append("done"), _done.set()))
check(_done.wait(2.0) and _events == ["ctrl+v", "done"], f"on_done runs after Ctrl+V is sent ({_events})")
_events.clear()
_done.clear()
_caller = threading.current_thread()
_paster.paste_async("Hello", before=lambda: _events.append(
                        "before" if threading.current_thread() is not _caller else "before-on-caller"),
                    on_done=lambda: (_events.append("done"), _done.set()))
check(_done.wait(2.0) and _events == ["before", "ctrl+v", "done"],
      f"before runs on the paste thread, ahead of Ctrl+V ({_events})")
_events.clear()
_paster.paste_async("   ", before=lambda: _events.append("before"),
                    on_done=lambda: _events.append("done"))
check(_events == ["done"], "with nothing to paste, on_done runs at once (and before doesn't)")
_events.clear()
_done.clear()
_broken = Paster(clipboard=_FakeClipboard(), send_paste=lambda: 1 / 0, sleep=lambda s: None)
_broken.paste_async("Hello", on_done=lambda: (_events.append("done"), _done.set()))
check(_done.wait(2.0) and _events == ["done"], "on_done runs even when the paste fails")

print("Dictation controller reports every finished job")
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

from hearsay.dictation.push_to_talk import DictationController  # noqa: E402


class _FakeMic:
    def __init__(self):
        self.subscriber = None

    def subscribe(self, callback, include_preroll=False):
        self.subscriber = callback
        return 1

    def unsubscribe(self, token):
        self.subscriber = None

    def acquire(self):
        pass

    def release(self):
        pass


class _Engine:
    def __init__(self, text=None, fail=False):
        self.text, self.fail = text, fail

    def transcribe(self, audio, vad_filter=True):
        if self.fail:
            raise RuntimeError("boom")
        return SimpleNamespace(text=self.text)

_mic, _jobs, _texts, _done_with = _FakeMic(), [], [], []
_clk = FakeClock()
_ctl = DictationController(_mic, submit_job=_jobs.append, can_start=lambda: True,
                           on_state=lambda s: None, on_text=_texts.append,
                           on_done=lambda dictation: _done_with.append(dictation.text), clock=_clk)


def _dictate():
    _ctl.key_down(True)
    _mic.subscriber(np.full(8000, 0.5, dtype=np.float32))
    _clk.t += 1.0
    _ctl.key_up(True)
    return _jobs[-1]


_dictate().run(_Engine(" Hello there. "))
check(_texts == ["Hello there."] and _done_with == ["Hello there."],
      f"a dictation with text: on_text, then on_done with the text set ({_texts}, {_done_with})")
_dictate().run(_Engine(""))
check(_done_with[-1] is None or _done_with[-1] == "",
      f"an empty transcription still reports done ({_done_with})")
_dictate().run(_Engine(fail=True))
check(len(_done_with) == 3 and _done_with[-1] is None, "a failed transcription still reports done")
_dictate().dropped()
check(len(_done_with) == 4 and _done_with[-1] is None, "a dropped job still reports done")
check(_texts == ["Hello there."], "only the dictation with text reached on_text")

print("Thread")
_d = FakeDesktop()
_t = LiveTyper(send_text=_d.sends.append, any_key_held=lambda: _d.key_held,
               hearsay_focused=lambda: _d.focused, poll_s=0.01, char_gap_s=0.02)
_t.start()
_began = time.monotonic()
_t.offer(result("Threaded."), origin=50.0)
_deadline = _began + 3.0
while _d.text != "Threaded. " and time.monotonic() < _deadline:
    time.sleep(0.005)
_took = time.monotonic() - _began
check(_d.text == "Threaded. ", "the running typer types an offered item on its own thread")
check(_took >= 9 * 0.02, f"characters are paced by char_gap_s (10 chars took {_took:.2f}s)")
_t.stop()
_t.join(timeout=2.0)
check(not _t.is_alive(), "stop() ends the typer's thread")

print("Hotkey bindings")
from hearsay.dictation.hotkeys import DEFAULT_BINDINGS, FIELD_LABELS, HotkeyBindings  # noqa: E402

check(DEFAULT_BINDINGS.toggle_live_typing == "<ctrl>+<alt>+t",
      "the default live-typing hotkey is Ctrl+Alt+T")
check(FIELD_LABELS["toggle_live_typing"] == "Live typing on/off",
      "the live-typing hotkey is labelled 'Live typing on/off'")
check(HotkeyBindings("ctrl_r", "<ctrl>+<alt>+h", "<ctrl>+<alt>+l") == DEFAULT_BINDINGS,
      "a three-argument construction still equals the defaults")

from hearsay.dictation.hotkeys import validate_bindings  # noqa: E402

check(validate_bindings(DEFAULT_BINDINGS) is None, "the defaults are valid")
check(validate_bindings(HotkeyBindings("ctrl_r", "<ctrl>+<alt>+h", "<ctrl>+<alt>+l",
                                       "<ctrl>+<shift>+<f9>")) is None,
      "a rebound two-modifier live-typing combo is valid")
for _lt, _why in [
    ("<alt>+<ctrl>+H", "the same combo as the session hotkey"),
    ("<ctrl>+<alt>+l", "the same combo as the window hotkey"),
    ("<ctrl>+t", "a one-modifier combo"),
    ("<ctrl>+<alt>+<f8>", "the push-to-talk key as its key"),
    ("<ctrl>+<alt>+<bogus>", "an unknown key"),
]:
    _ptt = "f8" if "f8" in _lt else "ctrl_r"
    _msg = validate_bindings(HotkeyBindings(_ptt, "<ctrl>+<alt>+h", "<ctrl>+<alt>+l", _lt))
    check(isinstance(_msg, str) and "Live typing on/off" in _msg,
          f"a live-typing hotkey with {_why} is rejected, naming the field ({_msg!r})")

print("Key router: live-typing hotkey")
from hearsay.dictation.hotkeys import KeyRouter  # noqa: E402

_LCTRL, _LALT, _LSHIFT, _K_T = 0xA2, 0xA4, 0xA0, 0x54


class _NoDictation:
    def key_down(self, is_ptt):
        pass

    def key_up(self, is_ptt):
        pass


_fired = []
_router = KeyRouter(
    _NoDictation(), on_toggle_session=lambda: _fired.append("session"),
    on_toggle_window=lambda: _fired.append("window"),
    on_toggle_live_typing=lambda: _fired.append("live"),
)
for _vk in (_LCTRL, _LALT, _K_T, _K_T, _K_T):  # T auto-repeats while held
    _router.key_down(_vk)
check(_fired == ["live"], f"Ctrl+Alt+T fires the live-typing toggle once, not on auto-repeat ({_fired})")
_router.key_up(_K_T)
_router.key_down(_K_T)
check(_fired == ["live", "live"], "releasing and pressing T again toggles again")
for _vk in (_K_T, _LALT, _LCTRL):
    _router.key_up(_vk)
_fired.clear()
for _vk in (_LCTRL, _LALT, _LSHIFT, _K_T):
    _router.key_down(_vk)
check(_fired == [], "Ctrl+Alt+Shift+T does not match Ctrl+Alt+T")
for _vk in (_K_T, _LSHIFT, _LALT, _LCTRL):
    _router.key_up(_vk)
_router.set_bindings(HotkeyBindings("ctrl_r", "<ctrl>+<alt>+h", "<ctrl>+<alt>+l", "<ctrl>+<shift>+t"))
for _vk in (_LCTRL, _LSHIFT, _K_T):
    _router.key_down(_vk)
check(_fired == ["live"], "a rebound live-typing combo fires after set_bindings")
for _vk in (_K_T, _LSHIFT, _LCTRL):
    _router.key_up(_vk)

print("Config: live-typing hotkey")
import json  # noqa: E402
import tempfile  # noqa: E402

from hearsay.config import ConfigManager  # noqa: E402

with tempfile.TemporaryDirectory() as _dir:
    _cfg = Path(_dir) / "config.json"
    _cfg.write_text(json.dumps({"setup_complete": True, "hotkey_toggle_session": "<ctrl>+<shift>+s"}),
                    encoding="utf-8")
    _b = ConfigManager(path=_cfg).bindings()
    check(_b.toggle_live_typing == "<ctrl>+<alt>+t" and _b.toggle_session == "<ctrl>+<shift>+s",
          f"a config file without the key loads Ctrl+Alt+T, keeping the others ({_b})")
    _cm = ConfigManager(path=_cfg)
    _cm.set_bindings(HotkeyBindings("ctrl_r", "<ctrl>+<alt>+h", "<ctrl>+<alt>+l", "<ctrl>+<shift>+t"))
    _cm.save()
    check(json.loads(_cfg.read_text(encoding="utf-8"))["hotkey_toggle_live_typing"] == "<ctrl>+<shift>+t",
          "the live-typing hotkey is saved as hotkey_toggle_live_typing")
    check(ConfigManager(path=_cfg).bindings().toggle_live_typing == "<ctrl>+<shift>+t",
          "a rebound live-typing hotkey round-trips")
    check("live_typing" not in json.loads(_cfg.read_text(encoding="utf-8")),
          "the on/off state is not persisted")
    for _bad in ("<ctrl>+t", "<ctrl>+<alt>+h", "nonsense", 7):
        _cfg.write_text(json.dumps({"hotkey_toggle_live_typing": _bad}), encoding="utf-8")
        check(ConfigManager(path=_cfg).bindings() == DEFAULT_BINDINGS,
              f"an invalid live-typing hotkey {_bad!r} falls back to the defaults")

print("Config: upgrading when Ctrl+Alt+T is already bound (#27)")
with tempfile.TemporaryDirectory() as _dir:
    _cfg = Path(_dir) / "config.json"
    _cfg.write_text(json.dumps({"ptt_key": "f8", "hotkey_toggle_session": "<ctrl>+<alt>+t"}),
                    encoding="utf-8")
    _cm = ConfigManager(path=_cfg)
    _b = _cm.bindings()
    check(_b.ptt_key == "f8" and _b.toggle_session == "<ctrl>+<alt>+t"
          and _b.toggle_window == "<ctrl>+<alt>+l",
          f"the user's bindings are kept when the session hotkey is Ctrl+Alt+T ({_b})")
    check(_b.toggle_live_typing == "<ctrl>+<alt>+<shift>+t",
          f"live typing gets Ctrl+Alt+Shift+T instead ({_b.toggle_live_typing})")
    check(isinstance(_cm.load_notice, str) and "Ctrl+Alt+Shift+T" in _cm.load_notice
          and "Ctrl+Alt+T" in _cm.load_notice,
          f"a notice names the taken and the substitute hotkey ({_cm.load_notice!r})")
    check(json.loads(_cfg.read_text(encoding="utf-8")).get("hotkey_toggle_live_typing")
          == "<ctrl>+<alt>+<shift>+t", "the substitute is saved at once")
    _again = ConfigManager(path=_cfg)
    check(_again.load_notice is None
          and _again.bindings().toggle_live_typing == "<ctrl>+<alt>+<shift>+t",
          f"the next launch keeps the substitute without a notice ({_again.load_notice!r})")
    _cfg.write_text(json.dumps({"hotkey_toggle_session": "<ctrl>+<alt>+t",
                                "hotkey_toggle_window": "<ctrl>+<alt>+<shift>+t"}),
                    encoding="utf-8")
    _b = ConfigManager(path=_cfg).bindings()
    check(_b.toggle_session == "<ctrl>+<alt>+t" and _b.toggle_live_typing == "<ctrl>+<alt>+y",
          f"the next free fallback is used when the first is taken too ({_b})")
    _cfg.write_text(json.dumps({"hotkey_toggle_window": "<ctrl>+<alt>+t"}), encoding="utf-8")
    _b = ConfigManager(path=_cfg).bindings()
    check(_b.toggle_window == "<ctrl>+<alt>+t" and _b.toggle_live_typing == "<ctrl>+<alt>+<shift>+t",
          f"a window hotkey on Ctrl+Alt+T is kept too ({_b})")
    _cfg.write_text(json.dumps({"ptt_key": "a", "hotkey_toggle_session": "<ctrl>+<alt>+t"}),
                    encoding="utf-8")
    _cm = ConfigManager(path=_cfg)
    check(_cm.bindings() == DEFAULT_BINDINGS and _cm.load_notice is None,
          "a config whose other hotkeys are invalid still falls back to all defaults")
    _cfg.write_text(json.dumps({"hotkey_toggle_session": "<ctrl>+<alt>+h"}), encoding="utf-8")
    check(ConfigManager(path=_cfg).load_notice is None,
          "an upgrade without a clash gets Ctrl+Alt+T and no notice")

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print(" -", f)
    sys.exit(1)
print("ALL CHECKS PASSED")
