"""Push-to-talk over live typing acceptance check (#20). REQUIRES speakers,
a mic, a GPU or patience, and ~2 minutes.

    python scripts/manual_ptt_live_typing_check.py

Runs the real app from source (``HearsayApp``: Tk window, tray, worker,
live typing's own loopback capture, mic service, dictation controller) and
plays "video" speech through the speakers with SAPI:

1. A sentence that ends before the press is typed.
2. Push-to-talk is pressed (through the dictation controller, the key
   listener's path) partway through a long sentence, and held through a
   second one: neither is typed, and the log records the drops.
3. Only the dictation is pasted (whatever the mic heard; an empty dictation
   pastes nothing), and none of the typed text is pasted.
4. A sentence spoken after release is typed: typing resumes.
5. Paste ordering: a sentence that ended just before a press is queued
   while the key is held (the key now reads as held, as on a real
   keyboard), the dictation's text is forced so a paste really happens,
   and the paste is slow (1 s): the queued sentence is typed after the
   paste, never split by it.

What the app would type or paste is recorded instead of sent, so nothing is
injected into the focused window. ``any_key_held`` is faked as False, so the
held push-to-talk key does not pause typing: the drop must come from the
hold filter alone (scenario 5 aside). Takes Hearsay's single-instance lock (refuses to run
while Hearsay is open); logs go to a temp file.
"""
from __future__ import annotations

import logging
import os
import re
import site
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

for _sp in site.getsitepackages():
    for _bin in (Path(_sp) / "nvidia").glob("*/bin"):
        os.environ["PATH"] = str(_bin) + os.pathsep + os.environ.get("PATH", "")

FAILURES: list[str] = []


def check(cond: bool, msg: str) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}", flush=True)
    if not cond:
        FAILURES.append(msg)
    return cond


def speak(text: str) -> subprocess.Popen:
    return subprocess.Popen(
        ["powershell", "-NoProfile", "-Command",
         "Add-Type -AssemblyName System.Speech; "
         "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
         f"$s.Speak('{text}')"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


COMMON = {"the", "a", "on", "of", "and", "near", "in", "is", "it", "to", "across",
          "over", "while", "with", "their", "from", "into"}
BEFORE = "Purple elephants dance quietly near the old lighthouse."
SPANS = ("Seven bright copper kettles whistle loudly on the stove while "
         "forty sleepy walruses argue about sandwiches and umbrellas.")
INSIDE = "Midnight pelicans juggle glowing tangerines over volcanoes."
AFTER = "Thirsty giraffes nibble crunchy autumn leaves."
QUEUED = "Lazy otters polish shiny pebbles beside quiet harbors."
PASTE_MARK = "<<PASTE>>"


def mostly_in(sentence: str, text: str) -> bool:
    want = words(sentence) - COMMON
    return len(want & words(text)) >= len(want) // 2


def distinct_hits(sentence: str, text: str) -> set[str]:
    return (words(sentence) - COMMON) & words(text)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    work = Path(tempfile.mkdtemp(prefix="hearsay_pttcheck_"))
    log_path = work / "check.log"
    logging.basicConfig(filename=log_path, level=logging.INFO, encoding="utf-8",
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    from hearsay.utils.single_instance import SingleInstance
    instance = SingleInstance()
    if not instance.acquire():
        print("Hearsay is running: quit it first (only one instance at a time).")
        return 2

    import hearsay.app as app_module
    from hearsay.config import ConfigManager
    from hearsay.utils.threading_utils import safe_after

    if not ConfigManager().config.setup_complete:
        print("Setup is not complete: run Hearsay once and finish the wizard.")
        return 2

    typed: list[str] = []  # also the timeline: a paste appends PASTE_MARK
    pasted: list[str] = []
    keys_held = [False]  # scenario 5: the push-to-talk key reads as held
    forced_text: list[str | None] = [None]  # scenario 5: the dictation's text
    app_module.keyboard_output = SimpleNamespace(
        send_text=typed.append, any_key_held=lambda: keys_held[0],
        hearsay_focused=lambda: False)
    app = app_module.HearsayApp()

    def paste_async(text, on_done=None) -> None:
        if not (text or "").strip():
            if on_done:
                on_done()
            return
        pasted.append(text)

        def slow_paste() -> None:
            time.sleep(1.0)
            typed.append(PASTE_MARK)
            if on_done:
                on_done()
        threading.Thread(target=slow_paste, daemon=True).start()

    app._paster = SimpleNamespace(paste_async=paste_async)

    def on_main(fn, timeout: float = 10.0):
        done, box = threading.Event(), {}

        def run() -> None:
            try:
                box["value"] = fn()
            except BaseException as exc:
                box["error"] = exc
            finally:
                done.set()
        safe_after(app._root, 0, run)
        if not done.wait(timeout):
            raise TimeoutError("Tk main thread did not answer")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def wait_until(pred, timeout: float, step: float = 0.3) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if pred():
                return True
            time.sleep(step)
        return bool(pred())

    def typed_text() -> str:
        return "".join(typed)

    def drive() -> None:
        try:
            deadline = time.monotonic() + 30
            while app._window is None or app._worker is None or app._dictation is None:
                if time.monotonic() > deadline:
                    raise TimeoutError("app services did not start")
                time.sleep(0.05)
            if not check(wait_until(lambda: app._worker.loaded, 240), "model loaded"):
                return
            submit = app._dictation._submit_job

            def submit_forcing_text(job) -> None:
                if forced_text[0] is not None:
                    real_done = job._on_done
                    job._on_done = lambda text: real_done(forced_text[0])
                submit(job)
            app._dictation._submit_job = submit_forcing_text
            on_main(lambda: app._window._live_typing_switch.toggle())
            capture_up = wait_until(lambda: app._live_typing and app._live_capture is not None
                                    and app._live_capture.recorder is not None
                                    and app._live_capture.recorder.is_alive(), 20)
            if not check(capture_up, "live typing on, its capture running"):
                return
            time.sleep(1.5)

            print("\n== Before the press ==", flush=True)
            speak(BEFORE).wait(timeout=30)
            check(wait_until(lambda: mostly_in(BEFORE, typed_text()), 40),
                  f"speech that ended before the press is typed ({typed_text().strip()!r})")
            time.sleep(2.0)
            typed_at_press = len(typed)

            print("\n== Push-to-talk held mid-speech ==", flush=True)
            player = speak(SPANS)
            time.sleep(4.0)  # PowerShell start-up (~1-2 s), then a few words in
            app._dictation.key_down(True)
            print("  (push-to-talk pressed)", flush=True)
            player.wait(timeout=60)
            time.sleep(1.0)
            speak(INSIDE).wait(timeout=30)
            time.sleep(1.0)
            app._dictation.key_up(True)
            print("  (push-to-talk released)", flush=True)
            pasted_ok = wait_until(lambda: bool(pasted), 30)

            print("\n== After release ==", flush=True)
            time.sleep(1.0)
            speak(AFTER).wait(timeout=30)
            check(wait_until(lambda: mostly_in(AFTER, "".join(typed[typed_at_press:])), 40),
                  "speech after release is typed (typing resumes)")
            time.sleep(6.0)  # let any late result for the held speech arrive

            during = "".join(typed[typed_at_press:])
            print(f"  typed since the press: {during.strip()!r}", flush=True)
            print(f"  pasted: {pasted!r}", flush=True)
            check(not distinct_hits(SPANS, during),
                  f"speech spanning the press is not typed ({distinct_hits(SPANS, during)})")
            check(not distinct_hits(INSIDE, during),
                  f"speech inside the hold is not typed ({distinct_hits(INSIDE, during)})")
            logs = log_path.read_text(encoding="utf-8")
            drops = re.findall(r"Live typing: dropped \d+ (?:item|characters).*push-to-talk", logs)
            check(bool(drops), f"the log records the push-to-talk drops ({len(drops)} line(s))")
            check(len(pasted) <= 1, f"at most one paste: the dictation ({len(pasted)})")
            paste = "".join(pasted)
            check(not (words(paste) & (words(BEFORE) | words(AFTER)) - COMMON),
                  "the paste holds none of the typed speech")
            print(f"  (dictation {'pasted' if pasted_ok and paste.strip() else 'empty: nothing pasted'})",
                  flush=True)

            print("\n== Paste ordering (key reads as held, slow paste) ==", flush=True)
            keys_held[0] = False
            forced_text[0] = "Forced dictation."
            start_b = len(typed)
            speak(QUEUED).wait(timeout=30)
            time.sleep(0.8)  # past the pre-roll, before its result is typed
            keys_held[0] = True
            app._dictation.key_down(True)
            early = "".join(typed[start_b:])
            time.sleep(5.0)  # its result arrives while the key is held
            app._dictation.key_up(True)
            keys_held[0] = False
            check(wait_until(lambda: mostly_in(QUEUED, "".join(typed[start_b:])), 40),
                  "the queued sentence is typed after release")
            time.sleep(2.0)
            timeline = typed[start_b:]
            if early.strip():
                print(f"  (inconclusive ordering: {early!r} was typed before the press)", flush=True)
            check(PASTE_MARK in timeline, "the forced dictation was pasted")
            if PASTE_MARK in timeline:
                cut = timeline.index(PASTE_MARK)
                before, after = "".join(timeline[:cut]), "".join(timeline[cut + 1:])
                print(f"  before paste: {before!r}; after paste: {after!r}", flush=True)
                check(not distinct_hits(QUEUED, before) and mostly_in(QUEUED, after),
                      "the queued sentence is typed after the paste, not split by it")
        except Exception as exc:
            logging.getLogger(__name__).exception("driver failed")
            check(False, f"driver crashed: {exc!r}")
        finally:
            try:
                on_main(app._quit)
            except Exception:
                os._exit(3)

    threading.Thread(target=drive, daemon=True, name="CheckDriver").start()
    try:
        app.run()
    finally:
        instance.release()
    print(f"\nLogs: {work}")
    print(f"FAILED: {len(FAILURES)} check(s)" if FAILURES else "ALL CHECKS PASSED", flush=True)
    os._exit(1 if FAILURES else 0)


if __name__ == "__main__":
    sys.exit(main())
