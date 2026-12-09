"""Live typing and sessions acceptance check (#15). REQUIRES speakers, a mic,
a GPU or patience, and ~3 minutes.

    python scripts/manual_session_interplay_check.py

Runs the real app from source (``HearsayApp``: Tk main window, tray, worker,
recorders, endpoint watcher, hotkeys) and drives it the way a user would:
the main window's Live typing switch and Start/Stop button are clicked
through the widgets, the tray's Start menu path and the session hotkey's
path are called as they are. What the app *would* type is recorded instead
of sent as keystrokes, so the check never types into whatever window has
focus. Tray notices still pop up for real and are also recorded. Session
transcripts go to a temp folder, not the configured output folder.

1. System session, live typing on (Start button):
   - speech before the session is typed;
   - starting it keeps live typing on, and speech during it is typed;
   - stopping it keeps live typing on, its own capture resumes, and speech
     after it is typed;
   - the session file has the session's speech and none from before or after.
2. System session started and stopped at once, live typing on: the devices
   are handed back and typing still works.
3. Live typing turned on during a System session: allowed and typed;
   stopping the session hands over to live typing's own capture.
4. Mic session (tray) and Both session (session hotkey), live typing on:
   it switches off with a notice; turning it on is refused with a notice and
   the switch snaps back; it stays off after the session ends.
5. Live typing off, System session: nothing typed, the file has the speech.

Plays audible speech and records the mic briefly: run it only when no real
Hearsay session is active (check the log for recent ``Utterance ...
transcribed`` lines). It takes Hearsay's single-instance lock, so it refuses
to run while Hearsay is open. Logs go to a temp file, not to Hearsay's own log.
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

# Running from source: the CUDA DLLs live in the venv's nvidia-*-cu12 wheels,
# which ctranslate2 doesn't find on its own (the frozen build bundles them).
for _sp in site.getsitepackages():
    for _bin in (Path(_sp) / "nvidia").glob("*/bin"):
        os.environ["PATH"] = str(_bin) + os.pathsep + os.environ.get("PATH", "")

from hearsay.constants import AUDIO_SOURCE_BOTH, AUDIO_SOURCE_MIC, AUDIO_SOURCE_SYSTEM  # noqa: E402

NOTICE_MIC_OFF = "Live typing switched off: a microphone session started"
NOTICE_REFUSED = "Can't turn on live typing during a microphone session"

FAILURES: list[str] = []


def check(cond: bool, msg: str) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}", flush=True)
    if not cond:
        FAILURES.append(msg)
    return cond


def speak(text: str) -> subprocess.Popen:
    """Speak via SAPI through the default output device (async)."""
    return subprocess.Popen(
        ["powershell", "-NoProfile", "-Command",
         "Add-Type -AssemblyName System.Speech; "
         "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
         f"$s.Speak('{text}')"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", text.lower()))


def mostly_in(sentence: str, text: str) -> bool:
    """At least half of *sentence*'s words appear in *text*."""
    want = words(sentence)
    return len(want & words(text)) >= len(want) // 2


def none_in(sentence: str, text: str, ignore: set[str]) -> bool:
    """None of *sentence*'s distinctive words (minus *ignore*) appear in *text*."""
    return not ((words(sentence) - ignore) & words(text))


COMMON = {"the", "a", "on", "of", "and", "near", "in", "is", "it", "to"}
PRE = "Purple elephants dance quietly near the old lighthouse."
DURING = "Seven bright copper kettles whistle on the stove."
AFTER = "Thirsty giraffes nibble crunchy autumn leaves."


class Driver:
    """Drives one HearsayApp from a background thread; every read or action
    on app state hops onto the Tk main thread."""

    def __init__(self, app, typed: list[str], notices: list[str], files: list[Path]) -> None:
        self.app = app
        self.typed = typed
        self.notices = notices
        self.files = files

    # ── plumbing ──

    def on_main(self, fn, timeout: float = 10.0):
        from hearsay.utils.threading_utils import safe_after
        done, box = threading.Event(), {}

        def run() -> None:
            try:
                box["value"] = fn()
            except BaseException as exc:  # reported on the driver thread
                box["error"] = exc
            finally:
                done.set()

        safe_after(self.app._root, 0, run)
        if not done.wait(timeout):
            raise TimeoutError("Tk main thread did not answer")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def wait_until(self, pred, timeout: float, step: float = 0.2) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.on_main(pred):
                return True
            time.sleep(step)
        return bool(self.on_main(pred))

    def state(self) -> SimpleNamespace:
        def read():
            app, window = self.app, self.app._window
            capture = app._live_capture
            return SimpleNamespace(
                live=app._live_typing,
                switch=bool(window._live_typing_switch.get()),
                status=window._status_label.cget("text"),
                capture=capture,
                recording=app._recording,
            )
        return self.on_main(read)

    # ── what a user does ──

    def click_switch(self) -> None:
        """A click on the main window's Live typing switch."""
        self.on_main(lambda: self.app._window._live_typing_switch.toggle())

    def click_start_stop(self, source: str | None = None) -> None:
        """Pick *source* in the main window (without saving it), then click
        Start/Stop."""
        from hearsay.ui.main_window import _SOURCE_LABELS

        def click() -> None:
            window = self.app._window
            if source is not None:
                window._source_selector.set(_SOURCE_LABELS[source])
            window._toggle_btn.invoke()
        self.on_main(click)

    def tray_start(self, source: str) -> None:
        """The tray menu's Start item (it hops to the main thread itself)."""
        self.app._tray._start(source)

    def tray_stop(self) -> None:
        self.app._tray._on_stop_recording()

    def session_hotkey(self, source: str) -> None:
        """The session hotkey's path, with *source* as the configured source
        (in memory only, restored at once; never saved)."""
        def press() -> None:
            config = self.app._config
            saved, config.audio_source = config.audio_source, source
            try:
                self.app._toggle_session()
            finally:
                config.audio_source = saved
        self.on_main(press)

    # ── conditions ──

    def live_capture_running(self) -> bool:
        capture = self.app._live_capture
        return (self.app._live_typing and capture is not None
                and capture.recorder is not None and capture.recorder.is_alive())

    def session_running(self) -> bool:
        recorder = self.app._recorder
        return self.app._recording and recorder is not None and recorder.is_alive()

    def teardown_done(self) -> bool:
        thread = self.app._teardown_thread
        return not self.app._recording and (thread is None or not thread.is_alive())

    def wait_live_capture(self, label: str) -> bool:
        ok = self.wait_until(self.live_capture_running, 20)
        check(ok, f"{label}: live typing's own capture running")
        if ok:
            time.sleep(1.5)  # let the loopback settle before the first word
        return ok

    def wait_session(self, label: str) -> bool:
        ok = self.wait_until(self.session_running, 20)
        check(ok, f"{label}: session recorder running")
        if ok:
            time.sleep(1.5)
        return ok

    def wait_teardown(self, label: str) -> bool:
        return check(self.wait_until(self.teardown_done, 180, step=0.5),
                     f"{label}: session saved")

    def say_and_expect_typed(self, label: str, sentence: str, timeout: float = 40) -> bool:
        before = len(self.typed)
        player = speak(sentence)
        ok = self.wait_until(lambda: mostly_in(sentence, "".join(self.typed[before:])),
                             timeout, step=0.5)
        player.wait(timeout=30)
        got = "".join(self.typed[before:]).strip()  # send_text gets one character at a time
        return check(ok, f"{label}: speech typed ({got!r})")

    def say_and_let_settle(self, sentence: str, settle_s: float = 8) -> None:
        player = speak(sentence)
        player.wait(timeout=30)
        time.sleep(settle_s)  # past the pause that ends the utterance, plus transcription

    def last_file_text(self) -> str:
        return self.files[-1].read_text(encoding="utf-8") if self.files else ""

    def quit(self) -> None:
        self.on_main(self.app._quit)


# ── scenarios ───────────────────────────────────────────────────────

def system_session_with_live_typing(d: Driver) -> None:
    print("\n== System session, live typing on ==", flush=True)
    d.click_switch()
    if not d.wait_live_capture("on"):
        return
    d.say_and_expect_typed("before the session", PRE)

    files_before = len(d.files)
    d.click_start_stop(AUDIO_SOURCE_SYSTEM)
    s = d.state()
    check(s.recording and s.live and s.switch, "System session started: live typing stays on")
    check(s.capture is None, "System session started: live typing's own capture handed over")
    if not d.wait_session("System session"):
        return
    d.say_and_expect_typed("during the session", DURING)

    d.click_start_stop()
    if d.wait_live_capture("after the session"):
        s = d.state()
        check(s.live and s.switch, "after the session: live typing still on")
        d.say_and_expect_typed("after the session", AFTER)
    d.wait_teardown("System session")
    s = d.state()
    check(s.status.startswith("Live typing on"), f"after the session: status {s.status!r}")
    check(len(d.files) == files_before + 1, "session file written")
    text = d.last_file_text()
    check(mostly_in(DURING, text), "session file has the session's speech")
    check(none_in(PRE, text, COMMON), "session file has no pre-session text")
    check(none_in(AFTER, text, COMMON), "session file has no post-session text")


def quick_start_stop(d: Driver) -> None:
    print("\n== System session started and stopped at once, live typing on ==", flush=True)
    if not d.on_main(d.live_capture_running):
        check(False, "precondition: live typing on with its own capture")
        return

    # Start then stop in one main-thread turn, before the session's recorder
    # can open (the window's button is busy mid-start, so call the paths
    # the button and the session hotkey share).
    d.on_main(lambda: (d.app._start_recording(AUDIO_SOURCE_SYSTEM), d.app._stop_recording()))
    if d.wait_live_capture("handed back"):
        d.say_and_expect_typed("after a quick start/stop", "Nothing was lost in that quick handover.")
    d.wait_teardown("quick session")


def turn_on_during_system_session(d: Driver) -> None:
    print("\n== Live typing turned on during a System session ==", flush=True)
    d.click_switch()  # off
    check(d.wait_until(lambda: not d.app._live_typing and d.app._live_capture is None, 5),
          "live typing off before the session")
    d.click_start_stop(AUDIO_SOURCE_SYSTEM)
    if not d.wait_session("System session"):
        return
    d.click_switch()
    s = d.state()
    check(s.live and s.switch and s.capture is None,
          "turned on during a System session: allowed, no separate capture")
    d.say_and_expect_typed("during the session", "Late switches still catch every word.")
    d.click_start_stop()
    if d.wait_live_capture("after the session"):
        d.say_and_expect_typed("after the session", "And it keeps going once the session ends.")
    d.wait_teardown("System session")


def mic_session_switches_off(d: Driver, source: str, start, stop, via: str) -> None:
    print(f"\n== {source} session ({via}), live typing on ==", flush=True)
    if not d.state().live:
        d.click_switch()
    if not d.wait_live_capture("on"):
        return
    d.notices.clear()
    start()
    ok = d.wait_until(lambda: d.app._recording and not d.app._live_typing, 10)
    s = d.state()
    check(ok and not s.switch and s.capture is None,
          f"{source} session started: live typing off, switch off, capture gone")
    check(any(NOTICE_MIC_OFF in n for n in d.notices), f"{source} session: tray notice")
    d.wait_session(f"{source} session")

    d.notices.clear()
    d.click_switch()
    s = d.state()
    check(not s.live and not s.switch and s.capture is None,
          f"{source} session: turning on is refused, switch snaps back off")
    check(any(NOTICE_REFUSED in n for n in d.notices), f"{source} session: refusal notice")

    typed_before = len(d.typed)
    stop()
    d.wait_teardown(f"{source} session")
    time.sleep(3)
    s = d.state()
    check(not s.live and not s.switch and s.capture is None,
          f"after the {source} session: live typing stays off")
    check(len(d.typed) == typed_before, f"{source} session: nothing typed")


def system_session_live_off(d: Driver) -> None:
    print("\n== System session, live typing off ==", flush=True)
    if d.state().live:
        d.click_switch()
    d.wait_until(lambda: not d.app._live_typing, 5)
    typed_before, files_before = len(d.typed), len(d.files)
    d.click_start_stop(AUDIO_SOURCE_SYSTEM)
    if not d.wait_session("System session"):
        return
    d.say_and_let_settle(DURING)
    d.click_start_stop()
    d.wait_teardown("System session")
    s = d.state()
    check(not s.live and not s.switch and s.capture is None,
          "live typing off throughout, no capture of its own")
    check(len(d.typed) == typed_before, "nothing typed")
    check(len(d.files) == files_before + 1 and mostly_in(DURING, d.last_file_text()),
          "session file has the speech")


def run(d: Driver) -> None:
    ok = d.wait_until(lambda: d.app._worker is not None and d.app._worker.loaded, 240, step=0.5)
    if not check(ok, "model loaded"):
        return
    system_session_with_live_typing(d)
    quick_start_stop(d)
    turn_on_during_system_session(d)
    mic_session_switches_off(d, "Mic", lambda: d.tray_start(AUDIO_SOURCE_MIC), d.tray_stop, "tray")
    mic_session_switches_off(d, "Both", lambda: d.session_hotkey(AUDIO_SOURCE_BOTH),
                             lambda: d.session_hotkey(AUDIO_SOURCE_BOTH), "session hotkey")
    system_session_live_off(d)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    work = Path(tempfile.mkdtemp(prefix="hearsay_sessioncheck_"))
    logging.basicConfig(
        filename=work / "check.log", level=logging.INFO, encoding="utf-8",
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    from hearsay.utils.single_instance import SingleInstance
    instance = SingleInstance()
    if not instance.acquire():
        print("Hearsay is running: quit it first (only one instance at a time).")
        return 2

    import hearsay.app as app_module
    from hearsay.config import ConfigManager

    if not ConfigManager().config.setup_complete:
        print("Setup is not complete: run Hearsay once and finish the wizard.")
        return 2

    typed: list[str] = []
    notices: list[str] = []
    files: list[Path] = []

    # Record what would be typed; never inject keystrokes into the desktop.
    app_module.keyboard_output = SimpleNamespace(
        send_text=typed.append, any_key_held=lambda: False, hearsay_focused=lambda: False)

    class RecordingTray(app_module.SystemTrayIcon):
        def notify(self, message: str, title: str | None = None) -> None:
            notices.append(message)
            print(f"  (tray) {message}", flush=True)
            super().notify(message, title)

    class TempWriter(app_module.MarkdownWriter):
        """Session transcripts go to the temp folder, never the user's."""

        def __init__(self, output_dir, title=None) -> None:
            super().__init__(work / "transcripts", title)

        def finalize(self, total_duration=None):
            path = super().finalize(total_duration)
            files.append(Path(path))
            return path

    app_module.SystemTrayIcon = RecordingTray
    app_module.MarkdownWriter = TempWriter

    app = app_module.HearsayApp()
    driver = Driver(app, typed, notices, files)

    def drive() -> None:
        try:
            deadline = time.monotonic() + 30
            while app._window is None or app._worker is None:
                if time.monotonic() > deadline:
                    raise TimeoutError("app services did not start")
                time.sleep(0.05)
            run(driver)
        except Exception as exc:
            logging.getLogger(__name__).exception("driver failed")
            check(False, f"driver crashed: {exc!r}")
        finally:
            try:
                driver.quit()
            except Exception:
                os._exit(3)

    threading.Thread(target=drive, daemon=True, name="CheckDriver").start()
    try:
        app.run()
    finally:
        instance.release()
    print(f"\nLogs and transcripts: {work}")
    print(f"FAILED: {len(FAILURES)} check(s)" if FAILURES else "ALL CHECKS PASSED", flush=True)
    os._exit(1 if FAILURES else 0)  # don't wait on leftover daemon threads


if __name__ == "__main__":
    sys.exit(main())
