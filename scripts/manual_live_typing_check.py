"""Live-typing acceptance check (#16): model wait, failures, silence, device
changes. REQUIRES speakers, a GPU or patience, and ~5 minutes.

    python scripts/manual_live_typing_check.py [--silence-s N] [--skip-device-switch]

Runs the real app from source (``HearsayApp``: Tk main window, tray, worker,
recorders, endpoint watcher, hotkeys) and drives it the way a user would:
the main window's Live typing switch is clicked through the widget itself.
What the app *would* type is recorded instead of sent as keystrokes, so the
check never types into whatever window has focus (``SendInput`` itself is
covered by the #18 hands-on check). Tray notices still pop up for real and
are also recorded.

Two runs, each in its own process (each needs a fresh Tk root):

1. ``model-fail``: model loading is forced to fail after 3 s.
   - Switched on while loading: the switch stays on, waiting status shows.
   - The failure switches it off with a notice; all of it shows off.
   - Turning it on afterwards is refused with a notice.
2. ``main``: the configured model, its load delayed by 3 s so the switch can
   be flipped mid-load.
   - Switched on while loading: waiting status, then typing starts by itself.
   - Windows TTS speech is typed.
   - ``--silence-s`` (default 150, past the 60 s no-audio alert) of silence
     raises no notice and live typing stays on.
   - Default output switched between the two active render devices (real
     Windows default change, restored afterwards): typing keeps working on
     each. Skipped with ``--skip-device-switch`` or fewer than two outputs.
   - Forced capture failures (recorder ``on_fatal``, ``on_source_lost``, and
     a silently dead recorder thread caught by the watchdog) each switch live
     typing off with "Live typing stopped: system audio capture failed".

Plays audible speech and briefly changes the default output device: run it
only when no real Hearsay session is active (check the log for recent
``Utterance ... transcribed`` lines). It takes Hearsay's single-instance lock,
so it refuses to run while Hearsay is open. Logs go to a temp file, not to
Hearsay's own log.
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

LOAD_DELAY_S = 3.0
NOTICE_FAILED = "Live typing stopped: system audio capture failed"
STATUS_FAILED = "Live typing stopped — system audio capture failed"


def _arg(name: str, default: str) -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


# ── Parent: run each scenario in its own process ─────────────────────

def _parent() -> int:
    log_dir = Path(tempfile.mkdtemp(prefix="hearsay_livetypingcheck_"))
    failed = []
    for scenario in ("model-fail", "main"):
        print(f"\n== {scenario} ==", flush=True)
        log_file = log_dir / f"{scenario}.log"
        code = subprocess.call([sys.executable, __file__, "--scenario", scenario,
                                "--log", str(log_file), *sys.argv[1:]])
        if code != 0:
            failed.append(f"{scenario} (exit {code})")
    print(f"\nLogs: {log_dir}")
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    print("ALL CHECKS PASSED")
    return 0


# ── Child: one app instance, driven from a background thread ─────────

FAILURES: list[str] = []


def check(cond: bool, msg: str) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}", flush=True)
    if not cond:
        FAILURES.append(msg)
    return cond


def skip(msg: str) -> None:
    print(f"  [SKIP] {msg}", flush=True)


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


class Driver:
    """Drives one HearsayApp from a background thread; every read or action
    on app state hops onto the Tk main thread."""

    def __init__(self, app, typed: list[str], notices: list[str]) -> None:
        self.app = app
        self.typed = typed
        self.notices = notices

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
            recorder = capture.recorder if capture else None
            return SimpleNamespace(
                live=app._live_typing,
                switch=bool(window._live_typing_switch.get()),
                status=window._status_label.cget("text"),
                capture=capture,
                recorder=recorder,
                recording=recorder is not None and recorder.is_alive(),
                loaded=app._worker is not None and app._worker.loaded,
                model_failed=app._model_failed,
            )
        return self.on_main(read)

    def click_switch(self) -> None:
        """A user's click on the main window's Live typing switch."""
        self.on_main(lambda: self.app._window._live_typing_switch.toggle())

    def wait_for_services(self) -> None:
        deadline = time.monotonic() + 30
        while self.app._window is None or self.app._worker is None:
            if time.monotonic() > deadline:
                raise TimeoutError("app services did not start")
            time.sleep(0.05)

    def expect_off(self, label: str, notice: str, status: str) -> None:
        s = self.state()
        check(not s.live and not s.switch and s.capture is None,
              f"{label}: live typing off, switch off, capture gone")
        check(any(notice in n for n in self.notices), f"{label}: tray notice {notice!r}")
        check(s.status == status, f"{label}: status {s.status!r}")

    def expect_typed(self, label: str, sentence: str, timeout: float = 40) -> bool:
        before = len(self.typed)
        player = speak(sentence)
        want = words(sentence)

        def heard() -> bool:
            got = words("".join(self.typed[before:]))
            return len(want & got) >= len(want) // 2

        ok = self.wait_until(heard, timeout, step=0.5)
        player.wait(timeout=30)
        got = "".join(self.typed[before:]).strip()  # send_text gets one character at a time
        return check(ok, f"{label}: speech typed ({got!r})")

    def turn_on_and_wait_capture(self, label: str) -> bool:
        self.click_switch()
        return check(self.wait_until(lambda: self.state_quick_recording(), 20),
                     f"{label}: live typing on, standalone recorder running")

    def state_quick_recording(self) -> bool:
        capture = self.app._live_capture
        return (self.app._live_typing and capture is not None
                and capture.recorder is not None and capture.recorder.is_alive())

    def quit(self) -> None:
        self.on_main(self.app._quit)


def scenario_model_fail(d: Driver) -> None:
    d.wait_for_services()
    d.click_switch()
    s = d.state()
    check(not s.loaded, "switched on while the model is still loading")
    check(s.live and s.switch, "waiting: switch stays on")
    check(s.status == "Live typing waits for the model…", f"waiting: status {s.status!r}")
    check(s.capture is None, "waiting: no capture started yet")

    ok = d.wait_until(lambda: d.app._model_failed, LOAD_DELAY_S + 30)
    check(ok, "model load failed (forced)")
    s = d.state()
    check(not s.live and not s.switch and s.capture is None,
          "model failure while waiting: live typing off, switch off")
    check(any("failed to load" in n and "Live typing has been switched off." in n
              for n in d.notices), "model failure while waiting: tray notice says it switched off")
    check(s.status == "Model failed to load — check Settings", f"model failure: status {s.status!r}")

    d.notices.clear()
    d.click_switch()
    s = d.state()
    check(not s.live and not s.switch and s.capture is None,
          "after a failed model: turning on is refused, switch snaps back off")
    check(any("Can't turn on live typing" in n for n in d.notices),
          "after a failed model: refusal tray notice")
    check(not d.typed, "nothing typed")


def scenario_main(d: Driver, silence_s: float, device_switch: bool) -> None:
    d.wait_for_services()
    d.click_switch()
    s = d.state()
    check(not s.loaded, "switched on while the model is still loading")
    check(s.live and s.switch, "waiting: switch stays on")
    check(s.status == "Live typing waits for the model…", f"waiting: status {s.status!r}")
    check(s.capture is None, "waiting: no capture started yet")

    ok = d.wait_until(d.state_quick_recording, 240, step=0.5)
    check(ok, "model loaded: typing started by itself (standalone recorder running)")
    s = d.state()
    check(s.live and s.switch, "model loaded: switch still on")
    check(s.status.startswith("Live typing on"), f"model loaded: status {s.status!r}")
    if not ok:
        return
    time.sleep(1.5)  # let the loopback settle before the first word
    d.expect_typed("after model load", "The quick brown fox jumps over the lazy dog.")

    # Silence: nothing playing must raise no alarm.
    if silence_s > 0:
        print(f"  ... {silence_s:.0f} s of silence (keep other audio quiet)", flush=True)
        d.notices.clear()
        recorder = d.state().recorder
        time.sleep(silence_s)
        s = d.state()
        check(not d.notices, f"silence: no tray notice ({d.notices!r})")
        check(s.live and s.switch and s.recording and s.recorder is recorder,
              "silence: live typing still on, same recorder alive")
        check(s.status.startswith("Live typing on"), f"silence: status {s.status!r}")

    if device_switch:
        _check_device_switch(d)

    # Forced capture failures, each from a fresh turn-on.
    for label, force in (
        ("on_fatal", lambda r: r.on_fatal(RuntimeError("forced capture failure (test)"))),
        ("source lost", lambda r: r.on_source_lost("system")),
    ):
        if label != "on_fatal" and not d.turn_on_and_wait_capture(f"{label} setup"):
            continue
        d.notices.clear()
        recorder = d.state().recorder
        threading.Thread(target=force, args=(recorder,), daemon=True).start()
        check(d.wait_until(lambda: not d.app._live_typing, 5), f"{label}: switched off")
        d.expect_off(label, NOTICE_FAILED, STATUS_FAILED)
        # The failed capture's recorder is stopped, not leaked.
        check(_wait_thread_exit(recorder, 15), f"{label}: failed capture's recorder stopped")

    if d.turn_on_and_wait_capture("watchdog setup"):
        d.notices.clear()
        recorder = d.state().recorder
        recorder.stop()  # exits without reporting (stopped() suppresses on_fatal)
        check(d.wait_until(lambda: not d.app._live_typing, 12),
              "watchdog: dead recorder thread found, switched off")
        d.expect_off("watchdog", NOTICE_FAILED, STATUS_FAILED)

    # Back on after all that: still works.
    if d.turn_on_and_wait_capture("recovery"):
        time.sleep(1.5)
        d.expect_typed("after the failures", "Typing still works after the forced failures.")


def _wait_thread_exit(thread, timeout: float) -> bool:
    thread.join(timeout)
    return not thread.is_alive()


def _check_device_switch(d: Driver) -> None:
    import comtypes
    from pycaw.constants import ERole
    from pycaw.pycaw import AudioUtilities, EDataFlow, DEVICE_STATE

    comtypes.CoInitialize()
    enumerator = AudioUtilities.GetDeviceEnumerator()
    roles = (ERole.eConsole, ERole.eMultimedia, ERole.eCommunications)
    original = {role: enumerator.GetDefaultAudioEndpoint(EDataFlow.eRender.value, role.value).GetId()
                for role in roles}
    current = original[ERole.eMultimedia]
    actives = enumerator.EnumAudioEndpoints(EDataFlow.eRender.value, DEVICE_STATE.ACTIVE.value)
    others = [actives.Item(i).GetId() for i in range(actives.GetCount())]
    others = [dev for dev in others if dev != current]
    if not others:
        skip("device switch: only one active output device")
        return
    other = others[0]

    def switch_to(dev_id: str, label: str) -> bool:
        AudioUtilities.SetDefaultDevice(dev_id, roles=[ERole.eConsole, ERole.eMultimedia])
        ok = d.wait_until(lambda: d.app._endpoint.endpoint_id == dev_id, 15)
        name = d.on_main(lambda: d.app._endpoint.name)
        check(ok, f"device switch: app follows the default output to {name!r} ({label})")
        time.sleep(3)  # the loopback reopens on the new output
        s = d.state()
        check(s.live and s.switch and s.recording, f"device switch ({label}): live typing still on")
        check(s.status.startswith("Live typing on"), f"device switch ({label}): status {s.status!r}")
        return ok

    try:
        if switch_to(other, "away"):
            d.expect_typed("on the other output", "Now the sound comes out of the other device.")
        if switch_to(current, "back"):
            d.expect_typed("back on the original output", "And now it is back where it started.")
    finally:
        for role, dev_id in original.items():
            try:
                AudioUtilities.SetDefaultDevice(dev_id, roles=[role])
            except Exception as exc:
                print(f"  !! could not restore the default output for {role}: {exc}", flush=True)


def _child(scenario: str) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(
        filename=_arg("--log", os.path.join(tempfile.gettempdir(), "hearsay_livetypingcheck.log")),
        level=logging.INFO, encoding="utf-8",
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    from hearsay.utils.single_instance import SingleInstance
    instance = SingleInstance()
    if not instance.acquire():
        print("  Hearsay is running: quit it first (only one instance at a time).")
        return 2

    import hearsay.app as app_module
    from hearsay.config import ConfigManager
    from hearsay.transcription.engine import TranscriptionEngine

    if not ConfigManager().config.setup_complete:
        print("  Setup is not complete: run Hearsay once and finish the wizard.")
        return 2

    typed: list[str] = []
    notices: list[str] = []

    # Record what would be typed; never inject keystrokes into the desktop.
    app_module.keyboard_output = SimpleNamespace(
        send_text=typed.append, any_key_held=lambda: False, hearsay_focused=lambda: False)

    class RecordingTray(app_module.SystemTrayIcon):
        def notify(self, message: str, title: str | None = None) -> None:
            notices.append(message)
            print(f"  (tray) {message}", flush=True)
            super().notify(message, title)

    app_module.SystemTrayIcon = RecordingTray

    real_load = TranscriptionEngine.load

    def delayed_load(self) -> None:
        time.sleep(LOAD_DELAY_S)
        if scenario == "model-fail":
            raise RuntimeError("forced model-load failure (test)")
        real_load(self)

    TranscriptionEngine.load = delayed_load

    app = app_module.HearsayApp()
    driver = Driver(app, typed, notices)

    def drive() -> None:
        try:
            if scenario == "model-fail":
                scenario_model_fail(driver)
            else:
                scenario_main(driver, float(_arg("--silence-s", "150")),
                              "--skip-device-switch" not in sys.argv)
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
    print(f"  {len(FAILURES)} failure(s)" if FAILURES else "  scenario passed", flush=True)
    sys.stdout.flush()
    os._exit(1 if FAILURES else 0)  # don't wait on leftover daemon threads


if __name__ == "__main__":
    if "--scenario" in sys.argv:
        sys.exit(_child(_arg("--scenario", "main")))
    sys.exit(_parent())
