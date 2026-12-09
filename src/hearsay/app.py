"""Application orchestrator: ties together tray, audio, transcription, and UI."""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import customtkinter as ctk

from hearsay.audio.endpoints import (
    AudioRoute,
    EndpointWatcher,
    OutputEndpoint,
    describe,
    plan_route,
    register_device_changes,
)
from hearsay.audio.mic_service import MicService
from hearsay.audio.recorder import AudioRecorder
from hearsay.config import ConfigManager
from hearsay.constants import (
    APP_NAME,
    AUDIO_SOURCE_BOTH,
    AUDIO_SOURCE_MIC,
    AUDIO_SOURCE_SYSTEM,
    TRANSCRIPT_POLL_MS,
)
from hearsay.dictation.hotkeys import (
    HotkeyListener,
    KeyRouter,
    async_key_down,
    display_binding,
)
from hearsay.dictation import keyboard_output
from hearsay.dictation.live_typer import LiveTyper
from hearsay.dictation.paster import Paster
from hearsay.dictation.push_to_talk import Dictation, DictationController
from hearsay.output.markdown_writer import MarkdownWriter
from hearsay.transcription.engine import TranscriptionEngine, TranscriptionResult
from hearsay.transcription.worker import TranscriptionWorker, WorkerSession
from hearsay.ui.about_window import AboutWindow
from hearsay.ui.main_window import MainWindow
from hearsay.ui.settings_window import SettingsWindow
from hearsay.ui.theme import apply_theme
from hearsay.ui.tray import SystemTrayIcon
from hearsay.ui.wizard import SetupWizard
from hearsay.ui.window_icon import apply_window_icon
from hearsay.utils.threading_utils import safe_after

log = logging.getLogger(__name__)

_LIVE_TYPING_ON_STATUS = "Live typing on — click into the window to type into"
_LIVE_TYPING_WAITS_STATUS = "Live typing waits for the model…"
# The config load notice is shown once ever, so it is retried once a second
# until the tray icon shows; after this many seconds the wait is logged.
_LOAD_NOTICE_WARN_S = 60


def _engine_key(config) -> tuple:
    """The config fields that require a model reload when they change."""
    return (config.model_name, config.device, config.compute_type,
            config.language, config.vad_filter)


def _stop_and_join(recorder: AudioRecorder) -> None:
    """Stop *recorder* and wait (up to 60 s) for its thread to exit, so it no
    longer holds the audio devices. Blocking: call off the main thread."""
    recorder.stop()
    recorder.join(timeout=5)
    waited = 5
    while recorder.is_alive() and waited < 60:
        log.warning("Recorder thread still running after %ds; continuing to wait", waited)
        recorder.join(timeout=5)
        waited += 5
    if recorder.is_alive():
        log.error(
            "Recorder thread did not exit after %ds — audio devices "
            "may still be held (next start will retry opening them)",
            waited,
        )


@dataclass(frozen=True)
class _LiveTarget:
    """Where a recorder's results may be typed: against its capture
    *origin*, and only while live typing is still in generation *gen*."""

    origin: float
    gen: int


def _live_target(recorder: AudioRecorder | None, gen: int) -> _LiveTarget | None:
    """The target *recorder*'s results are typed against, or None when they
    must not be typed: only system-only capture feeds live typing (the
    standalone capture, or a System session). Also None before its capture
    begins — it has produced nothing to type yet."""
    if recorder is None or recorder.source != AUDIO_SOURCE_SYSTEM:
        return None
    origin = recorder.capture_origin
    return None if origin is None else _LiveTarget(origin, gen)


@dataclass
class _EndedSession:
    """What a stopped session's background teardown finishes off."""

    recorder: AudioRecorder | None
    session: WorkerSession | None
    writer: MarkdownWriter | None
    start_time: float | None
    results: queue.Queue
    holds_mic: bool  # the session acquire()d the mic service
    live_gen: int  # the live-typing generation at stop

    def live_target(self) -> _LiveTarget | None:
        """Where its drained results may still be typed (read once the
        recorder has exited, so its capture origin is final)."""
        return _live_target(self.recorder, self.live_gen)


class _LiveCapture:
    """Live typing's standalone system-only capture, outside a session: a
    worker session with its own result queue, and (once the devices are
    free) a system-audio recorder. Nothing it hears is written to disk."""

    def __init__(self, session: WorkerSession, results: queue.Queue) -> None:
        self.session = session
        self.results = results
        self.recorder: AudioRecorder | None = None

    def start_recorder(self, loopback_device_name: str | None,
                       on_failed: Callable[[object], None]) -> None:
        """Start the system-audio recorder. *on_failed(reason)* is called
        from its thread if it fails or loses system audio."""
        self.recorder = AudioRecorder(
            on_utterance=self.session.submit_utterance,
            source=AUDIO_SOURCE_SYSTEM,
            loopback_device_name=loopback_device_name,
            on_fatal=on_failed,
            on_source_lost=lambda source: on_failed(f"{source} lost"),
            # No no-audio handler: silence just means nothing to type.
        )
        self.recorder.start()

    def recorder_died(self) -> bool:
        """Whether the started recorder's thread has exited unexpectedly."""
        return self.recorder is not None and not self.recorder.is_alive()

    def live_target(self, gen: int) -> _LiveTarget | None:
        return _live_target(self.recorder, gen)

    def shut_down(self, release_devices: Callable[[], None]) -> None:
        """Blocking (call off the main thread): join the recorder, release
        the devices, then close the worker session, dropping what it still
        produces."""
        if self.recorder is not None:
            _stop_and_join(self.recorder)
        release_devices()
        self.session.close(timeout=30)


class HearsayApp:
    """Main application class.

    App-lifetime services — the transcription worker (model loaded once) and
    the mic service (one mic stream) — start at launch and stop at quit. A
    recording session only creates a recorder, a worker session, and a writer.

    Session start/stop always run on the Tk main thread: the main window
    calls them directly, the tray marshals onto it, so the two can't diverge.

    Live typing (see ``LiveTyper``) is app-lifetime too, and always off at
    launch. The main-window switch, the hotkey and the tray item all go
    through ``_set_live_typing`` on the main thread (hotkey and tray via
    ``safe_after``), so the switch and the tray check mark always agree, and
    every on/off change shows a tray notification. Outside a session it runs a standalone system-only capture — its
    own recorder and worker session, results offered to the typer and shown
    in the live transcript, nothing written to disk. It shares the session's
    device handover: whichever recorder stops next installs
    ``_devices_released``, and whichever starts next waits on it.

    Sessions: a System session takes over from the standalone capture (about
    a 1 s gap; the utterance in progress is cut) and its results are offered
    to the typer too — the writer still gets only session results — and the
    standalone capture resumes once the session's devices are released. A Mic
    or Both session switches live typing off (with a notice) for good, and
    turning it on during one is refused: the microphone is never typed live.

    Switched on while the model loads, it stays on and its capture starts
    once the model is ready; a failed model refuses it or switches it off, as
    does a capture failure (loudly). Silence is not a failure: the standalone
    capture has no no-audio handler, because loopback is silent whenever
    nothing plays, and nothing it hears is persisted. A muted or wrong output
    device therefore types nothing without a warning (a README known limit);
    a System session keeps its usual no-audio warning.
    """

    def __init__(self) -> None:
        self._config_manager = ConfigManager()
        self._config = self._config_manager.config

        # Output endpoint (headset/speakers) and the capture route it implies;
        # None until detected when the services start.
        self._endpoint_watcher: EndpointWatcher | None = None
        self._endpoint = OutputEndpoint()
        self._route: AudioRoute | None = None

        # App-lifetime services (started in run() / after the setup wizard)
        self._mic_service = self._make_mic_service()
        self._worker: TranscriptionWorker | None = None
        self._dictation: DictationController | None = None
        # Global hotkeys: push-to-talk key + session/window combos
        self._hotkeys: KeyRouter | None = None
        self._hotkey_listener: HotkeyListener | None = None
        # Recorder gated by the push-to-talk capture in progress (None outside a session)
        self._ptt_recorder: AudioRecorder | None = None
        self._paster = Paster()
        self._engine_key: tuple | None = None
        self._model_failed = False  # last load failed; sessions are refused
        self._quitting = False
        self._tray: SystemTrayIcon | None = None

        # Per-session components
        self._recorder: AudioRecorder | None = None
        self._session: WorkerSession | None = None
        self._writer: MarkdownWriter | None = None
        self._transcript_queue: queue.Queue = queue.Queue()

        # State
        self._recording = False
        # The session's source while recording — known from start, before
        # its recorder exists (live typing's turn-on checks it).
        self._session_source: str | None = None
        self._recording_start_time: float | None = None
        self._teardown_thread: threading.Thread | None = None
        # Set once the previous session's recorder has exited and released the
        # audio devices — all a new session has to wait for (not the slower
        # transcription drain and file finalization).
        self._devices_released = threading.Event()
        self._devices_released.set()
        # Incremented on every start/stop so a slow session start can detect
        # that its session was cancelled before it starts the recorder.
        self._session_gen = 0
        # True once the current session has acquire()d the mic service; the
        # teardown releases it (closing the mic in release-when-idle mode).
        self._session_holds_mic = False

        # Live typing (main thread): the visible on/off state — always off at
        # launch, never persisted — the app-lifetime typer, and the standalone
        # system-only capture feeding it outside a session (None when off).
        self._live_typing = False
        self._live_typer: LiveTyper | None = None
        self._live_capture: _LiveCapture | None = None
        self._live_gen = 0  # bumped on every on/off, so a slow start can tell it was cancelled
        self._live_stop_thread: threading.Thread | None = None

        # UI
        apply_theme()
        self._root = ctk.CTk()
        self._root.withdraw()  # Hidden root window
        self._root.title(APP_NAME)
        apply_window_icon(self._root)
        self._window: MainWindow | None = None

    def run(self) -> None:
        """Start the application."""
        log.info("Starting %s", APP_NAME)

        # Tray callbacks run on the pystray thread: hop to the Tk main thread.
        self._tray = SystemTrayIcon(
            on_start_recording=lambda src: safe_after(self._root, 0, self._start_recording, src),
            on_stop_recording=lambda: safe_after(self._root, 0, self._stop_recording),
            on_show_window=lambda: safe_after(self._root, 0, self._show_window),
            on_open_settings=self._open_settings,
            on_open_output_dir=self._open_output_dir,
            on_open_about=self._open_about,
            on_quit=lambda: safe_after(self._root, 0, self._quit),
            on_toggle_live_typing=lambda: safe_after(self._root, 0, self._toggle_live_typing),
        )
        tray_thread = threading.Thread(target=self._tray.run, daemon=True, name="TrayIcon")
        tray_thread.start()
        if self._config_manager.load_notice:
            # E.g. upgrading moved the live-typing hotkey off a taken Ctrl+Alt+T.
            safe_after(self._root, 1000, self._show_load_notice,
                       self._config_manager.load_notice, 1)

        self._window = MainWindow(
            self._root,
            on_start=self._start_recording,
            on_stop=self._stop_recording,
            initial_source=self._config.audio_source,
            on_source_change=self._on_source_change,
            on_live_typing_toggle=self._set_live_typing,
        )
        self._refresh_info()
        self._window.set_ptt_key(display_binding(self._config.ptt_key))

        if not self._config.setup_complete:
            # The wizard picks (and downloads) the model; services start after it.
            self._window.set_status("Finish setup to start")
            self._window.set_busy(True)
            self._root.after(500, self._show_wizard)
        else:
            self._start_services()

        self._root.mainloop()

    # ── App-lifetime services ──────────────────────────────────────

    def _make_engine(self) -> TranscriptionEngine:
        return TranscriptionEngine(
            model_name=self._config.model_name,
            device=self._config.device,
            compute_type=self._config.compute_type,
            language=self._config.language,
            vad_filter=self._config.vad_filter,
            beam_size=self._config.beam_size,
        )

    def _mic_name(self) -> str:
        """The mic to use: the headset's own mic on a headset, else the configured one."""
        if self._route is not None:
            return self._route.mic_name
        return self._config.mic_device_name

    def _make_mic_service(self) -> MicService:
        return MicService(
            self._mic_name(),
            release_when_idle=self._config.release_mic_when_idle,
        )

    def _start_services(self) -> None:
        """Start the mic service and load the model (once, for the app's lifetime)."""
        if self._worker is not None:
            return
        # Detect headset/speakers first, so the mic opens on the right device.
        self._start_endpoint_watcher()
        if self._mic_service.device_name != self._mic_name():
            self._mic_service = self._make_mic_service()  # not started yet
        self._mic_service.start()
        self._engine_key = _engine_key(self._config)
        self._worker = TranscriptionWorker(
            self._make_engine(),
            on_loaded=lambda: safe_after(self._root, 0, self._on_model_loaded),
            on_load_failed=lambda exc: safe_after(self._root, 0, self._on_model_failed, exc),
        )
        self._worker.start()
        self._live_typer = LiveTyper(
            send_text=keyboard_output.send_text,
            any_key_held=keyboard_output.any_key_held,
            hearsay_focused=keyboard_output.hearsay_focused,
        )
        self._live_typer.start()
        self._start_hotkeys()
        self._set_status("Loading model...")
        if self._window:
            self._window.set_busy(False)

    # ── Output endpoint: headset or speakers ───────────────────────

    def _start_endpoint_watcher(self) -> None:
        """Detect the output now (blocks briefly), then follow device changes."""
        self._endpoint_watcher = EndpointWatcher(
            on_change=lambda ep: safe_after(self._root, 0, self._on_output_changed, ep),
            register=register_device_changes,
        )
        self._set_endpoint(self._endpoint_watcher.start())
        # Give the tray icon a moment to appear before a notification.
        safe_after(self._root, 3000, self._maybe_bluetooth_tip)

    def _on_output_changed(self, endpoint: OutputEndpoint) -> None:
        """Main thread: the default output changed (headset plugged/unplugged).

        The mic hot-swaps (about a 1 s gap; subscribers stay attached), the
        echo guard follows, and a running session's loopback moves to the new
        default output. The session keeps recording throughout.
        """
        if self._quitting:
            return
        previous, old_route = self._endpoint, self._route
        route = self._set_endpoint(endpoint)
        output_changed = endpoint.endpoint_id != previous.endpoint_id or endpoint.kind != previous.kind
        mic_changed = old_route is None or route.mic_label != old_route.mic_label
        if output_changed or mic_changed:
            # A fresh device list: a just-plugged mic is missing from the
            # stale one, and "" (default) may now be a different device.
            self._mic_service.reopen(route.mic_name, refresh_devices=True)
        if self._session is not None:
            self._session.set_echo_guard(route.echo_guard)
        if not output_changed:
            # Only the mics changed (one plugged in or removed): no output
            # notice, loopback stays where it is.
            if mic_changed:
                log.info("Microphone now %s", route.mic_label)
            return
        if not self._config.loopback_device_name:
            live = self._live_capture.recorder if self._live_capture else None
            for recorder in (self._recorder, live):
                if recorder is not None:
                    recorder.reopen_loopback()

        what = "headset" if endpoint.is_headset else "speakers"
        mic = route.mic_label
        notice = f"Switched to {what} ({endpoint.name or 'default output'}) — using {mic}"
        if self._recording:
            self._set_status(f"Recording... {notice}")
            if self._tray:
                self._tray.notify(notice)
        elif self._model_loaded():
            self._set_status(f"{'Live typing on' if self._live_typing else 'Ready'} — {notice}")
        self._maybe_bluetooth_tip()

    def _set_endpoint(self, endpoint: OutputEndpoint) -> AudioRoute:
        """Adopt *endpoint*: plan its route, log it, update the info line."""
        self._endpoint = endpoint
        self._route = route = plan_route(endpoint, self._config.mic_device_name)
        log.info("Output: %s -> mic %r, echo guard %s", describe(endpoint),
                 route.mic_name or "default", "on" if route.echo_guard else "off")
        self._refresh_info()
        return route

    def _show_load_notice(self, notice: str, waited_s: int) -> None:
        """Main thread: show the config load notice, retrying each second
        until the tray icon can take it or Hearsay quits. The change is
        already saved and won't be reported again, so it never gives up (at
        login the taskbar can take a while to appear)."""
        if self._quitting or self._tray is None or self._tray.notify(notice):
            return
        if waited_s == _LOAD_NOTICE_WARN_S:
            log.warning("Tray icon not shown after %ds; still waiting to show "
                        "the config notice: %s", waited_s, notice)
        safe_after(self._root, 1000, self._show_load_notice, notice, waited_s + 1)

    def _maybe_bluetooth_tip(self) -> None:
        """Once ever: explain why a Bluetooth headset mic sounds worse."""
        endpoint = self._endpoint
        if not (endpoint.is_headset and endpoint.bluetooth) or self._config.bluetooth_tip_shown:
            return
        if self._tray is None:
            return  # keep the tip for when it can be shown
        log.info("Bluetooth headset in use (%s): its mic runs in hands-free mode, "
                 "which lowers audio quality and transcription accuracy", endpoint.name)
        self._tray.notify(
            "Bluetooth headset detected. While its microphone is in use, Windows "
            "switches it to hands-free mode, which lowers audio quality — "
            "transcription may be less accurate than with a wired headset."
        )
        self._config.bluetooth_tip_shown = True
        self._config_manager.save()

    # ── Push-to-talk dictation ─────────────────────────────────────

    def _start_hotkeys(self) -> None:
        """Start push-to-talk and the global hotkeys (app lifetime)."""
        worker = self._worker
        self._dictation = DictationController(
            self._mic_service,
            submit_job=worker.submit,
            can_start=self._can_dictate,
            on_state=lambda state: safe_after(self._root, 0, self._set_ptt_state, state),
            on_text=self._on_dictation_text,
            on_capture_start=self._on_ptt_capture_start,
            on_capture_end=self._on_ptt_capture_end,
            on_done=self._on_dictation_done,
        )
        # Hotkey callbacks run inside the keyboard hook: hop to the Tk thread.
        self._hotkeys = KeyRouter(
            self._dictation,
            on_toggle_session=lambda: safe_after(self._root, 0, self._toggle_session),
            on_toggle_window=lambda: safe_after(self._root, 0, self._toggle_window),
            bindings=self._config_manager.bindings(),
            is_down=async_key_down,
            on_toggle_live_typing=lambda: safe_after(self._root, 0, self._toggle_live_typing),
        )
        self._hotkey_listener = HotkeyListener(self._hotkeys)
        self._hotkey_listener.start()

    def _toggle_session(self) -> None:
        """Session hotkey: start or stop, the same path as the window and tray."""
        if self._recording:
            log.info("Session hotkey: stopping")
            self._stop_recording()
        else:
            log.info("Session hotkey: starting")
            self._start_recording(self._config.audio_source)

    def _toggle_window(self) -> None:
        if self._window and not self._quitting:
            self._window.toggle()

    def _model_loaded(self) -> bool:
        """Whether the transcription model is ready (any thread)."""
        worker = self._worker
        return worker is not None and worker.loaded

    def _idle_status(self) -> str:
        """The status line outside a session, by live typing and the model."""
        loaded = self._model_loaded()
        if self._live_typing:
            return _LIVE_TYPING_ON_STATUS if loaded else _LIVE_TYPING_WAITS_STATUS
        return "Ready" if loaded else "Loading model..."

    def _can_dictate(self) -> bool:
        """Key-listener thread: may a push-to-talk press start a capture?

        Only with a loaded model; during a session too.
        """
        return not self._quitting and self._model_loaded()

    def _on_ptt_capture_start(self, started_at: float) -> None:
        """Key-listener thread: hold back live typing (push-to-talk wins), and
        during a session gate its mic segmenter so the dictated speech is not
        also transcribed as ordinary Local speech."""
        if self._live_typer is not None:
            self._live_typer.dictation_started(started_at)
        recorder = self._recorder if self._recording else None
        self._ptt_recorder = recorder  # the same recorder gets the release
        if recorder is not None:
            recorder.begin_dictation(started_at)

    def _on_ptt_capture_end(self, dictation: Dictation | None) -> None:
        """Key-listener thread: let live typing drop the system speech that
        overlapped the hold, ungate, and put a submitted dictation into the
        session's transcript (as Local, marked dictated). Outside a session a
        dictation is never written to disk."""
        if self._live_typer is not None:
            self._live_typer.dictation_finished(dictation)
        recorder, self._ptt_recorder = self._ptt_recorder, None
        if recorder is not None:
            recorder.end_dictation(dictation.ended if dictation else time.monotonic(), dictation)

    def _on_dictation_text(self, text: str) -> None:
        """Worker thread: list the dictation in the history."""
        safe_after(self._root, 0, self._add_dictation, text)

    def _on_dictation_done(self, dictation: Dictation) -> None:
        """Worker thread: paste the dictation (if it has text) once any
        part-typed live utterance is finished, so the paste never lands
        inside it; then let live typing resume — it waits so typed text
        can't land mid-paste."""
        typer = self._live_typer
        self._paster.paste_async(
            dictation.text,
            on_done=(lambda: typer.dictation_pasted(dictation)) if typer is not None else None,
            before=typer.wait_for_started_to_finish if typer is not None else None,
        )

    def _set_ptt_state(self, state: str) -> None:
        if self._window:
            self._window.set_ptt_state(state)

    def _add_dictation(self, text: str) -> None:
        if self._window:
            self._window.add_dictation(text)

    def _on_model_loaded(self) -> None:
        log.info("Model ready")
        self._model_failed = False
        if self._recording:
            return
        if self._live_typing and self._live_capture is None:
            # Switched on while the model was loading: start typing now.
            # (After a reload from Settings the capture is already running.)
            log.info("Model ready: live typing starts")
            self._start_live_capture(self._live_gen)
        self._set_status(self._idle_status())

    def _on_model_failed(self, exc: Exception) -> None:
        log.error("Model failed to load: %s", exc)
        self._model_failed = True
        # Waiting for the model, or a reload failed under live typing:
        # nothing would ever be typed.
        notice = f"The transcription model failed to load: {exc}"
        if self._live_typing:
            self._set_live_typing(False, notice=f"{notice} Live typing has been switched off.")
        elif self._tray:
            self._tray.notify(notice)
        self._set_status("Model failed to load — check Settings")

    def _apply_config_changes(self) -> None:
        """Apply saved settings: hotkeys at once; reload the model / reopen
        the mic if their settings changed."""
        self._config = self._config_manager.config
        self._refresh_info()
        if self._worker is None:
            return
        # Beam size is read on every transcribe() call: update the loaded
        # engine in place so the next job uses it, no reload. (A pending
        # reload's new engine already got it from _make_engine.)
        engine = self._worker.engine
        if engine is not None and engine.beam_size != self._config.beam_size:
            engine.beam_size = self._config.beam_size
            log.info("Beam size set to %d", engine.beam_size)
        key = _engine_key(self._config)
        if key != self._engine_key:
            log.info("Model settings changed; reloading model")
            self._engine_key = key
            self._worker.reload(self._make_engine())
            if not self._recording:
                # Live typing stays on through a reload; nothing is typed
                # until the new model is ready (_on_model_loaded says so).
                self._set_status(_LIVE_TYPING_WAITS_STATUS if self._live_typing
                                 else "Loading model...")
        if self._config.release_mic_when_idle != self._mic_service.release_when_idle:
            log.info("Release-mic-when-idle set to %s", self._config.release_mic_when_idle)
            self._mic_service.set_release_when_idle(self._config.release_mic_when_idle)
        if self._route is not None:
            self._set_endpoint(self._endpoint)  # the configured mic may have changed
        if self._mic_name() != self._mic_service.device_name:
            log.info("Microphone setting changed; reopening mic")
            self._mic_service.reopen(self._mic_name())
        if self._hotkeys is not None:
            self._hotkeys.set_bindings(self._config_manager.bindings())
        if self._window:
            self._window.set_ptt_key(display_binding(self._config.ptt_key))

    def _refresh_info(self) -> None:
        if self._window:
            if self._route is not None:
                mic = self._route.mic_label  # the mic actually recording
            else:
                mic = self._config.mic_device_name or "system default"
            self._window.set_info(
                model=self._config.model_name,
                device=f"{self._config.device.upper()} ({self._config.compute_type})",
                mic=f"Mic: {mic}",
            )
            self._window.set_badge(self._route.badge if self._route else "")

    # ── Wizard / settings ──────────────────────────────────────────

    def _show_wizard(self) -> None:
        """Show the first-run setup wizard."""
        SetupWizard(
            master=self._root,
            config_manager=self._config_manager,
            on_complete=self._on_wizard_complete,
        )

    def _on_wizard_complete(self) -> None:
        """Called when the setup wizard finishes."""
        self._config = self._config_manager.config
        self._mic_service = self._make_mic_service()
        log.info("Wizard complete, app ready")
        self._refresh_info()
        self._start_services()

    def _open_settings(self) -> None:
        """Open the settings window."""
        safe_after(
            self._root,
            0,
            lambda: SettingsWindow(self._root, self._config_manager,
                                   on_saved=self._apply_config_changes,
                                   hotkeys=self._hotkeys),
        )

    def _on_source_change(self, source: str) -> None:
        self._config.audio_source = source
        self._config_manager.save()

    # ── Session lifecycle (main thread) ────────────────────────────

    def _start_recording(self, source: str) -> None:
        """Start recording from the given source."""
        if self._recording:
            log.warning("Already recording, ignoring start request")
            return
        if self._quitting:
            return
        if self._worker is None:
            log.warning("Services not started (setup incomplete); ignoring start")
            return
        if self._model_failed:
            # Recording now would silently drop every utterance — refuse loudly.
            log.error("Refusing to start a session: the model failed to load")
            self._set_status("Model failed to load — check Settings")
            if self._tray:
                self._tray.notify(
                    "Can't start recording: the transcription model failed to "
                    "load. Check the model settings."
                )
            return

        if self._live_typing:
            if source == AUDIO_SOURCE_SYSTEM:
                # Live typing carries on from the session's results. Its
                # standalone capture hands the devices over: the session
                # below waits for the release event this stop installs.
                log.info("System session starting: live typing continues from it")
                self._stop_live_capture()
            else:
                # The microphone is never typed live: off, and it stays off.
                log.info("%s session starting: switching live typing off", source)
                self._set_live_typing(False, notice="Live typing switched off: a microphone "
                                      "session started. Turn it back on after it ends.")

        log.info("Starting recording (source=%s)", source)
        self._recording = True
        self._session_source = source
        self._session_holds_mic = False
        self._recording_start_time = time.time()
        self._session_gen += 1
        session_gen = self._session_gen

        # Fresh result queue + worker session per session, so a previous
        # session's late output can never bleed into this one.
        self._transcript_queue = queue.Queue()
        self._session = self._worker.open_session(
            self._transcript_queue,
            echo_guard=self._route.echo_guard if self._route else True,
        )
        self._writer = MarkdownWriter(self._config.output_dir)
        session = self._session
        self._after_devices_released("SessionStart", self._start_recorder,
                                     session_gen, session, source)

        if self._tray:
            self._tray.set_processing()
        if self._window:
            self._window.set_source(source)  # a tray start may pick another source
            self._window.set_recording(True)
            self._window.set_busy(True)
        self._set_status("Starting...")

    def _after_devices_released(self, name: str, func, *args) -> None:
        """Run *func(*args)* on the main thread once the previous recorder
        (a session's or live typing's) has fully released the audio devices —
        a new recorder opening them while the old one still holds the
        loopback is what crashed new recorders in the past."""
        released = self._devices_released

        def wait() -> None:
            released.wait(timeout=60)
            safe_after(self._root, 0, func, *args)

        threading.Thread(target=wait, daemon=True, name=name).start()

    def _begin_device_release(self) -> Callable[[], None]:
        """Main thread, as a recorder (a session's or live typing's) stops:
        whichever recorder starts next waits until the returned function is
        called. Call it off the main thread once the stopping recorder has
        exited; it first waits (up to 60 s) for whoever held the devices
        before — a capture stopped before its recorder started still has to."""
        previous, released = self._devices_released, threading.Event()
        self._devices_released = released

        def release_devices() -> None:
            previous.wait(timeout=60)
            released.set()

        return release_devices

    def _start_recorder(self, session_gen: int, session: WorkerSession, source: str) -> None:
        """Main thread: start the session's recorder unless it was cancelled."""
        if not self._recording or self._session_gen != session_gen:
            log.info("Session cancelled before start; not starting recorder")
            return
        if source in (AUDIO_SOURCE_MIC, AUDIO_SOURCE_BOTH):
            # Opens the mic if it is released while idle; the recorder's own
            # ensure_open() then finds it open.
            self._mic_service.acquire()
            self._session_holds_mic = True
        self._recorder = AudioRecorder(
            on_utterance=session.submit_utterance,
            source=source,
            loopback_device_name=self._config.loopback_device_name,
            mic_service=self._mic_service,
            on_fatal=self._on_recorder_fatal,
            on_no_audio=self._on_no_audio,
            on_source_lost=self._on_source_lost,
        )
        self._recorder.start()
        if self._tray:
            self._tray.set_recording(True)
        if self._window:
            self._window.set_busy(False)
        # A session only starts with the worker running (_start_recording).
        self._set_status("Recording..." if self._model_loaded()
                         else "Recording... (model still loading)")
        self._poll_transcripts()
        # Watchdog: catch a recorder that dies without reporting
        self._watch_recorder(self._recorder)

    def _on_recorder_fatal(self, exc: Exception) -> None:
        """Recorder reported an unrecoverable failure (called from its thread)."""
        log.error("Recorder reported fatal error: %s", exc)
        safe_after(self._root, 0, self._handle_recording_failure)

    def _watch_recorder(self, recorder: AudioRecorder | None) -> None:
        """Periodically verify the recorder thread is still alive."""
        if not self._recording or recorder is None or recorder is not self._recorder:
            return
        if not recorder.is_alive():
            log.error("Recorder thread died unexpectedly")
            self._handle_recording_failure()
            return
        safe_after(self._root, 5000, lambda: self._watch_recorder(recorder))

    def _handle_recording_failure(self) -> None:
        """Stop the session loudly when no audio is being captured."""
        if not self._recording:
            return
        log.error("Recording session failed — stopping it")
        if self._tray:
            self._tray.notify(
                "Recording failed — no audio is being captured. "
                "The session has been stopped."
            )
        self._stop_recording(final_status="Recording FAILED — session stopped")

    def _on_source_lost(self, source: str) -> None:
        """Recorder lost one source of a Both session (called from its thread)."""
        safe_after(self._root, 0, self._handle_source_lost, source)

    def _handle_source_lost(self, source: str) -> None:
        if not self._recording:
            return
        lost, kept = (("System audio", "microphone") if source == AUDIO_SOURCE_SYSTEM
                      else ("Microphone", "system audio"))
        log.error("%s capture stopped mid-session; continuing with %s only", lost, kept)
        if self._tray:
            self._tray.notify(f"{lost} capture stopped. Recording continues with "
                              f"the {kept} only.")
        self._set_status(f"Recording... {lost} lost — {kept} only")

    def _on_no_audio(self) -> None:
        """Recorder reports a silent capture (called from its thread)."""
        safe_after(self._root, 0, self._handle_no_audio)

    def _handle_no_audio(self) -> None:
        """Warn loudly that nothing is being captured, but keep recording.

        Unlike a fatal recorder death, a silent capture (muted, unplugged,
        blocked, or wedged device) may recover mid-session, so the session is
        kept alive and the recorder re-alerts periodically while still silent.
        """
        if not self._recording:
            return
        log.warning("Session is capturing no audio — notifying user (recording continues)")
        if self._tray:
            self._tray.notify(
                "Hearsay is recording but hearing no audio. Check that the right "
                "microphone or source is selected and not muted, unplugged, or "
                "blocked. Recording continues and will recover if the device returns."
            )
        self._set_status("No audio detected — check your microphone/source")

    def _stop_recording(self, final_status: str = "Idle") -> None:
        """Stop the current recording session.

        Updates the tray and window immediately, then runs the blocking
        teardown (join recorder, wait for the session's transcription,
        finalize file) on a background thread so the UI stays responsive.
        The model and mic service keep running.
        """
        if not self._recording:
            return

        log.info("Stopping recording")
        self._recording = False
        self._session_source = None
        self._session_gen += 1

        if self._tray:
            self._tray.set_recording(False)
        if self._window:
            self._window.set_recording(False)
            self._window.set_busy(False)
        self._set_status("Saving...")

        ended = _EndedSession(
            recorder=self._recorder, session=self._session, writer=self._writer,
            start_time=self._recording_start_time, results=self._transcript_queue,
            holds_mic=self._session_holds_mic, live_gen=self._live_gen,
        )
        release_devices = self._begin_device_release()
        self._session_holds_mic = False
        self._recorder = None
        self._session = None
        self._writer = None
        self._recording_start_time = None

        self._teardown_thread = threading.Thread(
            target=self._teardown_recording,
            args=(ended, release_devices, final_status),
            daemon=True,
            name="RecordingTeardown",
        )
        self._teardown_thread.start()

        if self._live_typing and not self._quitting and self._model_loaded():
            # Still on after a System session: the standalone capture takes
            # over once the session's recorder has released the devices.
            # (Still loading, _on_model_loaded starts it instead.)
            log.info("Session stopped: live typing resumes its own capture")
            self._start_live_capture(self._live_gen)

    def _teardown_recording(self, ended: _EndedSession,
                            release_devices: Callable[[], None],
                            final_status: str = "Idle") -> None:
        """Blocking recording teardown — runs on a background thread."""
        # 1. Stop the recorder first so it flushes its in-progress utterances to the
        #    worker. Keep waiting until the thread has actually exited —
        #    starting the next session while it still holds the loopback
        #    device is what crashed new recorders in the past.
        if ended.recorder:
            _stop_and_join(ended.recorder)
        if ended.holds_mic:
            self._mic_service.release()
        release_devices()

        # 2. Wait for this session's queued + in-flight transcription. The
        #    worker itself keeps running (model stays loaded). Generous
        #    timeout so CPU transcription can finish.
        if ended.session and not ended.session.close(timeout=120):
            log.warning("Transcription for the session did not finish within 120s")

        # 3. Drain results that arrived after polling stopped.
        writer = ended.writer
        self._consume_results(ended.results, writer, ended.live_target(), on_main_thread=False)

        # 4. Finalize the transcript.
        duration = time.time() - ended.start_time if ended.start_time else None
        if writer:
            path = writer.finalize(total_duration=duration)
            log.info("Transcript saved to %s", path)

            safe_after(self._root, 0, self._set_status, "Formatting transcript...")
            writer.post_process()

            if not writer.body_written:
                log.warning("Session ended with no transcript text")
                if self._tray:
                    self._tray.notify(
                        "Recording ended — no speech was captured. The microphone "
                        "or audio source may have been muted, unplugged, or blocked."
                    )

        end_time = time.strftime("%I:%M %p")
        safe_after(self._root, 0, self._finish_teardown_ui, end_time, final_status)

    def _finish_teardown_ui(self, end_time: str, final_status: str) -> None:
        if self._window:
            self._window.end_session(end_time)
        if not self._recording:
            if final_status == "Idle" and self._live_typing:
                final_status = self._idle_status()
            self._set_status(final_status)

    def _poll_transcripts(self) -> None:
        """Poll the transcript queue and update the window + markdown writer."""
        if not self._recording:
            return

        self._consume_results(self._transcript_queue, self._writer,
                              _live_target(self._recorder, self._live_gen), on_main_thread=True)
        if self._recording:
            safe_after(self._root, TRANSCRIPT_POLL_MS, self._poll_transcripts)

    def _consume_results(
        self,
        results: queue.Queue,
        writer: MarkdownWriter | None,
        live: _LiveTarget | None,
        on_main_thread: bool,
    ) -> None:
        """Write every queued final to the transcript (*writer* None: never
        written); show every result in the window (partials only there,
        greyed, until their final replaces them), and offer it to live typing
        at *live* (None: not typed)."""
        try:
            while True:
                result = results.get_nowait()
                if writer and not result.is_partial:
                    writer.append(result)
                if on_main_thread:
                    self._show_result(result)
                    self._offer_live(result, live)
                else:
                    safe_after(self._root, 0, self._show_result, result)
                    safe_after(self._root, 0, self._offer_live, result, live)
        except queue.Empty:
            pass

    def _offer_live(self, result: TranscriptionResult, live: _LiveTarget | None) -> None:
        """Main thread: offer a result to the typer while live typing is still
        on in *live*'s generation. Checked here, on the main thread, so a
        result drained after live typing was switched off — even if it was
        switched back on since — is never typed. *live* None: not typed."""
        typer = self._live_typer
        if (live is not None and self._live_typing and live.gen == self._live_gen
                and typer is not None):
            typer.offer(result, live.origin)

    # ── Live typing (main thread) ──────────────────────────────────

    def _toggle_live_typing(self) -> None:
        """Hotkey and tray item: flip live typing."""
        log.info("Live typing toggled from the hotkey or tray")
        self._set_live_typing(not self._live_typing)

    def _set_live_typing(self, on: bool, final_status: str | None = None,
                         notice: str | None = None) -> None:
        """The one path that turns live typing on or off — for the main
        window switch, the hotkey and the tray item. The switch and the tray
        check mark show the resulting state, so a refused turn-on snaps back.
        Every change shows a tray notification: *notice*, or a plain "on" /
        "off". *final_status* replaces "Ready" after a turn-off."""
        was_on = self._live_typing
        if on and not was_on:
            self._live_typing_on()
        elif not on and was_on:
            self._live_typing_off(final_status)
        if self._window:
            self._window.set_live_typing(self._live_typing)
        if self._tray:
            self._tray.set_live_typing(self._live_typing)
            if self._live_typing != was_on:
                self._tray.notify(notice or ("Live typing on" if self._live_typing
                                             else "Live typing off"))

    def _live_typing_on(self) -> None:
        """Turn on. While the model is still loading the switch stays on and
        the capture waits: ``_on_model_loaded`` starts it, and
        ``_on_model_failed`` switches live typing off."""
        worker = self._worker
        if self._quitting or self._live_typer is None or worker is None:
            return
        if self._model_failed:
            log.info("Live typing refused: the model failed to load")
            self._set_status("Model failed to load — check Settings")
            if self._tray:
                self._tray.notify("Can't turn on live typing: the transcription "
                                  "model failed to load. Check the model settings.")
            return
        if self._recording and self._session_source != AUDIO_SOURCE_SYSTEM:
            log.info("Live typing refused: a %s session is recording", self._session_source)
            self._set_status("Recording... — live typing is off during a microphone session")
            if self._tray:
                self._tray.notify("Can't turn on live typing during a microphone "
                                  "session: it only types system audio.")
            return
        log.info("Live typing on")
        self._live_typing = True
        self._live_gen += 1
        if self._recording:
            # A System session: its results are offered to the typer, so no
            # standalone capture. Stopping the session starts one.
            return
        if not worker.loaded:
            log.info("Live typing waits for the model")
            self._set_status(_LIVE_TYPING_WAITS_STATUS)
            return
        self._start_live_capture(self._live_gen)
        self._set_status(_LIVE_TYPING_ON_STATUS)

    def _live_typing_off(self, final_status: str | None = None) -> None:
        log.info("Live typing off")
        self._live_typing = False
        self._live_gen += 1
        if self._live_typer is not None:
            self._live_typer.clear()
        self._stop_live_capture()
        if not self._recording:
            self._set_status(final_status or self._idle_status())

    def _start_live_capture(self, gen: int) -> None:
        """Open a worker session for the standalone capture now; start its
        system recorder once the devices are free."""
        results: queue.Queue = queue.Queue()
        # Echo guard off: there is no mic in this capture to guard.
        capture = _LiveCapture(self._worker.open_session(results, echo_guard=False), results)
        self._live_capture = capture
        self._after_devices_released("LiveTypingStart", self._start_live_recorder, gen, capture)

    def _start_live_recorder(self, gen: int, capture: _LiveCapture) -> None:
        if gen != self._live_gen or capture is not self._live_capture:
            log.info("Live typing switched off before its capture started")
            return
        capture.start_recorder(self._config.loopback_device_name,
                               lambda reason: self._on_live_capture_fatal(capture, reason))
        self._poll_live_capture(capture)
        self._watch_live_recorder(capture)

    def _poll_live_capture(self, capture: _LiveCapture) -> None:
        """Offer each result to the typer and show it in the live transcript
        (system results show as Remote). Never written to disk."""
        if capture is not self._live_capture:
            return
        self._consume_results(capture.results, None, capture.live_target(self._live_gen),
                              on_main_thread=True)
        safe_after(self._root, TRANSCRIPT_POLL_MS, self._poll_live_capture, capture)

    def _watch_live_recorder(self, capture: _LiveCapture) -> None:
        """Catch a standalone recorder that dies without reporting."""
        if capture is not self._live_capture or capture.recorder is None:
            return
        if capture.recorder_died():
            log.error("Live typing recorder thread died unexpectedly")
            self._live_capture_failed(capture)
            return
        safe_after(self._root, 5000, self._watch_live_recorder, capture)

    def _on_live_capture_fatal(self, capture: _LiveCapture, reason: object) -> None:
        """Standalone recorder failed or lost system audio (its thread)."""
        log.error("Live typing capture failed: %s", reason)
        safe_after(self._root, 0, self._live_capture_failed, capture)

    def _live_capture_failed(self, capture: _LiveCapture) -> None:
        """Switch off loudly — unless *capture* was already replaced or
        stopped (a late report from an old recorder must not end a new one)."""
        if not self._live_typing or capture is not self._live_capture:
            return
        self._set_live_typing(False, "Live typing stopped — system audio capture failed",
                              notice="Live typing stopped: system audio capture failed")

    def _stop_live_capture(self) -> None:
        """Stop the standalone capture on a background thread: join its
        recorder, mark the devices released, close its worker session, and
        drop whatever it still produces."""
        capture, self._live_capture = self._live_capture, None
        if capture is None:
            return
        release_devices = self._begin_device_release()
        self._live_stop_thread = threading.Thread(
            target=capture.shut_down, args=(release_devices,), daemon=True, name="LiveTypingStop")
        self._live_stop_thread.start()

    # ── Window helpers (main thread) ───────────────────────────────

    def _set_status(self, text: str) -> None:
        if self._window:
            self._window.set_status(text)

    def _show_result(self, result: TranscriptionResult) -> None:
        if self._window:
            self._window.show_result(result)

    def request_show_window(self) -> None:
        """Show the main window; safe from any thread (a second launch calls this)."""
        if not self._quitting:
            safe_after(self._root, 0, self._show_window)

    def _show_window(self) -> None:
        if self._window:
            self._window.show()

    def _open_about(self) -> None:
        """Open the about window."""
        safe_after(self._root, 0, lambda: AboutWindow(self._root))

    def _open_output_dir(self) -> None:
        """Open the output directory in file explorer."""
        path = self._config.output_dir
        try:
            os.startfile(path)
        except Exception:
            log.warning("Could not open directory: %s", path, exc_info=True)

    def _quit(self) -> None:
        """Clean shutdown, started on the main thread.

        The window hides at once; finishing the session (its transcription
        drain can take minutes on CPU) and stopping the services happen on a
        background thread so Tk never freezes, then the main loop exits.
        """
        if self._quitting:
            return
        self._quitting = True
        log.info("Shutting down %s", APP_NAME)
        if self._hotkey_listener is not None:
            self._hotkey_listener.stop()
        if self._endpoint_watcher is not None:
            self._endpoint_watcher.stop()
        if self._window:
            self._window.hide()
        self._stop_recording()  # no-op when idle; queues the session's teardown
        teardown = self._teardown_thread
        if self._live_typing:
            self._live_typing_off()
        live_stop = self._live_stop_thread
        if self._live_typer is not None:
            self._live_typer.stop()

        def shut_down() -> None:
            if teardown is not None:
                teardown.join(timeout=180)
                if teardown.is_alive():
                    log.warning("Session teardown still running at exit; abandoning it")
            if live_stop is not None:
                live_stop.join(timeout=90)
            if self._worker is not None:
                self._worker.stop()
                self._worker.join(timeout=10)
            self._mic_service.stop()
            if self._tray:
                self._tray.stop()
            safe_after(self._root, 0, self._root.quit)

        threading.Thread(target=shut_down, daemon=True, name="Shutdown").start()
