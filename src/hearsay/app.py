"""Application orchestrator: ties together tray, audio, transcription, and UI."""

from __future__ import annotations

import logging
import os
import queue
import threading
import time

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


def _engine_key(config) -> tuple:
    """The config fields that require a model reload when they change."""
    return (config.model_name, config.device, config.compute_type,
            config.language, config.vad_filter)


class HearsayApp:
    """Main application class.

    App-lifetime services — the transcription worker (model loaded once) and
    the mic service (one mic stream) — start at launch and stop at quit. A
    recording session only creates a recorder, a worker session, and a writer.

    Session start/stop always run on the Tk main thread: the main window
    calls them directly, the tray marshals onto it, so the two can't diverge.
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
        )
        tray_thread = threading.Thread(target=self._tray.run, daemon=True, name="TrayIcon")
        tray_thread.start()

        self._window = MainWindow(
            self._root,
            on_start=self._start_recording,
            on_stop=self._stop_recording,
            initial_source=self._config.audio_source,
            on_source_change=self._on_source_change,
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
        if self._recorder is not None and not self._config.loopback_device_name:
            self._recorder.reopen_loopback()

        what = "headset" if endpoint.is_headset else "speakers"
        mic = route.mic_label
        notice = f"Switched to {what} ({endpoint.name or 'default output'}) — using {mic}"
        if self._recording:
            self._set_status(f"Recording... {notice}")
            if self._tray:
                self._tray.notify(notice)
        elif self._worker is not None and self._worker.loaded:
            self._set_status(f"Ready — {notice}")
        self._maybe_bluetooth_tip()

    def _set_endpoint(self, endpoint: OutputEndpoint) -> AudioRoute:
        """Adopt *endpoint*: plan its route, log it, update the info line."""
        self._endpoint = endpoint
        self._route = route = plan_route(endpoint, self._config.mic_device_name)
        log.info("Output: %s -> mic %r, echo guard %s", describe(endpoint),
                 route.mic_name or "default", "on" if route.echo_guard else "off")
        self._refresh_info()
        return route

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
        )
        # Hotkey callbacks run inside the keyboard hook: hop to the Tk thread.
        self._hotkeys = KeyRouter(
            self._dictation,
            on_toggle_session=lambda: safe_after(self._root, 0, self._toggle_session),
            on_toggle_window=lambda: safe_after(self._root, 0, self._toggle_window),
            bindings=self._config_manager.bindings(),
            is_down=async_key_down,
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

    def _can_dictate(self) -> bool:
        """Key-listener thread: may a push-to-talk press start a capture?

        Only with a loaded model; during a session too.
        """
        worker = self._worker
        return not self._quitting and worker is not None and worker.loaded

    def _on_ptt_capture_start(self, started_at: float) -> None:
        """Key-listener thread: during a session, gate its mic segmenter so the
        dictated speech is not also transcribed as ordinary Local speech."""
        recorder = self._recorder if self._recording else None
        self._ptt_recorder = recorder  # the same recorder gets the release
        if recorder is not None:
            recorder.begin_dictation(started_at)

    def _on_ptt_capture_end(self, dictation: Dictation | None) -> None:
        """Key-listener thread: ungate, and put a submitted dictation into the
        session's transcript (as Local, marked dictated). Outside a session a
        dictation is never written to disk."""
        recorder, self._ptt_recorder = self._ptt_recorder, None
        if recorder is not None:
            recorder.end_dictation(dictation.ended if dictation else time.monotonic(), dictation)

    def _on_dictation_text(self, text: str) -> None:
        """Worker thread: paste the dictation and list it in the history."""
        self._paster.paste_async(text)
        safe_after(self._root, 0, self._add_dictation, text)

    def _set_ptt_state(self, state: str) -> None:
        if self._window:
            self._window.set_ptt_state(state)

    def _add_dictation(self, text: str) -> None:
        if self._window:
            self._window.add_dictation(text)

    def _on_model_loaded(self) -> None:
        log.info("Model ready")
        self._model_failed = False
        if not self._recording:
            self._set_status("Ready")

    def _on_model_failed(self, exc: Exception) -> None:
        log.error("Model failed to load: %s", exc)
        self._model_failed = True
        self._set_status("Model failed to load — check Settings")
        if self._tray:
            self._tray.notify(f"The transcription model failed to load: {exc}")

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
                self._set_status("Loading model...")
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

        log.info("Starting recording (source=%s)", source)
        self._recording = True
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

        released = self._devices_released

        def wait_for_devices() -> None:
            # The old session's recorder must fully release the audio
            # devices before the new one opens them.
            released.wait(timeout=60)
            safe_after(self._root, 0, self._start_recorder, session_gen, session, source)

        threading.Thread(target=wait_for_devices, daemon=True, name="SessionStart").start()

        if self._tray:
            self._tray.set_processing()
        if self._window:
            self._window.set_source(source)  # a tray start may pick another source
            self._window.set_recording(True)
            self._window.set_busy(True)
        self._set_status("Starting...")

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
        loading = self._worker is not None and not self._worker.loaded
        self._set_status("Recording... (model still loading)" if loading else "Recording...")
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
        self._session_gen += 1

        if self._tray:
            self._tray.set_recording(False)
        if self._window:
            self._window.set_recording(False)
            self._window.set_busy(False)
        self._set_status("Saving...")

        released = threading.Event()
        self._devices_released = released
        args = (self._recorder, self._session, self._writer,
                self._recording_start_time, self._transcript_queue, final_status,
                released, self._session_holds_mic)
        self._session_holds_mic = False
        self._recorder = None
        self._session = None
        self._writer = None
        self._recording_start_time = None

        self._teardown_thread = threading.Thread(
            target=self._teardown_recording,
            args=args,
            daemon=True,
            name="RecordingTeardown",
        )
        self._teardown_thread.start()

    def _teardown_recording(
        self,
        recorder: AudioRecorder | None,
        session: WorkerSession | None,
        writer: MarkdownWriter | None,
        start_time: float | None,
        transcript_queue: queue.Queue,
        final_status: str = "Idle",
        devices_released: threading.Event | None = None,
        holds_mic: bool = False,
    ) -> None:
        """Blocking recording teardown — runs on a background thread."""
        # 1. Stop the recorder first so it flushes its in-progress utterances to the
        #    worker. Keep waiting until the thread has actually exited —
        #    starting the next session while it still holds the loopback
        #    device is what crashed new recorders in the past.
        if recorder:
            recorder.stop()
            recorder.join(timeout=5)
            waited = 5
            while recorder.is_alive() and waited < 60:
                log.warning(
                    "Recorder thread still running after %ds; continuing to wait",
                    waited,
                )
                recorder.join(timeout=5)
                waited += 5
            if recorder.is_alive():
                log.error(
                    "Recorder thread did not exit after %ds — audio devices "
                    "may still be held (next start will retry opening them)",
                    waited,
                )
        if holds_mic:
            self._mic_service.release()
        if devices_released is not None:
            devices_released.set()

        # 2. Wait for this session's queued + in-flight transcription. The
        #    worker itself keeps running (model stays loaded). Generous
        #    timeout so CPU transcription can finish.
        if session and not session.close(timeout=120):
            log.warning("Transcription for the session did not finish within 120s")

        # 3. Drain results that arrived after polling stopped.
        self._consume_results(transcript_queue, writer, on_main_thread=False)

        # 4. Finalize the transcript.
        duration = time.time() - start_time if start_time else None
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
            self._set_status(final_status)

    def _poll_transcripts(self) -> None:
        """Poll the transcript queue and update the window + markdown writer."""
        if not self._recording:
            return

        self._consume_results(self._transcript_queue, self._writer, on_main_thread=True)
        if self._recording:
            safe_after(self._root, TRANSCRIPT_POLL_MS, self._poll_transcripts)

    def _consume_results(
        self,
        transcript_queue: queue.Queue,
        writer: MarkdownWriter | None,
        on_main_thread: bool,
    ) -> None:
        """Write every queued final to the transcript; show every result in
        the window (partials only there, greyed, until their final replaces them)."""
        try:
            while True:
                result = transcript_queue.get_nowait()
                if writer and not result.is_partial:
                    writer.append(result)
                if on_main_thread:
                    self._show_result(result)
                else:
                    safe_after(self._root, 0, self._show_result, result)
        except queue.Empty:
            pass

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

        def shut_down() -> None:
            if teardown is not None:
                teardown.join(timeout=180)
                if teardown.is_alive():
                    log.warning("Session teardown still running at exit; abandoning it")
            if self._worker is not None:
                self._worker.stop()
                self._worker.join(timeout=10)
            self._mic_service.stop()
            if self._tray:
                self._tray.stop()
            safe_after(self._root, 0, self._root.quit)

        threading.Thread(target=shut_down, daemon=True, name="Shutdown").start()
