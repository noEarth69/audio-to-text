"""System tray icon using pystray in a daemon thread."""

from __future__ import annotations

import logging
import threading
from typing import Callable

import pystray
from pystray import MenuItem as Item

from hearsay.constants import (
    APP_NAME,
    AUDIO_SOURCE_BOTH,
    AUDIO_SOURCE_MIC,
    AUDIO_SOURCE_SYSTEM,
)
from hearsay.ui.icons import icon_idle, icon_processing, icon_recording

log = logging.getLogger(__name__)


class SystemTrayIcon:
    """Manages the system tray icon and its context menu.

    Args:
        on_start_recording: Callback(source: str) to start recording.
        on_stop_recording: Callback() to stop recording.
        on_show_window: Callback() to show the main window.
        on_open_settings: Callback() to open the settings window.
        on_open_output_dir: Callback() to open the output directory.
        on_quit: Callback() to quit the application.
        on_toggle_live_typing: Callback() to flip live typing on/off. The
            Live typing item's check mark shows the state last passed to
            ``set_live_typing``.
    """

    def __init__(
        self,
        on_start_recording: Callable[[str], None],
        on_stop_recording: Callable[[], None],
        on_show_window: Callable[[], None],
        on_open_settings: Callable[[], None],
        on_open_output_dir: Callable[[], None],
        on_open_about: Callable[[], None],
        on_quit: Callable[[], None],
        on_toggle_live_typing: Callable[[], None],
    ) -> None:
        self._on_start_recording = on_start_recording
        self._on_stop_recording = on_stop_recording
        self._on_show_window = on_show_window
        self._on_open_settings = on_open_settings
        self._on_open_output_dir = on_open_output_dir
        self._on_open_about = on_open_about
        self._on_quit = on_quit
        self._on_toggle_live_typing = on_toggle_live_typing
        self._recording = False
        self._live_typing = False
        self._icon: pystray.Icon | None = None
        # Notices sent before the icon shows; see notify().
        self._notices_lock = threading.Lock()
        self._shown = False
        self._pending_notices: list[tuple[str, str | None]] = []

    def _live_typing_item(self) -> Item:
        return Item("Live typing", lambda: self._on_toggle_live_typing(),
                    checked=lambda _item: self._live_typing)

    def _build_menu(self) -> pystray.Menu:
        if self._recording:
            return pystray.Menu(
                Item("Stop Recording", lambda: self._on_stop_recording()),
                self._live_typing_item(),
                pystray.Menu.SEPARATOR,
                Item("Show window", lambda: self._on_show_window()),
                Item("Open Transcripts Folder", lambda: self._on_open_output_dir()),
                pystray.Menu.SEPARATOR,
                Item("Settings", lambda: self._on_open_settings()),
                Item("About", lambda: self._on_open_about()),
                Item("Quit", lambda: self._on_quit()),
            )
        return pystray.Menu(
            Item(
                "Start Recording",
                pystray.Menu(
                    Item("System Audio", lambda: self._start(AUDIO_SOURCE_SYSTEM)),
                    Item("Microphone", lambda: self._start(AUDIO_SOURCE_MIC)),
                    Item("Both", lambda: self._start(AUDIO_SOURCE_BOTH)),
                ),
            ),
            self._live_typing_item(),
            pystray.Menu.SEPARATOR,
            Item("Show window", lambda: self._on_show_window()),
            Item("Open Transcripts Folder", lambda: self._on_open_output_dir()),
            pystray.Menu.SEPARATOR,
            Item("Settings", lambda: self._on_open_settings()),
            Item("About", lambda: self._on_open_about()),
            Item("Quit", lambda: self._on_quit()),
        )

    def _start(self, source: str) -> None:
        self._on_start_recording(source)

    def set_recording(self, recording: bool) -> None:
        """Update icon state to reflect recording status."""
        self._recording = recording
        if self._icon:
            self._icon.icon = icon_recording() if recording else icon_idle()
            self._icon.menu = self._build_menu()
            self._icon.update_menu()

    def set_live_typing(self, on: bool) -> None:
        """Check or uncheck the Live typing item (the icon does not change)."""
        self._live_typing = on
        if self._icon:
            self._icon.update_menu()

    def set_processing(self) -> None:
        """Show processing state (blue icon)."""
        if self._icon:
            self._icon.icon = icon_processing()

    def notify(self, message: str, title: str | None = None) -> None:
        """Show a Windows toast/balloon notification (any thread).

        Before the icon shows (at login the taskbar can take a while), the
        notice is queued and shown once it does, so early notices such as a
        failed model load aren't lost. A notice still queued at quit, or one
        Windows rejects, is logged. Shown doesn't mean seen: Windows may have
        notifications off.
        """
        with self._notices_lock:
            if not self._shown:
                self._pending_notices.append((message, title))
                return
        self._send_notice(message, title)

    def _send_notice(self, message: str, title: str | None) -> None:
        try:
            self._icon.notify(message, title or APP_NAME)
        except Exception:
            log.warning("Tray notification failed: %s", message, exc_info=True)

    def _on_icon_ready(self, icon: pystray.Icon) -> None:
        """pystray's setup thread: show the icon, then the queued notices."""
        try:
            icon.visible = True
        except Exception:
            log.warning("Tray icon could not be shown", exc_info=True)
            return
        with self._notices_lock:
            self._shown = True
            pending, self._pending_notices = self._pending_notices, []
        for message, title in pending:
            self._send_notice(message, title)

    def run(self) -> None:
        """Start the tray icon (blocking -- run in a daemon thread)."""
        self._icon = pystray.Icon(
            APP_NAME,
            icon=icon_idle(),
            title=APP_NAME,
            menu=self._build_menu(),
        )
        log.info("System tray icon started")
        self._icon.run(setup=self._on_icon_ready)

    def stop(self) -> None:
        """Stop the tray icon."""
        with self._notices_lock:
            pending, self._pending_notices = self._pending_notices, []
        for message, _title in pending:
            log.warning("Tray icon never showed; notice not shown: %s", message)
        if self._icon:
            self._icon.stop()
            log.info("System tray icon stopped")
