"""Global keyboard listener (pynput) feeding the push-to-talk controller."""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

PTT_KEY_NAME = "ctrl_r"  # pynput Key name of the push-to-talk key (Right Ctrl)


class PttKeyListener:
    """Watches every key system-wide and forwards events to *controller*.

    *controller* needs ``key_down(is_ptt_key)`` and ``key_up(is_ptt_key)``.
    Keys are observed, never suppressed. Injected (synthetic) events are
    ignored — including the paster's own Ctrl+V.
    """

    def __init__(self, controller: Any, key_name: str = PTT_KEY_NAME) -> None:
        self._controller = controller
        self._key_name = key_name
        self._listener: Any = None
        self._ptt_key: Any = None

    def start(self) -> bool:
        """Install the hook. False (logged) if pynput is unavailable."""
        if self._listener is not None:
            return True
        try:
            from pynput import keyboard

            self._ptt_key = getattr(keyboard.Key, self._key_name)
            self._listener = keyboard.Listener(
                on_press=self._on_press, on_release=self._on_release,
            )
            self._listener.start()
        except Exception:
            log.error("Could not start the push-to-talk key listener", exc_info=True)
            self._listener = None
            return False
        log.info("Push-to-talk listening on %s", self._key_name)
        return True

    def stop(self) -> None:
        listener, self._listener = self._listener, None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                log.warning("Key listener did not stop cleanly", exc_info=True)

    # Exceptions must not escape: pynput stops the listener when a callback raises.

    def _on_press(self, key: Any, injected: bool = False) -> None:
        if injected:
            return
        try:
            self._controller.key_down(key == self._ptt_key)
        except Exception:
            log.error("Push-to-talk key-down handling failed", exc_info=True)

    def _on_release(self, key: Any, injected: bool = False) -> None:
        if injected:
            return
        try:
            self._controller.key_up(key == self._ptt_key)
        except Exception:
            log.error("Push-to-talk key-up handling failed", exc_info=True)
