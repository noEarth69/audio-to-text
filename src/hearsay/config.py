"""Application configuration: dataclass + JSON persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from hearsay.constants import (
    AUDIO_SOURCE_SYSTEM,
    DEFAULT_BEAM_SIZE,
    DEFAULT_CPU_COMPUTE,
    DEFAULT_CPU_MODEL,
    DEFAULT_HOTKEY_TOGGLE_LIVE_TYPING,
    DEFAULT_HOTKEY_TOGGLE_SESSION,
    DEFAULT_HOTKEY_TOGGLE_WINDOW,
    DEFAULT_PTT_KEY,
)
from hearsay.dictation.hotkeys import DEFAULT_BINDINGS, HotkeyBindings, validate_bindings
from hearsay.utils.paths import get_config_path, get_default_output_dir

log = logging.getLogger(__name__)


@dataclass
class AppConfig:
    """Persistent application settings."""

    # First-run flag
    setup_complete: bool = False

    # Audio
    audio_source: str = AUDIO_SOURCE_SYSTEM
    loopback_device_name: str = ""
    mic_device_name: str = ""
    # Keep the mic closed unless push-to-talk or a session is using it
    release_mic_when_idle: bool = False
    # The one-time tip about Bluetooth headset (hands-free) mic quality was shown
    bluetooth_tip_shown: bool = False

    # Transcription
    model_name: str = DEFAULT_CPU_MODEL
    compute_type: str = DEFAULT_CPU_COMPUTE
    device: str = "cpu"
    language: str = "en"
    vad_filter: bool = True
    beam_size: int = DEFAULT_BEAM_SIZE

    # Global hotkeys (format: dictation/hotkeys.py)
    ptt_key: str = DEFAULT_PTT_KEY
    hotkey_toggle_session: str = DEFAULT_HOTKEY_TOGGLE_SESSION
    hotkey_toggle_window: str = DEFAULT_HOTKEY_TOGGLE_WINDOW
    hotkey_toggle_live_typing: str = DEFAULT_HOTKEY_TOGGLE_LIVE_TYPING
    # (No live-typing on/off field: that state is never persisted, always off at launch.)

    # Output
    output_dir: str = field(default_factory=lambda: str(get_default_output_dir()))


def _bindings_of(config: AppConfig) -> HotkeyBindings:
    return HotkeyBindings(
        config.ptt_key, config.hotkey_toggle_session, config.hotkey_toggle_window,
        config.hotkey_toggle_live_typing,
    )


def _set_bindings(config: AppConfig, bindings: HotkeyBindings) -> None:
    config.ptt_key = bindings.ptt_key
    config.hotkey_toggle_session = bindings.toggle_session
    config.hotkey_toggle_window = bindings.toggle_window
    config.hotkey_toggle_live_typing = bindings.toggle_live_typing


class ConfigManager:
    """Load and save AppConfig to JSON in %APPDATA%\\Hearsay."""

    def __init__(self, path: Path | None = None):
        self.path = path or get_config_path()
        self.config = self._load()

    def _load(self) -> AppConfig:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                config = AppConfig(**{
                    k: v for k, v in data.items()
                    if k in AppConfig.__dataclass_fields__
                })
                if (
                    isinstance(config.beam_size, bool)
                    or not isinstance(config.beam_size, int)
                    or config.beam_size < 1
                ):
                    log.warning(
                        "Invalid beam_size %r in config; using %d",
                        config.beam_size, DEFAULT_BEAM_SIZE,
                    )
                    config.beam_size = DEFAULT_BEAM_SIZE
                problem = validate_bindings(_bindings_of(config))
                if problem:
                    log.warning("Invalid hotkeys in config (%s); using the defaults", problem)
                    _set_bindings(config, DEFAULT_BINDINGS)
                return config
            except Exception:
                log.warning("Failed to load config, using defaults", exc_info=True)
        return AppConfig()

    def bindings(self) -> HotkeyBindings:
        """The configured global hotkeys."""
        return _bindings_of(self.config)

    def set_bindings(self, bindings: HotkeyBindings) -> None:
        """Store *bindings* (validated by the caller); call save() to persist."""
        _set_bindings(self.config, bindings)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(asdict(self.config), indent=2),
            encoding="utf-8",
        )
        log.debug("Config saved to %s", self.path)

    def reset(self) -> None:
        self.config = AppConfig()
        self.save()
