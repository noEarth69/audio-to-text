"""Post-setup settings editor window."""

from __future__ import annotations

import logging
import tkinter as tk
from dataclasses import replace
from tkinter import filedialog
from typing import Callable

import customtkinter as ctk

from hearsay.audio.devices import list_input_devices, list_loopback_devices
from hearsay.config import ConfigManager
from hearsay.constants import (
    APP_NAME,
    AUDIO_SOURCE_BOTH,
    AUDIO_SOURCE_MIC,
    AUDIO_SOURCE_SYSTEM,
    BEAM_SIZE_CHOICES,
    MODEL_TABLE,
)
from hearsay.dictation.hotkeys import (
    CAPTURE_COMBO,
    CAPTURE_KEY,
    FIELD_LABELS,
    KeyRouter,
    display_binding,
    validate_bindings,
)
from hearsay.ui.foreground import is_foreground
from hearsay.ui.window_icon import apply_window_icon
from hearsay.utils.threading_utils import safe_after

log = logging.getLogger(__name__)

# Capture kind of each HotkeyBindings field (labels: FIELD_LABELS)
_HOTKEY_KINDS = {
    "ptt_key": CAPTURE_KEY,
    "toggle_session": CAPTURE_COMBO,
    "toggle_window": CAPTURE_COMBO,
    "toggle_live_typing": CAPTURE_COMBO,
}
_HOTKEY_ERROR_COLOR = "#d9534f"
_HOTKEY_HINT = "Click a field, then press the new key or combination. Esc cancels."
_CAPTURE_FOCUS_POLL_MS = 300

# Picker label for "let the app pick the system default device".
_AUTO_DEVICE = "Automatic (system default)"


def _device_choices(current: str, names: list[str]) -> tuple[dict[str, str], list[str], str]:
    """Build (label->stored-name map, ordered labels, initial label) for a picker.

    An empty stored name maps to the 'Automatic' label. A previously-saved
    device that is currently absent stays selectable (marked 'not connected')
    so opening Settings never silently discards the saved choice.
    """
    mapping: dict[str, str] = {_AUTO_DEVICE: ""}
    choices: list[str] = [_AUTO_DEVICE]
    for nm in names:
        if nm not in mapping:
            mapping[nm] = nm
            choices.append(nm)
    initial = _AUTO_DEVICE
    if current:
        match = next((lbl for lbl, val in mapping.items() if val == current), None)
        if match is None:
            match = f"{current} (not connected)"
            mapping[match] = current
            choices.append(match)
        initial = match
    return mapping, choices, initial


def _safe_device_names(list_fn) -> list[str]:
    """Enumerate device names, returning [] if the audio backend errors out."""
    try:
        return [d.name for d in list_fn()]
    except Exception:
        log.warning("Device enumeration failed", exc_info=True)
        return []


class SettingsWindow(ctk.CTkToplevel):
    """Settings editor window."""

    def __init__(
        self,
        master: ctk.CTk,
        config_manager: ConfigManager,
        on_saved: Callable[[], None] | None = None,
        hotkeys: KeyRouter | None = None,
    ) -> None:
        super().__init__(master)
        self.title(f"{APP_NAME} Settings")
        self.geometry("550x520")
        self.resizable(False, False)
        apply_window_icon(self)

        self._config_manager = config_manager
        self._config = config_manager.config
        self._on_saved = on_saved
        self._hotkeys = hotkeys
        self._bindings = config_manager.bindings()
        self._capturing: str | None = None  # HotkeyBindings field being captured
        self._watching_focus = False
        self._hotkey_buttons: dict[str, ctk.CTkButton] = {}

        self._build_ui()
        self.bind("<Destroy>", self._on_destroy, add="+")
        self.grab_set()

    def _build_ui(self) -> None:
        # Title
        ctk.CTkLabel(
            self,
            text="Settings",
            font=("Segoe UI", 20, "bold"),
        ).pack(pady=(15, 10))

        # Scrollable content
        scroll = ctk.CTkScrollableFrame(self, width=490, height=360)
        scroll.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        # ── Audio Source ──
        ctk.CTkLabel(scroll, text="Default Audio Source", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(10, 5)
        )
        self._source_var = ctk.StringVar(value=self._config.audio_source)
        for value, label in [
            (AUDIO_SOURCE_SYSTEM, "System Audio"),
            (AUDIO_SOURCE_MIC, "Microphone"),
            (AUDIO_SOURCE_BOTH, "Both"),
        ]:
            ctk.CTkRadioButton(
                scroll, text=label, variable=self._source_var, value=value
            ).pack(anchor="w", padx=15, pady=2)

        # ── Microphone device ──
        ctk.CTkLabel(scroll, text="Microphone", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(15, 5)
        )
        self._mic_map, mic_choices, mic_initial = _device_choices(
            self._config.mic_device_name, _safe_device_names(list_input_devices)
        )
        self._mic_var = ctk.StringVar(value=mic_initial)
        ctk.CTkOptionMenu(
            scroll, variable=self._mic_var, values=mic_choices, width=360
        ).pack(anchor="w", padx=15)
        self._release_mic_var = ctk.BooleanVar(value=self._config.release_mic_when_idle)
        ctk.CTkCheckBox(
            scroll, text="Release mic when idle", variable=self._release_mic_var
        ).pack(anchor="w", padx=15, pady=(8, 0))
        ctk.CTkLabel(
            scroll,
            text="Open the mic only during push-to-talk or a session "
                 "(the first word of a dictation may be clipped)",
            font=("Segoe UI", 10), text_color="gray",
        ).pack(anchor="w", padx=15)

        # ── System audio device ──
        ctk.CTkLabel(scroll, text="System Audio Device", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(15, 5)
        )
        self._sys_map, sys_choices, sys_initial = _device_choices(
            self._config.loopback_device_name, _safe_device_names(list_loopback_devices)
        )
        self._sys_var = ctk.StringVar(value=sys_initial)
        ctk.CTkOptionMenu(
            scroll, variable=self._sys_var, values=sys_choices, width=360
        ).pack(anchor="w", padx=15)

        # ── Hotkeys ──
        ctk.CTkLabel(scroll, text="Hotkeys", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(15, 5)
        )
        for field_name, label in FIELD_LABELS.items():
            kind = _HOTKEY_KINDS[field_name]
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", padx=15, pady=2)
            ctk.CTkLabel(row, text=label, width=150, anchor="w").pack(side="left")
            button = ctk.CTkButton(
                row, width=200, text=display_binding(getattr(self._bindings, field_name)),
                command=lambda f=field_name, k=kind: self._begin_capture(f, k),
                state="normal" if self._hotkeys is not None else "disabled",
            )
            button.pack(side="left")
            self._hotkey_buttons[field_name] = button
        self._hotkey_hint = ctk.CTkLabel(
            scroll,
            text=_HOTKEY_HINT if self._hotkeys is not None
            else "Hotkeys can be changed once setup is complete.",
            font=("Segoe UI", 10), text_color="gray", wraplength=460, justify="left",
        )
        self._hotkey_hint.pack(anchor="w", padx=15)

        # ── Model ──
        ctk.CTkLabel(scroll, text="Whisper Model", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(15, 5)
        )
        self._model_var = ctk.StringVar(value=self._config.model_name)
        self._model_menu = ctk.CTkOptionMenu(
            scroll,
            variable=self._model_var,
            values=list(MODEL_TABLE.keys()),
            width=200,
        )
        self._model_menu.pack(anchor="w", padx=15)

        # ── Compute Type ──
        ctk.CTkLabel(scroll, text="Compute Type", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(15, 5)
        )
        self._compute_var = ctk.StringVar(value=self._config.compute_type)
        self._compute_menu = ctk.CTkOptionMenu(
            scroll,
            variable=self._compute_var,
            values=["float16", "int8", "float32"],
            width=200,
        )
        self._compute_menu.pack(anchor="w", padx=15)

        # ── Beam size ──
        ctk.CTkLabel(scroll, text="Beam Size", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(15, 5)
        )
        beam_values = sorted({*BEAM_SIZE_CHOICES, self._config.beam_size})
        self._beam_var = ctk.StringVar(value=str(self._config.beam_size))
        ctk.CTkOptionMenu(
            scroll,
            variable=self._beam_var,
            values=[str(v) for v in beam_values],
            width=100,
        ).pack(anchor="w", padx=15)
        ctk.CTkLabel(
            scroll, text="1 = fastest (greedy); higher = slightly more accurate, slower",
            font=("Segoe UI", 10), text_color="gray"
        ).pack(anchor="w", padx=15)

        # ── Device ──
        ctk.CTkLabel(scroll, text="Device", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(15, 5)
        )
        self._device_var = ctk.StringVar(value=self._config.device)
        ctk.CTkRadioButton(
            scroll, text="CPU", variable=self._device_var, value="cpu"
        ).pack(anchor="w", padx=15, pady=2)
        ctk.CTkRadioButton(
            scroll, text="CUDA (GPU)", variable=self._device_var, value="cuda"
        ).pack(anchor="w", padx=15, pady=2)

        # ── Language ──
        ctk.CTkLabel(scroll, text="Language", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(15, 5)
        )
        self._lang_var = ctk.StringVar(value=self._config.language)
        self._lang_entry = ctk.CTkEntry(scroll, textvariable=self._lang_var, width=100)
        self._lang_entry.pack(anchor="w", padx=15)
        ctk.CTkLabel(
            scroll, text="ISO 639-1 code (e.g., en, es, fr) or empty for auto-detect",
            font=("Segoe UI", 10), text_color="gray"
        ).pack(anchor="w", padx=15)

        # ── VAD ──
        self._vad_var = ctk.BooleanVar(value=self._config.vad_filter)
        ctk.CTkCheckBox(
            scroll, text="Enable VAD filter (recommended)", variable=self._vad_var
        ).pack(anchor="w", padx=15, pady=(15, 5))

        # ── Output Directory ──
        ctk.CTkLabel(scroll, text="Output Directory", font=("Segoe UI", 14, "bold")).pack(
            anchor="w", pady=(15, 5)
        )
        dir_frame = ctk.CTkFrame(scroll)
        dir_frame.pack(fill="x", padx=15, pady=2)

        self._dir_var = ctk.StringVar(value=self._config.output_dir)
        ctk.CTkEntry(
            dir_frame, textvariable=self._dir_var, width=350, font=("Consolas", 11)
        ).pack(side="left", padx=(0, 5))
        ctk.CTkButton(
            dir_frame, text="Browse", width=70, command=self._browse
        ).pack(side="left")

        # ── Buttons ──
        btn_frame = ctk.CTkFrame(self)
        btn_frame.pack(fill="x", padx=20, pady=(0, 15))

        ctk.CTkButton(
            btn_frame, text="Save", width=100, command=self._save
        ).pack(side="right", padx=5)
        ctk.CTkButton(
            btn_frame, text="Cancel", width=100, fg_color="gray",
            command=self._cancel
        ).pack(side="right", padx=5)

    # ── Hotkey capture ──

    def _begin_capture(self, field_name: str, kind: str) -> None:
        """Route the next key press(es) to *field_name* instead of the hotkeys."""
        if self._hotkeys is None:
            return
        self._capturing = field_name
        self._hotkey_buttons[field_name].configure(
            text="Press a key..." if kind == CAPTURE_KEY else "Press a combination...")
        self._set_hint(_HOTKEY_HINT)
        root = self.master
        self._hotkeys.begin_capture(
            kind, lambda result: safe_after(root, 0, self._on_captured, field_name, result))
        if not self._watching_focus:
            self._watching_focus = True
            self.after(_CAPTURE_FOCUS_POLL_MS, self._watch_focus)

    def _watch_focus(self) -> None:
        """End the capture if the user switched to another app, so keys typed
        there don't become a binding. One poll runs while any capture does."""
        if self._capturing is None or not self.winfo_exists():
            self._watching_focus = False
            return
        if not is_foreground(self):
            self._watching_focus = False
            self._hotkeys.cancel_capture()
            return
        self.after(_CAPTURE_FOCUS_POLL_MS, self._watch_focus)

    def _on_captured(self, field_name: str, result: str | None) -> None:
        """Main thread: a capture ended with a binding, or None (cancelled)."""
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        if self._capturing == field_name:
            self._capturing = None
        if result is not None:
            candidate = replace(self._bindings, **{field_name: result})
            problem = validate_bindings(candidate)
            if problem:
                self._set_hint(f"{display_binding(result)} not set. {problem}", error=True)
            else:
                self._bindings = candidate
                self._set_hint(_HOTKEY_HINT)
        self._hotkey_buttons[field_name].configure(
            text=display_binding(getattr(self._bindings, field_name)))

    def _set_hint(self, text: str, error: bool = False) -> None:
        self._hotkey_hint.configure(text=text, text_color=_HOTKEY_ERROR_COLOR if error else "gray")

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self and self._hotkeys is not None and self._capturing:
            self._capturing = None
            self._hotkeys.cancel_capture()

    def _browse(self) -> None:
        path = filedialog.askdirectory(
            initialdir=self._config.output_dir,
            title="Select Output Directory",
        )
        if path:
            self._dir_var.set(path)

    def _save(self) -> None:
        self._config.audio_source = self._source_var.get()
        self._config.mic_device_name = self._mic_map.get(self._mic_var.get(), "")
        self._config.release_mic_when_idle = self._release_mic_var.get()
        self._config.loopback_device_name = self._sys_map.get(self._sys_var.get(), "")
        self._config.model_name = self._model_var.get()
        self._config.compute_type = self._compute_var.get()
        self._config.device = self._device_var.get()
        self._config.language = self._lang_var.get()
        self._config.vad_filter = self._vad_var.get()
        self._config.beam_size = int(self._beam_var.get())
        self._config.output_dir = self._dir_var.get()
        self._config_manager.set_bindings(self._bindings)
        self._config_manager.save()
        log.info("Settings saved")
        self.grab_release()
        self.destroy()
        if self._on_saved is not None:
            self._on_saved()

    def _cancel(self) -> None:
        self.grab_release()
        self.destroy()
