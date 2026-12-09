"""Main window: session controls, status, and the live transcript."""

from __future__ import annotations

import logging
import time
import tkinter as tk
from typing import Callable

import customtkinter as ctk

from hearsay.constants import (
    APP_NAME,
    AUDIO_SOURCE_BOTH,
    AUDIO_SOURCE_MIC,
    AUDIO_SOURCE_SYSTEM,
)
from hearsay.dictation.push_to_talk import PTT_RECORDING, PTT_TRANSCRIBING
from hearsay.output.live_layout import LiveLayout
from hearsay.transcription.engine import TranscriptionResult
from hearsay.ui.foreground import bring_to_front, is_foreground
from hearsay.ui.window_icon import apply_window_icon

log = logging.getLogger(__name__)

# Selector label <-> config source value
_SOURCE_LABELS = {
    AUDIO_SOURCE_SYSTEM: "System",
    AUDIO_SOURCE_MIC: "Mic",
    AUDIO_SOURCE_BOTH: "Both",
}
_LABEL_TO_SOURCE = {label: source for source, label in _SOURCE_LABELS.items()}


_PTT_RED = "#dc3232"

# Greyed in-progress (partial) text sits after this mark, at the end of the
# transcript; final text is inserted before it.
_PARTIAL_MARK = "partial_start"
_PARTIAL_TAG = "partial"


class MainWindow(ctk.CTkToplevel):
    """Compact main window: Start/Stop, source selector, status, transcript,
    push-to-talk indicator, and the dictation history.

    The window never changes its own recording state on click: Start calls
    ``on_start(source)`` and Stop calls ``on_stop()``; the app reports the
    actual state back through :meth:`set_recording`, so the window and the
    tray can never diverge. The Live typing switch works the same way:
    ``on_live_typing_toggle(wanted)``, answered by :meth:`set_live_typing`. Closing the window hides it (withdraw) rather
    than destroying it. All methods must be called on the Tk main thread.
    """

    def __init__(
        self,
        master: ctk.CTk,
        on_start: Callable[[str], None],
        on_stop: Callable[[], None],
        initial_source: str,
        on_source_change: Callable[[str], None] | None = None,
        on_live_typing_toggle: Callable[[bool], None] | None = None,
    ) -> None:
        super().__init__(master)
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_source_change = on_source_change
        self._on_live_typing_toggle = on_live_typing_toggle
        self._live_typing = False
        self._recording = False
        self._busy = False

        self.title(APP_NAME)
        self.geometry("700x500")
        self.minsize(460, 320)
        apply_window_icon(self)

        # Hide on close rather than destroy
        self.protocol("WM_DELETE_WINDOW", self.hide)

        # --- Top row: Start/Stop + source selector ---
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=10, pady=(10, 0))

        self._toggle_btn = ctk.CTkButton(
            top,
            text="Start",
            width=100,
            command=self._on_toggle_clicked,
        )
        self._toggle_btn.pack(side="left", padx=(0, 10))

        self._source_selector = ctk.CTkSegmentedButton(
            top,
            values=list(_SOURCE_LABELS.values()),
            command=self._on_source_selected,
        )
        self._source_selector.set(
            _SOURCE_LABELS.get(initial_source, _SOURCE_LABELS[AUDIO_SOURCE_SYSTEM])
        )
        self._source_selector.pack(side="left")

        # Live typing switch: the app reports the real state via set_live_typing().
        self._live_typing_switch = ctk.CTkSwitch(
            top,
            text="Live typing",
            command=self._on_live_typing_clicked,
        )
        self._live_typing_switch.pack(side="left", padx=(12, 0))

        # Push-to-talk indicator (hidden while idle)
        self._ptt_label = ctk.CTkLabel(top, text="", font=("Segoe UI", 12, "bold"))

        # --- Info line: model · device · mic, plus badge slot ---
        info = ctk.CTkFrame(self, fg_color="transparent")
        info.pack(fill="x", padx=12, pady=(6, 0))

        self._info_label = ctk.CTkLabel(
            info,
            text="",
            font=("Segoe UI", 11),
            text_color="gray",
            anchor="w",
        )
        self._info_label.pack(side="left", fill="x", expand=True)

        # Headset/speakers badge (hidden while empty)
        self._badge_label = ctk.CTkLabel(
            info,
            text="",
            font=("Segoe UI", 11, "bold"),
            anchor="e",
        )

        # --- Transcript text area ---
        self._textbox = ctk.CTkTextbox(
            self,
            wrap="word",
            font=("Consolas", 13),
            state="disabled",
        )
        self._textbox.pack(fill="both", expand=True, padx=10, pady=(8, 5))
        self._textbox.tag_config(_PARTIAL_TAG, foreground="gray")
        self._layout = LiveLayout()  # paragraphs + greyed text of the current session
        self._reset_partial_mark()

        # --- Dictation history (push-to-talk; in memory only) ---
        self._dictation_label = ctk.CTkLabel(
            self,
            text="Dictation (hold Right Ctrl)",
            font=("Segoe UI", 11, "bold"),
            text_color="gray",
            anchor="w",
        )
        self._dictation_label.pack(fill="x", padx=12)
        self._dictation_box = ctk.CTkTextbox(
            self,
            height=90,
            wrap="word",
            font=("Consolas", 12),
            state="disabled",
        )
        self._dictation_box.pack(fill="x", padx=10, pady=(2, 5))

        # --- Bottom bar: session status + transcript controls ---
        bottom = ctk.CTkFrame(self)
        bottom.pack(fill="x", padx=10, pady=(0, 10))

        self._status_label = ctk.CTkLabel(
            bottom,
            text="Idle",
            font=("Segoe UI", 11),
            text_color="gray",
            anchor="w",
        )
        self._status_label.pack(side="left", padx=5, fill="x", expand=True)

        self._clear_btn = ctk.CTkButton(
            bottom,
            text="Clear",
            width=70,
            command=self.clear,
        )
        self._clear_btn.pack(side="right", padx=5)

        self._autoscroll = tk.BooleanVar(value=True)
        self._scroll_check = ctk.CTkCheckBox(
            bottom,
            text="Auto-scroll",
            variable=self._autoscroll,
            width=100,
        )
        self._scroll_check.pack(side="right", padx=5)

    # --- Controls ---

    def _selected_source(self) -> str:
        return _LABEL_TO_SOURCE.get(self._source_selector.get(), AUDIO_SOURCE_SYSTEM)

    def _on_toggle_clicked(self) -> None:
        if self._busy:
            return
        if self._recording:
            self._on_stop()
        else:
            self._on_start(self._selected_source())

    def _on_source_selected(self, label: str) -> None:
        if self._on_source_change is not None:
            self._on_source_change(_LABEL_TO_SOURCE.get(label, AUDIO_SOURCE_SYSTEM))

    def _on_live_typing_clicked(self) -> None:
        wanted = bool(self._live_typing_switch.get())
        # Show the real state until the app confirms the change, so a refused
        # toggle snaps back.
        self.set_live_typing(self._live_typing)
        if self._on_live_typing_toggle is not None:
            self._on_live_typing_toggle(wanted)

    def set_live_typing(self, on: bool) -> None:
        """Reflect the app's actual live-typing state on the switch."""
        self._live_typing = on
        if on:
            self._live_typing_switch.select()
        else:
            self._live_typing_switch.deselect()

    def _refresh_controls(self) -> None:
        self._toggle_btn.configure(
            text="Stop" if self._recording else "Start",
            state="disabled" if self._busy else "normal",
        )
        self._source_selector.configure(
            state="disabled" if self._recording else "normal"
        )

    def set_recording(self, recording: bool) -> None:
        """Reflect the app's actual session state (Start/Stop, selector lock)."""
        self._recording = recording
        self._refresh_controls()

    def set_source(self, source: str) -> None:
        """Show *source* as selected (e.g. a session started from the tray)."""
        self._source_selector.set(
            _SOURCE_LABELS.get(source, _SOURCE_LABELS[AUDIO_SOURCE_SYSTEM])
        )

    def set_busy(self, busy: bool) -> None:
        """Disable the Start/Stop button while a session is starting/stopping."""
        self._busy = busy
        self._refresh_controls()

    # --- Status ---

    def set_status(self, text: str) -> None:
        """Update the session status line."""
        self._status_label.configure(text=text)

    def set_info(self, model: str, device: str, mic: str) -> None:
        """Show the model, compute device, and active microphone."""
        parts = [p for p in (model, device, mic) if p]
        self._info_label.configure(text=" · ".join(parts))

    def set_badge(self, text: str) -> None:
        """Show a short badge next to the info line; empty text hides it."""
        self._badge_label.configure(text=text)
        if text:
            if not self._badge_label.winfo_ismapped():
                self._badge_label.pack(side="right", padx=(6, 0))
        else:
            self._badge_label.pack_forget()

    # --- Push-to-talk ---

    def set_ptt_state(self, state: str) -> None:
        """Indicator: red dot while held, "transcribing…" until text arrives."""
        if state == PTT_RECORDING:
            self._ptt_label.configure(text="● Dictating", text_color=_PTT_RED)
        elif state == PTT_TRANSCRIBING:
            self._ptt_label.configure(text="transcribing…", text_color="gray")
        else:
            self._ptt_label.pack_forget()
            return
        if not self._ptt_label.winfo_ismapped():
            self._ptt_label.pack(side="right", padx=(10, 0))

    def add_dictation(self, text: str) -> None:
        """Append one dictation to the history (newest last)."""
        self._dictation_box.configure(state="normal")
        self._dictation_box.insert("end", f"[{time.strftime('%H:%M')}] {text}\n")
        self._dictation_box.configure(state="disabled")
        self._dictation_box.see("end")

    # --- Transcript ---

    def _reset_partial_mark(self) -> None:
        self._textbox.mark_set(_PARTIAL_MARK, "end-1c")
        self._textbox.mark_gravity(_PARTIAL_MARK, "left")

    def _write(self, final_text: str, greyed: str) -> None:
        """Append *final_text* before the greyed region, then redraw it as *greyed*."""
        self._textbox.configure(state="normal")
        self._textbox.delete(_PARTIAL_MARK, "end-1c")
        self._textbox.insert("end", final_text)
        self._reset_partial_mark()
        if greyed:
            self._textbox.insert("end", greyed, _PARTIAL_TAG)
        self._textbox.configure(state="disabled")
        if self._autoscroll.get():
            self._textbox.see("end")

    def show_result(self, result: TranscriptionResult) -> None:
        """Show a session result: a final joins the paragraphs (replacing its
        source's greyed text); a partial updates the greyed text."""
        if result.is_partial:
            self._write("", self._layout.partial(result))
        else:
            self._write(self._layout.final(result), self._layout.greyed())

    def end_session(self, timestamp: str) -> None:
        """Drop greyed text and insert a divider marking the end of a session."""
        self._layout = LiveLayout()
        self._write(f"\n\n--- Recording ended at {timestamp} ---\n\n", "")

    def clear(self) -> None:
        """Clear all transcript text."""
        self._textbox.configure(state="normal")
        self._textbox.delete("1.0", "end")
        self._textbox.configure(state="disabled")
        self._layout = LiveLayout()
        self._reset_partial_mark()

    def set_ptt_key(self, key_label: str) -> None:
        """Name the push-to-talk key in the dictation heading."""
        self._dictation_label.configure(text=f"Dictation (hold {key_label})")

    # --- Visibility ---

    def show(self) -> None:
        """Show the window and bring it in front of other apps."""
        bring_to_front(self)

    def hide(self) -> None:
        """Hide the window without destroying it."""
        self.withdraw()

    def toggle(self) -> None:
        """Hide the window if it is the active window; otherwise show it in
        front (a window hidden behind other apps is raised, not hidden)."""
        if self.winfo_viewable() and is_foreground(self):
            self.hide()
        else:
            self.show()
