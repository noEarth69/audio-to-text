"""Global hotkeys: push-to-talk key, session/window/live-typing combos, key capture.

Three layers:

- **Bindings** (pure): ``HotkeyBindings`` holds the config strings — the
  push-to-talk key as a bare key name (``"ctrl_r"``) and the session, window
  and live-typing combos in pynput's ``"<ctrl>+<alt>+h"`` form.
  ``validate_bindings`` explains what is wrong with a set (or returns None);
  ``display_binding`` makes a label.
- **KeyRouter** (pure): fed Windows virtual-key codes, it forwards
  push-to-talk events to the ``DictationController``, fires the session,
  window and live-typing combos, and serves the Settings "press a key" capture.
- **HotkeyListener**: the pynput adapter — one global, non-suppressing
  keyboard hook that turns pynput keys into virtual-key codes for the router.

Keys are identified by virtual-key code, not by character: on Windows,
Ctrl+H arrives as the control character ``"\\x08"``, but its code is still
``0x48``. The low-level hook reports left/right modifiers separately.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable

from hearsay.constants import (
    DEFAULT_HOTKEY_TOGGLE_LIVE_TYPING,
    DEFAULT_HOTKEY_TOGGLE_SESSION,
    DEFAULT_HOTKEY_TOGGLE_WINDOW,
    DEFAULT_PTT_KEY,
)

log = logging.getLogger(__name__)

# ── Virtual-key codes and names ────────────────────────────────────

VK_ESCAPE = 0x1B
VK_DELETE = 0x2E
_TASK_MANAGER_MODIFIERS = frozenset({"ctrl", "shift"})  # with Esc: Task Manager
VK_LCONTROL = 0xA2
VK_RMENU = 0xA5  # Right Alt — AltGr on many layouts

# Generic modifier of each modifier key code
_MODIFIER_OF: dict[int, str] = {
    0x10: "shift", 0xA0: "shift", 0xA1: "shift",
    0x11: "ctrl", 0xA2: "ctrl", 0xA3: "ctrl",
    0x12: "alt", 0xA4: "alt", 0xA5: "alt",
    0x5B: "cmd", 0x5C: "cmd",
}
_MODIFIER_ORDER = ("ctrl", "alt", "shift", "cmd")
_MODIFIER_LABEL = {"ctrl": "Ctrl", "alt": "Alt", "shift": "Shift", "cmd": "Win"}

_KEY_NAMES: dict[int, str] = {
    0x08: "backspace", 0x09: "tab", 0x0D: "enter", 0x13: "pause", 0x14: "caps_lock",
    0x1B: "esc", 0x20: "space", 0x21: "page_up", 0x22: "page_down", 0x23: "end",
    0x24: "home", 0x25: "left", 0x26: "up", 0x27: "right", 0x28: "down",
    0x2C: "print_screen", 0x2D: "insert", 0x2E: "delete", 0x5D: "menu",
    0x90: "num_lock", 0x91: "scroll_lock",
    0x10: "shift", 0xA0: "shift_l", 0xA1: "shift_r",
    0x11: "ctrl", 0xA2: "ctrl_l", 0xA3: "ctrl_r",
    0x12: "alt", 0xA4: "alt_l", 0xA5: "alt_r",
    0x5B: "cmd_l", 0x5C: "cmd_r",
}
_KEY_NAMES.update({0x70 + i: f"f{i + 1}" for i in range(24)})
_KEY_NAMES.update({0x30 + i: str(i) for i in range(10)})
_KEY_NAMES.update({0x41 + i: chr(ord("a") + i) for i in range(26)})
_VK_OF_NAME = {name: vk for vk, name in _KEY_NAMES.items()}

_SIDE_LABEL = {"_l": "Left", "_r": "Right"}

# Keys that may be held for push-to-talk: they type nothing while held.
_PTT_ALLOWED = (
    {0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x13, 0x91, 0x2D, 0x5D}
    | {0x70 + i for i in range(24)}
)


def _is_char_key(vk: int) -> bool:
    return 0x30 <= vk <= 0x39 or 0x41 <= vk <= 0x5A


def key_token(vk: int) -> str:
    """Config token of one key: ``h``, ``5``, ``<f5>``, ``<186>``."""
    name = _KEY_NAMES.get(vk)
    if name is not None and _is_char_key(vk):
        return name
    return f"<{name if name is not None else vk}>"


def ptt_key_token(vk: int) -> str:
    """Config token of a push-to-talk key: a bare name (``ctrl_r``, ``f8``)."""
    return _KEY_NAMES.get(vk, f"<{vk}>")


def key_label(vk: int) -> str:
    """Human label of one key: ``H``, ``F5``, ``Right Ctrl``, ``Page Up``."""
    name = _KEY_NAMES.get(vk)
    if name is None:
        return f"Key {vk}"
    if _is_char_key(vk):
        return name.upper()
    if name[-2:] in _SIDE_LABEL and name[:-2] in _MODIFIER_LABEL:
        return f"{_SIDE_LABEL[name[-2:]]} {_MODIFIER_LABEL[name[:-2]]}"
    if name in _MODIFIER_LABEL:
        return _MODIFIER_LABEL[name]
    if name[0] == "f" and name[1:].isdigit():
        return name.upper()
    return name.replace("_", " ").title()


def _parse_key(token: str) -> int:
    """Key code of one token (``h``, ``<f5>``, ``ctrl_r``, ``<186>``)."""
    name = token.strip().lower()
    if name.startswith("<") and name.endswith(">"):
        name = name[1:-1]
    if name in _VK_OF_NAME:
        return _VK_OF_NAME[name]
    if name.isdigit() and len(name) > 1 and 0 < int(name) < 255:
        return int(name)
    raise ValueError(f"unknown key {token.strip()!r}")


@dataclass(frozen=True)
class Combo:
    """A modifier combination: generic modifiers plus one main key."""

    modifiers: frozenset[str]
    vk: int

    def token(self) -> str:
        mods = [f"<{m}>" for m in _MODIFIER_ORDER if m in self.modifiers]
        return "+".join([*mods, key_token(self.vk)])

    def label(self) -> str:
        mods = [_MODIFIER_LABEL[m] for m in _MODIFIER_ORDER if m in self.modifiers]
        return "+".join([*mods, key_label(self.vk)])


def parse_combo(text: str) -> Combo:
    """Parse ``"<ctrl>+<alt>+h"``; ValueError (with a reason) if malformed."""
    if not isinstance(text, str):
        raise ValueError(f"not a key combination: {text!r}")
    modifiers: set[str] = set()
    keys: list[int] = []
    for part in text.split("+"):
        part = part.strip().lower()
        if not part:
            raise ValueError("empty key in combination")
        if part.strip("<>") in _MODIFIER_LABEL:
            modifiers.add(part.strip("<>"))
        else:
            keys.append(_parse_key(part))
    if len(keys) != 1:
        raise ValueError("needs exactly one key besides the modifiers")
    if keys[0] in _MODIFIER_OF:
        raise ValueError("needs a key besides the modifiers")
    return Combo(frozenset(modifiers), keys[0])


def parse_ptt_key(text: str) -> int:
    """Key code of a push-to-talk key name; ValueError if malformed."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("no key set")
    return _parse_key(text)


def display_binding(text: str) -> str:
    """Label for a stored binding (``Right Ctrl``, ``Ctrl+Alt+H``); the raw
    text if it doesn't parse."""
    try:
        if "+" in text:
            return parse_combo(text).label()
        return key_label(parse_ptt_key(text))
    except ValueError:
        return text


# ── Bindings ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class HotkeyBindings:
    """The global hotkeys as stored in config."""

    ptt_key: str
    toggle_session: str
    toggle_window: str
    toggle_live_typing: str = DEFAULT_HOTKEY_TOGGLE_LIVE_TYPING


DEFAULT_BINDINGS = HotkeyBindings(
    DEFAULT_PTT_KEY, DEFAULT_HOTKEY_TOGGLE_SESSION, DEFAULT_HOTKEY_TOGGLE_WINDOW,
)

# Label of each HotkeyBindings field, in display order (Settings uses these)
FIELD_LABELS = {
    "ptt_key": "Push-to-talk (hold)",
    "toggle_session": "Start/stop session",
    "toggle_window": "Show/hide window",
    "toggle_live_typing": "Live typing on/off",
}


def _ptt_problem(text: str) -> str | None:
    try:
        vk = parse_ptt_key(text)
    except ValueError as exc:
        return str(exc)
    if vk not in _PTT_ALLOWED:
        return (f"{key_label(vk)} can't be held for push-to-talk — it would type or act "
                "in your apps. Use Right Ctrl, Right Alt, Right Shift, an F-key, "
                "Pause, Scroll Lock, Insert or Menu.")
    return None


def _combo_problem(text: str) -> str | None:
    try:
        combo = parse_combo(text)
    except ValueError as exc:
        return str(exc)
    if "cmd" in combo.modifiers:
        return "Windows-key combinations belong to Windows."
    # Hotkeys aren't swallowed: the focused app sees them too, so a
    # one-modifier shortcut (Ctrl+C, Alt+F4, Alt+Tab) would act there as well.
    if len(combo.modifiers) < 2:
        return ("needs two modifiers, e.g. Ctrl+Alt — one-modifier shortcuts like "
                "Ctrl+C or Alt+F4 would also act in the focused app.")
    if combo.vk == VK_DELETE and {"ctrl", "alt"} <= combo.modifiers:
        return "Ctrl+Alt+Del belongs to Windows."
    if combo.vk == VK_ESCAPE and _TASK_MANAGER_MODIFIERS <= combo.modifiers:
        return "Ctrl+Shift+Esc belongs to Windows."
    return None


def validate_bindings(bindings: HotkeyBindings) -> str | None:
    """What is wrong with *bindings* (a sentence naming the field), or None."""
    ptt_name = FIELD_LABELS["ptt_key"]
    problem = _ptt_problem(bindings.ptt_key)
    if problem:
        return f"{ptt_name}: {problem}"
    combo_fields = [name for name in FIELD_LABELS if name != "ptt_key"]
    for name in combo_fields:
        problem = _combo_problem(getattr(bindings, name))
        if problem:
            return f"{FIELD_LABELS[name]}: {problem}"
    combos = [(FIELD_LABELS[name], parse_combo(getattr(bindings, name))) for name in combo_fields]
    for i, (first_name, first) in enumerate(combos):
        for second_name, second in combos[i + 1:]:
            if first == second:
                return f"{first_name} and {second_name} are both {first.label()}."
    ptt = parse_ptt_key(bindings.ptt_key)
    for field_name, combo in combos:
        if combo.vk == ptt:
            return f"{ptt_name} key {key_label(ptt)} is also the key of {field_name}."
    return None


# ── Router ─────────────────────────────────────────────────────────

CAPTURE_KEY = "key"      # capture one key (the push-to-talk key)
CAPTURE_COMBO = "combo"  # capture modifiers + one key


def _held_modifiers(held: set[int]) -> frozenset[str]:
    """Generic modifiers among *held* keys. Left Ctrl + Right Alt is AltGr
    (Windows sends a fake Left Ctrl with it), which counts as neither."""
    altgr = VK_LCONTROL in held and VK_RMENU in held
    return frozenset(
        _MODIFIER_OF[vk] for vk in held
        if vk in _MODIFIER_OF and not (altgr and vk in (VK_LCONTROL, VK_RMENU))
    )


class KeyRouter:
    """Turns key events (virtual-key codes) into hotkey actions.

    - The push-to-talk key goes to ``controller.key_down(True)`` /
      ``key_up(True)``, every other key as ``(False)`` — so the
      ``PttStateMachine`` can cancel on Ctrl+C and the like. Auto-repeated
      key-downs are not forwarded. The key that started a hold ends it, even
      if the binding changes meanwhile.
    - A non-modifier key pressed with exactly a combo's modifiers fires
      *on_toggle_session* / *on_toggle_window* / *on_toggle_live_typing*
      (optional), once per press.
    - While a capture runs (``begin_capture``), keys go to the capture only:
      the next key (``CAPTURE_KEY``) or the next modifiers + key
      (``CAPTURE_COMBO``) is passed to its callback as a config string; Esc
      without modifiers, or ``cancel_capture()``, passes None.

    *is_down(vk)* — the system's key state *before* the current event (what
    ``GetAsyncKeyState`` reports inside a low-level hook) — is checked on every
    key-down, so a key whose release was never seen (Win+L, Ctrl+Alt+Del, an
    elevated window) doesn't stay "held". None skips that check.

    Thread-safe; callbacks run on the calling thread, outside the lock, and
    must not block (the caller is normally the keyboard hook).
    """

    def __init__(
        self,
        controller: Any,
        on_toggle_session: Callable[[], None],
        on_toggle_window: Callable[[], None],
        bindings: HotkeyBindings = DEFAULT_BINDINGS,
        is_down: Callable[[int], bool] | None = None,
        on_toggle_live_typing: Callable[[], None] | None = None,
    ) -> None:
        self._controller = controller
        self._on_toggle_session = on_toggle_session
        self._on_toggle_window = on_toggle_window
        self._on_toggle_live_typing = on_toggle_live_typing
        self._is_down = is_down
        self._lock = threading.Lock()
        self._held: set[int] = set()
        self._ptt_held: int | None = None  # the key that started the current hold
        self._capture: tuple[str, Callable[[str | None], None]] | None = None
        self._ptt_vk = 0
        self._session: Combo | None = None
        self._window: Combo | None = None
        self._live_typing_combo: Combo | None = None
        self.set_bindings(bindings)

    def set_bindings(self, bindings: HotkeyBindings) -> None:
        """Use *bindings* from the next key event (they must be valid)."""
        ptt_vk = parse_ptt_key(bindings.ptt_key)
        session = parse_combo(bindings.toggle_session)
        window = parse_combo(bindings.toggle_window)
        live_typing = parse_combo(bindings.toggle_live_typing)
        with self._lock:
            self._ptt_vk, self._session, self._window = ptt_vk, session, window
            self._live_typing_combo = live_typing

    def begin_capture(self, kind: str, on_done: Callable[[str | None], None]) -> None:
        """Send the next key (*kind* ``CAPTURE_KEY``) or combination
        (``CAPTURE_COMBO``) to *on_done* instead of acting on it. A capture
        already running ends with None; a dictation in progress is cancelled."""
        actions: list[Callable[[], None]] = []
        with self._lock:
            if self._capture is not None:
                previous = self._capture[1]
                actions.append(lambda: previous(None))
            self._capture = (kind, on_done)
            if self._ptt_held is not None:
                actions.append(lambda: self._controller.key_down(False))
        self._run(actions)

    def cancel_capture(self) -> None:
        """End a running capture with None (no-op if none is running)."""
        with self._lock:
            capture, self._capture = self._capture, None
        if capture is not None:
            self._run([lambda: capture[1](None)])

    def key_down(self, vk: int) -> None:
        actions: list[Callable[[], None]] = []
        with self._lock:
            self._resync(actions)
            if vk in self._held:
                return  # auto-repeat
            self._held.add(vk)
            if self._capture is not None:
                self._capture_key(vk, actions)
            elif vk == self._ptt_vk and self._ptt_held is None:
                self._ptt_held = vk
                actions.append(lambda: self._controller.key_down(True))
            else:
                actions.append(lambda: self._controller.key_down(False))
                if vk not in _MODIFIER_OF:
                    mods = _held_modifiers(self._held - {vk})
                    for combo, fire in ((self._session, self._on_toggle_session),
                                        (self._window, self._on_toggle_window),
                                        (self._live_typing_combo, self._on_toggle_live_typing)):
                        if (fire is not None and combo is not None
                                and combo.vk == vk and combo.modifiers == mods):
                            actions.append(fire)
        self._run(actions)

    def key_up(self, vk: int) -> None:
        actions: list[Callable[[], None]] = []
        with self._lock:
            self._held.discard(vk)
            if vk == self._ptt_held:
                self._ptt_held = None
                actions.append(lambda: self._controller.key_up(True))
            elif self._capture is None:
                actions.append(lambda: self._controller.key_up(False))
        self._run(actions)

    # -- internals (lock held) -------------------------------------------

    def _resync(self, actions: list[Callable[[], None]]) -> None:
        if self._is_down is None:
            return
        for held in list(self._held):
            try:
                down = self._is_down(held)
            except Exception:
                log.debug("Key state check failed; skipping resync", exc_info=True)
                return
            if not down:
                self._held.discard(held)
                if held == self._ptt_held:
                    self._ptt_held = None
                    actions.append(lambda: self._controller.key_up(True))

    def _capture_key(self, vk: int, actions: list[Callable[[], None]]) -> None:
        kind, on_done = self._capture  # type: ignore[misc]
        if kind == CAPTURE_KEY:
            result = None if vk == VK_ESCAPE else ptt_key_token(vk)
        else:
            if vk in _MODIFIER_OF:
                return  # keep waiting for the main key
            mods = _held_modifiers(self._held - {vk})
            result = None if vk == VK_ESCAPE and not mods else Combo(mods, vk).token()
        self._capture = None
        actions.append(lambda: on_done(result))

    @staticmethod
    def _run(actions: list[Callable[[], None]]) -> None:
        for action in actions:
            try:
                action()
            except Exception:
                log.error("Hotkey action failed", exc_info=True)


# ── pynput adapter ─────────────────────────────────────────────────

def async_key_down(vk: int) -> bool:
    """Win32 GetAsyncKeyState: is *vk* down (as of before the event being
    handled, when called inside a low-level keyboard hook)?"""
    import ctypes

    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def _vk_of(key: Any) -> int | None:
    """Virtual-key code of a pynput ``Key`` or ``KeyCode`` (None if unknown)."""
    vk = getattr(key, "vk", None)
    if vk is None:
        vk = getattr(getattr(key, "value", None), "vk", None)
    return vk if isinstance(vk, int) else None


class HotkeyListener:
    """One global pynput keyboard hook (app lifetime) feeding a ``KeyRouter``.

    Keys are observed, never suppressed. Injected (synthetic) events are
    ignored — including the paster's own Ctrl+V.
    """

    def __init__(self, router: KeyRouter) -> None:
        self._router = router
        self._listener: Any = None

    def start(self) -> bool:
        """Install the hook. False (logged) if pynput is unavailable."""
        if self._listener is not None:
            return True
        try:
            from pynput import keyboard

            self._listener = keyboard.Listener(
                on_press=self._on_press, on_release=self._on_release,
            )
            self._listener.start()
        except Exception:
            log.error("Could not start the global hotkey listener", exc_info=True)
            self._listener = None
            return False
        log.info("Global hotkeys listening")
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
        vk = None if injected else _vk_of(key)
        if vk is None:
            return
        try:
            self._router.key_down(vk)
        except Exception:
            log.error("Key-down handling failed", exc_info=True)

    def _on_release(self, key: Any, injected: bool = False) -> None:
        vk = None if injected else _vk_of(key)
        if vk is None:
            return
        try:
            self._router.key_up(vk)
        except Exception:
            log.error("Key-up handling failed", exc_info=True)
