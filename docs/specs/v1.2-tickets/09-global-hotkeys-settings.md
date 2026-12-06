## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

Global hotkeys that work while any other application has focus: **Ctrl+Alt+H** starts/stops a session (same path as the window and tray buttons) and **Ctrl+Alt+L** shows/hides the main window. All three hotkeys (including the push-to-talk key) are rebindable in Settings via "press a key" capture fields, stored in config as `ptt_key="ctrl_r"`, `hotkey_toggle_session="<ctrl>+<alt>+h"`, `hotkey_toggle_window="<ctrl>+<alt>+l"`. UI effects go through `safe_after`.

## Acceptance criteria

- [ ] Ctrl+Alt+H toggles a session and Ctrl+Alt+L toggles the window while another app has focus.
- [ ] Settings shows capture fields for all three hotkeys; a new binding takes effect without restarting the app.
- [ ] Config stores the three fields with the defaults above; existing configs load fine.
- [ ] Conflicting/invalid bindings are rejected with a clear message.
- [ ] Hotkeys work in the frozen build.
- [ ] README (hotkeys) and CLAUDE.md updated; installer builds.
