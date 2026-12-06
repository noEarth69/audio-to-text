## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

A compact main window replaces the live-view popup. It has a Start/Stop button, a source selector (System / Mic / Both), a status line (model, compute device, active mic; a slot for the headset/speakers badge added later), and the live transcript using the existing live-line format. Closing the window hides it to the tray instead of quitting. The tray gets a "Show window" item, and tray Start/Stop and window Start/Stop call the same app methods so their state never diverges. Existing theme and window-icon helpers are reused.

## Acceptance criteria

- [ ] Main window opens at app start (or from the tray) and shows Start/Stop, source selector, status line, and live transcript.
- [ ] Starting/stopping from the window or the tray updates both; the source selector is disabled while a session runs.
- [ ] Live transcript lines appear in the window as results arrive, with the existing `[m:ss]` live formatting and Remote/Local tags.
- [ ] Closing the window withdraws it to the tray; recording continues; "Show window" in the tray restores it.
- [ ] Silent-capture and fatal-recorder warnings appear in the window status (as they did in the live view).
- [ ] The old live-view popup is removed and nothing references it.
- [ ] All UI updates from background threads go through `safe_after`.
- [ ] README and CLAUDE.md (incl. `src/` tree) updated; installer builds.
