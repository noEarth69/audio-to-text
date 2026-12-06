## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

Hold Right Ctrl anywhere in Windows, speak, release: the text is pasted at the cursor of the focused window and listed in the main window's dictation history. Works whenever the app is running and no session is active (dictation during a session is a separate ticket).

A global key listener (`pynput`) drives a pure `PttStateMachine` with an injectable clock: Right Ctrl down → start capturing from `MicService`, including the 0.5 s pre-roll; any other key down while held (e.g. Ctrl+C) → cancel; release after < 0.3 s → cancel; otherwise submit the audio to the worker at top priority (ahead of any session work), transcribed with `vad_filter` on. The paster saves the current clipboard text, sets `text.strip() + " "`, sends Ctrl+V, and restores the clipboard after ~200 ms; it pastes nothing when the text is empty. The window shows a push-to-talk indicator (red dot while held, "transcribing…" while waiting). Standalone dictation is never written to disk.

Also adds the **"Release mic when idle"** setting (default off): when on, `MicService` keeps the mic closed and opens it on push-to-talk press or session start, closing it again afterwards.

## Acceptance criteria

- [ ] Holding Right Ctrl and speaking in Notepad and in a browser text field pastes the raw text plus one trailing space; the previous clipboard text is restored.
- [ ] The first word is not clipped (pre-roll included).
- [ ] `PttStateMachine` tests: tap < 0.3 s ignored; other key while held cancels; normal hold submits.
- [ ] Paste-format test: stripped text + single trailing space; empty text → no paste.
- [ ] Worker test: a push-to-talk job is processed before queued session finals and partials.
- [ ] Dictation appears in the main window history; nothing is written to disk.
- [ ] Indicator shows recording while held and "transcribing…" until text arrives.
- [ ] "Release mic when idle" in Settings and config (`release_mic_when_idle=False`); when on, the mic is closed when idle and push-to-talk still captures the first word acceptably.
- [ ] `pynput` added to requirements and PyInstaller hidden imports (`pynput.keyboard._win32`, `pynput.mouse._win32`); the frozen build's push-to-talk works.
- [ ] README (push-to-talk) and CLAUDE.md (hotkeys, paster, `src/` tree) updated; installer builds.
