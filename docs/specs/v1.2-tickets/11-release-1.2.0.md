## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

Cut the 1.2.0 release once every other ticket is done: bump the version in all three version locations, do a final documentation-drift pass, run the full manual verification, build the installer, and smoke-test the frozen build.

## Acceptance criteria

- [ ] Version 1.2.0 in all three version locations.
- [ ] README, RELEASING.md, and CLAUDE.md consistent with the shipped app (hotkeys, push-to-talk, headset behaviour, architecture, `src/` tree); no stale window/overlap/dedup text.
- [ ] `python tests/test_pipeline_writer.py` (and any new test scripts) pass.
- [ ] Manual device check run after confirming no live session; utterance latency recorded.
- [ ] Manual run from source: Both mode on speakers (text ~1–1.5 s after pauses, greyed partials), headset plugged mid-session (badge flips, mic switches, echo guard off), dictation in Notepad and a browser (text + trailing space, clipboard restored), Ctrl+C with Right Ctrl does nothing, Ctrl+Alt+H / Ctrl+Alt+L work from another app.
- [ ] Installer built; frozen build smoke-tested (hotkeys, paste, pycaw detection).
- [ ] Release notes reference the parent issue (#1) and every ticket.
