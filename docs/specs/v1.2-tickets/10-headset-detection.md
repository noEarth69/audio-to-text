## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

Hearsay knows whether you're on a headset or speakers and adapts, at startup and live. Using `pycaw`/`comtypes`, it reads the default render endpoint's form factor (Headphones/Headset → headset; anything else → speakers) and finds the capture endpoint sharing its container ID (the headset's own mic).

- Headset: `MicService` reopens on the headset mic, overriding the configured mic; the echo guard is off.
- Speakers: `MicService` uses the configured mic (or default); the echo guard is on.
- The main window shows a 🎧/🔊 badge and the active mic.
- Bluetooth headsets get the same behaviour plus a one-time log line and notice explaining hands-free audio quality.

It also listens for default-device-changed notifications. When the default output changes, detection reruns, the mic hot-swaps (about a 1 s gap), the echo guard toggles, and during a session loopback is reopened on the new default output, with a tray notification and a window notice.

## Acceptance criteria

- [ ] Starting with a headset as default output → headset mic active, echo guard off, 🎧 badge.
- [ ] Starting on speakers → configured mic active, echo guard on, 🔊 badge.
- [ ] Plugging in or unplugging a headset mid-session → mic and loopback follow within ~1 s, badge flips, tray + window notice; the session keeps recording and the transcript has no duplication.
- [ ] Bluetooth headset → same switching, plus a one-time tip.
- [ ] Worker test: the echo guard is disabled in headset mode (overlapping similar text kept).
- [ ] If endpoint detection fails, the app falls back to speakers behaviour with a log line, never crashes.
- [ ] `pycaw` and `comtypes` added to requirements and PyInstaller hidden imports; detection works in the frozen build.
- [ ] README (headset behaviour) and CLAUDE.md (endpoints, `src/` tree) updated; installer builds.
