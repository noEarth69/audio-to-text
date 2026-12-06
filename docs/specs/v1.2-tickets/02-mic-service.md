## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

Prefactor: the microphone becomes an app-lifetime `MicService` instead of being opened by each session's recorder. It opens once when the app starts and owns the existing self-healing open/start logic (PortAudio re-init + device re-resolve between retries). It keeps a 0.5 s pre-roll ring buffer and fans captured frames out to any number of subscribers. It supports `reopen(device_name)` for later hot-swap.

Sessions subscribe to `MicService` for mic audio instead of opening their own mic stream. Window cutting is unchanged for now, so a user sees no behaviour difference: Mic and Both sessions record exactly as before.

## Acceptance criteria

- [ ] `MicService` is started at app startup and stopped at app exit; a single mic stream is open for the app's lifetime.
- [ ] The self-healing open/start retry logic lives in `MicService` and is no longer duplicated in the recorder; the existing fake-sounddevice retry tests are moved/adapted and still pass.
- [ ] Subscribers can attach/detach at any time; each receives every frame after it subscribes; a new subscriber can request the last 0.5 s of pre-roll.
- [ ] `reopen(device_name)` swaps the underlying stream without subscribers re-subscribing.
- [ ] Mic-only and Both sessions transcribe the same as before (fixed windows, echo guard, labels); stop is still < 1 s; silent-capture and fatal-recorder alerts still fire.
- [ ] Unit tests cover subscribe/fan-out and pre-roll with a fake stream (no hardware).
- [ ] `python tests/test_pipeline_writer.py` passes; CLAUDE.md audio-flow/device-selection notes updated; installer builds.
