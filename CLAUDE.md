# CLAUDE.md

Project guide for AI-assisted development sessions. This file is the durable, portable project memory — update it when workflows or architecture change. **This repo is public: never put personal information, machine-specific paths, or incident details in this file or any committed file.**

Hearsay is a Windows tray app: WASAPI loopback + microphone capture → faster-whisper (fully local) → source-labeled markdown transcripts. Run from source: `python -m hearsay` with `src` on `PYTHONPATH`. On a GPU, also put the venv's `Lib/site-packages/nvidia/{cublas,cudnn,cuda_nvrtc}/bin` folders on `PATH` (the installer bundles the CUDA DLL folders `Hearsay.spec` collects; from source, CUDA transcription otherwise fails per utterance with `cublas64_12.dll is not found` while capture keeps running).

## Build & release

**Build the installer after every code change** (~2 min): the two build commands in `RELEASING.md` § Build the installer (`Hearsay.spec` is the canonical build definition). Version bump, `AppId`, and the GitHub release flow are all in `RELEASING.md`.

`AppId` was introduced in v1.1.2: installs from v1.1.1 and earlier don't upgrade across that boundary and must be uninstalled from Add/Remove Programs first — release notes should call this out.

## Conventions

- Bug and feature tracking: see `docs/agents/issue-tracker.md`; release notes reference issues ("closes #N"). Root-level `ISSUE_*.md` files are gitignored local scratch notes — leave them untracked; durable resolutions belong in issues, release notes, and commits.
- Stage files explicitly when committing; avoid `git add -A`.
- Keep docs consistent: when changing the app or cutting a release, fix drift across `README.md` (incl. its `src/` file tree), `RELEASING.md`, and this file in the same pass.
- Verify with `python scripts/check.py` (ruff plus every `tests/test_*.py`; no hardware; dev tools in `requirements-dev.txt`; CI runs the same command). Before releasing anything that touches audio, also run `scripts/manual_device_check.py` and `scripts/manual_session_check.py` (usage in their docstrings). Both need a free GPU — another CUDA workload fails their latency checks.
- Model/beam defaults come from `scripts/benchmark_models.py` and ship as `DEFAULT_GPU_MODEL` / `DEFAULT_BEAM_SIZE` in `constants.py`.
- **The app may be recording a real meeting while you work.** Only one Hearsay runs at a time (installed and from-source share the mutex), so a from-source test run means quitting the user's installed copy — ask first. Before quitting it, running a manual check, or playing TTS audio, confirm no session is active: look for recent `Utterance N (...) transcribed` lines in `%APPDATA%\Hearsay\logs\hearsay_<date>.log` (also the first stop when diagnosing a bad session). Kill a test instance by PID only; `taskkill /IM Hearsay.exe` could hit the user's real instance.

## Architecture

The module and class docstrings are the source of truth; read the one for the area you're touching:

- App-lifetime services vs. sessions, session lifecycle, quit: `HearsayApp` in `app.py`
- Capture, pause-driven flow, mic hold / dictation ordering / PTT gating, silent-capture watchdog, dead-stream reopen: `audio/recorder.py` (`AudioRecorder`, `_MicHold`, `_DictationOrder`, `_PttInbox`, `_SilenceMonitor`, `_Loopback`)
- VAD segmentation and partials: `audio/segmenter.py`
- Mic stream, owner thread, release-when-idle, PortAudio self-heal: `audio/mic_service.py`
- Headset vs speakers, routing, `EndpointWatcher`: `audio/endpoints.py`
- Job priorities, `WorkerSession`, echo guard, partials: `transcription/worker.py`; engine overrides: `transcription/engine.py`
- Hotkeys, push-to-talk, paster: `dictation/hotkeys.py`, `push_to_talk.py`, `paster.py`
- Live typing: `LiveTyper` in `dictation/live_typer.py` (filtering, formatting, ordering, waits, push-to-talk holds), its Win32 adapters in `dictation/keyboard_output.py`, and the standalone system-only capture in `HearsayApp`
- Transcript writing and live view paragraphs: `output/markdown_writer.py`, `output/live_layout.py`, `output/formatter.py` (`ParagraphBreaks`)
- Single instance: `utils/single_instance.py`; threads: `StoppableThread` + `safe_after` in `utils/threading_utils.py`

Decisions and limits the code doesn't record:

- **Audio is never persisted to disk** (by design), so a failed transcription is unrecoverable — hence the invariant that **recording failures must be loud** (`on_fatal` for a dead recorder, the no-audio warning for alive-but-silent). Opt-in WAV retention was deliberately deferred (sketch: default-off setting, stereo WAV, system=left / mic=right).
- Transcript speaker labels are untimestamped since v1.1.5; `[m:ss]` appears only in the main window's live transcript.
- A running partial is not preempted: a final arriving meanwhile waits for it (≤ one inference of ≤15 s audio). Check `Utterance N … transcribed in` latencies in Both mode when tuning.
- Dictation known limits (logged, not surfaced): a dictation released after the session stopped, or whose transcription failed, is pasted but absent from the transcript; a cancel discards the gated audio; gate edges are accurate to about one capture block.
- New lazily-imported dependencies need hidden imports in `Hearsay.spec` (as pynput's `_win32` backends and pycaw/comtypes do).
- Config, logs, and Whisper models live under `%APPDATA%\Hearsay\`.

## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues on this repo via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context: one `GLOSSARY.md` + `docs/adr/` at the repo root, created lazily. See `docs/agents/domain.md`.
