# Hearsay v1.2 — real-time, pause-driven transcription + push-to-talk

## Context

Hearsay feels slow because the recorder cuts audio on a wall-clock timer (`CHUNK_DURATION_S`, 30 s committed / 8 s uncommitted) — logs show inference itself is only 0.5–1.4 s per window on a 6 GB laptop GPU (medium.en, CUDA fp16). Text therefore lags speech by up to a full window and words get split at edges.

Goal: transcribe system audio + mic simultaneously, emitting text when a speaker **pauses**; add a main GUI window, global hotkeys, and hold-to-talk dictation that pastes into any focused window — all in real time.

## Decisions (settled in grilling)

| # | Decision |
|---|---|
| Q1 | PTT text → pasted at cursor **and** shown in main-window history |
| Q2 | Replace fixed windows with streaming Silero VAD: end utterance after ~600 ms silence, force-cut at ~15 s |
| Q3/Q13 | Greyed partial (in-progress) text **only in "Both" mode**, lowest GPU priority — never delays finals |
| Q4 | One compact main window (start/stop, source, live transcript, PTT indicator, status, settings); tray stays; close → hide to tray; replaces live-view popup |
| Q5 | Global hotkeys: hold **Right Ctrl** = PTT, **Ctrl+Alt+H** = start/stop session, **Ctrl+Alt+L** = show/hide window; rebindable |
| Q6/Q11 | Auto-detect headset vs speakers; echo guard only when output is speakers; **always switch to the headset's own mic** when a headset is detected |
| Q14 | Re-detect live on default-device change mid-session (mic stream hot-swaps, ~1 s gap, tray + window notice) |
| Q15 | Applies to Bluetooth headsets too (log a one-time quality tip) |
| Q7 | **Benchmark first**; the maintainer picks the GPU default from real numbers |
| Q8 | Must still work on CPU (slower, no real-time promise) |
| Q9 | PTT always available while app runs, session or not |
| Q10 | PTT during a session: transcribed once, pasted, and written to the transcript as Local marked *(dictated)* |
| Q12/Q16 | Standalone dictation never written to disk; pasted text is raw (no headers/timestamps) + one trailing space |
| Q17 | Ignore PTT if held < 0.3 s or if any other key is pressed while held |
| Q18 | Model stays loaded for app lifetime; mic stays open with 0.5 s pre-roll ring buffer; Settings option "Release mic when idle" |

## Step 0 — Model benchmark (gate: the maintainer picks default before Step 1)

New `scripts/benchmark_models.py` (run with `.venv\Scripts\python.exe`):
- Reference audio: generate known-text speech to WAV with Windows SAPI (`System.Speech` `SetOutputToWaveFile` — no speaker playback), plus optional user recording via `--record 30`. Clip into 3 s / 8 s / 15 s utterances (the sizes the new design sends).
- Models: `small.en`, `medium.en`, `turbo` (cached: medium.en, turbo; small.en ≈0.5 GB download), optionally `distil-large-v3`. Decoding `beam_size` 1 vs 5. CUDA fp16, plus CPU int8 for small.en.
- Report per combo: load time, median/p90 latency per clip length (warm-up excluded), WER vs reference text, peak VRAM (`nvidia-smi`).
- Before running: confirm no live session (no recent `Chunk N transcribed` in today's log).
- Output a table → the maintainer chooses `DEFAULT_GPU_MODEL` and beam size.

## Step 1 — Streaming capture + VAD segmentation

- **`src/hearsay/audio/vad.py` (new)** — `UtteranceSegmenter` per source: feeds 512-sample 16 kHz frames to faster-whisper's bundled Silero v6 (`faster_whisper.vad` / `assets/silero_vad_v6.onnx`); state machine with speech-on threshold ~0.5, off ~0.35, 600 ms end-silence, 200 ms pre/post pad, 15 s force-cut at lowest-energy frame of the last 2 s. Probability function injectable so it unit-tests without ONNX. Emits `Utterance(source, wall_start, audio, final: bool, dictated: bool)`; in Both mode also emits a partial snapshot of the in-progress utterance every ~1 s.
- **`src/hearsay/audio/mic_service.py` (new)** — app-lifetime mic stream. Move `_open_started_mic_stream`, `_reinitialize_sounddevice`, `_resolve_mic_sounddevice`, `_close_sd_stream` out of `recorder.py` and reuse them. Keeps a 0.5 s ring buffer; fan-out to subscribers (PTT capture, session segmenter). `reopen(device_name)` for headset hot-swap. Honours `release_mic_when_idle` (open on PTT press / session start instead).
- **`src/hearsay/audio/recorder.py`** — session-scoped: opens loopback (existing `_open_loopback_stream`, `_open_with_retry`) and subscribes to `MicService` for mic; replaces `_capture_windows`/`_emit_window`/`_SourceBuffer` timer-cutting with per-source segmenters pushing utterances to the queue. Keep `_SilenceMonitor` (fed per frame-block RMS), `on_fatal`, `on_no_audio`, sub-second stop. While PTT is held during a session, the mic segmenter is gated so dictated audio isn't transcribed twice (Q10).
- **`constants.py`** — drop `CHUNK_DURATION_S` / `OVERLAP_DURATION_S` (discards the uncommitted 8 s edit); add VAD constants, `PTT_MIN_HOLD_S = 0.3`, `PTT_PREROLL_S = 0.5`.

## Step 2 — Single transcription worker with priorities

- **`src/hearsay/transcription/worker.py` (new; replaces most of `pipeline.py`)** — one app-lifetime thread owning the `TranscriptionEngine` (loaded at app start, Q18). Priority queue: **PTT > session finals > partials**; partials are latest-only per source and dropped when finals are waiting (Q13).
- **`engine.py`** — add `beam_size` (from benchmark), `condition_on_previous_text=False`; `vad_filter=False` for pre-segmented utterances, `True` for PTT audio.
- **Echo guard** — keep `_is_echo` / `_normalized_words` logic from `pipeline.py`, but compare a mic utterance against system text whose wall-time span overlaps it (±1 s) instead of the same window. Enabled only when the output endpoint is speakers. Delete `_deduplicate` / overlap tails (no overlap anymore).
- Results stay `TranscriptionResult` with source-tagged segments, plus `is_partial` and `dictated` flags.

## Step 3 — Headset detection & auto mic switch

- **`src/hearsay/audio/endpoints.py` (new)** — via `pycaw`/`comtypes`: read default render endpoint's `PKEY_AudioEndpoint_FormFactor` (Headphones/Headset → headset; Speakers/etc → speakers). Find the capture endpoint sharing its `PKEY_Device_ContainerId` → the headset mic. Register `IMMNotificationClient.OnDefaultDeviceChanged` → callback.
- `app.py` on detection/change: `MicService.reopen(headset mic or configured mic)`, toggle echo guard, update window badge (🎧/🔊), tray notify on mid-session switch (Q14). Bluetooth: one-time log + notice tip (Q15). Headset mic overrides `mic_device_name` (Q11 "always").
- Loopback follows the default render device (existing `resolve_loopback` with empty name); reopen loopback on change during a session.

## Step 4 — Hotkeys, push-to-talk, paste

- **`src/hearsay/input/hotkeys.py` (new)** — `pynput.keyboard.Listener`. `PttStateMachine` (pure, testable): press Right Ctrl → start capturing from MicService (including pre-roll); any other key down while held → cancel (shortcut); release with hold < 0.3 s → cancel; else submit audio to worker at top priority. Session/window hotkeys via `pynput.keyboard.GlobalHotKeys`. All UI effects via `safe_after`.
- **`src/hearsay/output/paster.py` (new)** — save clipboard text (Win32 clipboard via ctypes), set `text.strip() + " "`, send Ctrl+V with pynput controller, restore previous clipboard after ~200 ms. No headers or timestamps (Q12/Q16). Skip paste if text empty.
- During a session the result also goes to `MarkdownWriter` as Local with a *(dictated)* marker; standalone results go to window history only (never disk).

## Step 5 — Main window & settings

- **`src/hearsay/ui/main_window.py` (new; replaces `live_view.py`)** — CTk toplevel: Start/Stop button, source selector (System / Mic / Both), status line (model, device, 🎧/🔊 badge, active mic), PTT indicator (red dot while held, "transcribing…"), transcript textbox with a greyed tag for the current partial line that's replaced on final. Close → withdraw to tray. Reuse `_format_live_line`, `theme.py`, `window_icon.py`.
- **`tray.py`** — add "Show window"; start/stop routes to the same app methods.
- **`settings_window.py` / `config.py`** — new fields: `ptt_key="ctrl_r"`, `hotkey_toggle_session="<ctrl>+<alt>+h"`, `hotkey_toggle_window="<ctrl>+<alt>+l"`, `release_mic_when_idle=False`, `beam_size`; model default from Step 0. Hotkey capture fields ("press a key").
- **`app.py`** — load engine + start MicService, worker, hotkeys and endpoint watcher at startup; sessions only create recorder (loopback + segmenters) and writer. Keep fresh-queue-per-session, teardown join, watchdog behaviour.

## Step 6 — Writer, deps, docs, release

- `markdown_writer.py` — append per utterance; existing source-switch labels and ≥2 s paragraph gap work unchanged on wall times; render *(dictated)* marker; partials never written.
- `requirements.txt` + `Hearsay.spec` hiddenimports: `pynput` (`pynput.keyboard._win32`, `pynput.mouse._win32`), `pycaw`, `comtypes`.
- Bump version to 1.2.0 in `__init__.py`, `constants.py`, `installer.iss`. Update `README.md` (hotkeys, PTT, headset behaviour), `CLAUDE.md` architecture section (VAD segmentation, worker priorities, MicService, hotkeys, endpoints; remove window/overlap/dedup text), `src/` tree. Open a GitHub issue tracking the redesign for release notes.
- Build installer after changes (`pyinstaller --noconfirm Hearsay.spec`, then ISCC).

## Verification

1. Unit tests (no hardware), extend `tests/test_pipeline_writer.py` or add `tests/test_realtime.py`:
   - `UtteranceSegmenter` with scripted probabilities: ends at 600 ms silence, pads, force-cuts at 15 s, partial cadence only when enabled.
   - `PttStateMachine`: <0.3 s tap ignored, Ctrl+C cancels, normal hold submits.
   - Time-overlap echo guard: overlapping echo dropped, non-overlapping kept, disabled in headset mode.
   - Worker priority: PTT before finals before partials; stale partials dropped.
   - Paster formatting: raw text + single trailing space.
   - Writer: *(dictated)* marker, partials never written, labels/paragraphs intact.
2. `python scripts/manual_device_check.py` updated for utterance output (after confirming no live session) — check log `Utterance transcribed in X.Xs` latency.
3. Manual: run from source (`python -m hearsay`), Both mode on laptop speakers → text appears ≈1–1.5 s after each pause, greyed partials update; plug in headset mid-session → badge flips, mic switches, echo guard off; hold Right Ctrl in Notepad and in a browser prompt box → text + trailing space pasted, clipboard restored; Ctrl+C with Right Ctrl → nothing recorded; Ctrl+Alt+H / Ctrl+Alt+L work while another app has focus.
4. Build installer and smoke-test the frozen build (hotkeys + pycaw imports work under PyInstaller).
