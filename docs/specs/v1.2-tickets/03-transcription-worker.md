## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

Prefactor: replace the per-session `TranscriptionPipeline` with one app-lifetime `TranscriptionWorker` thread that owns the `TranscriptionEngine`. The model is loaded once at app start and stays loaded for the app's lifetime, so starting a second session has no model-load delay. Sessions submit jobs to the worker and receive `TranscriptionResult`s (source-tagged segments) on the session's result queue; fresh queues per session are kept, so nothing bleeds across sessions.

For now the worker still consumes the recorder's fixed windows and keeps the current per-window echo guard and overlap dedup, so transcripts are unchanged. The worker's job interface is designed so later tickets can add priorities (push-to-talk > finals > partials) and per-utterance jobs.

## Acceptance criteria

- [ ] The engine is loaded once at app startup (status shown while loading) and never reloaded between sessions; starting a session after the first is immediate.
- [ ] Results carry source-tagged segments and are delivered only to the session that submitted them.
- [ ] Session teardown waits for in-flight work for that session without stopping the worker; the `is_alive()` watchdog still covers the recorder.
- [ ] `TranscriptionResult` gains `is_partial` and `dictated` flags (default false) for later tickets.
- [ ] The existing pipeline tests are rewritten against the worker seam (stub engine → worker → `MarkdownWriter`) and pass: echo guard, dedup, merge/sort, labels, paragraphs, empty session.
- [ ] Works on CPU-only machines (slower).
- [ ] CLAUDE.md pipeline/session-lifecycle notes updated; installer builds.
