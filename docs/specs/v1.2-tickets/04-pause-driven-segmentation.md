## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

The headline change: sessions emit text when a speaker pauses instead of on a 30 s timer. Each source gets an `UtteranceSegmenter` fed 512-sample 16 kHz frames and scored by faster-whisper's bundled Silero VAD v6. It is a state machine: speech-on ~0.5, speech-off ~0.35, end after ~600 ms silence, 200 ms pre/post padding, force-cut at 15 s at the lowest-energy frame of the last 2 s. The speech-probability function is injectable so it tests without ONNX. It emits `Utterance(source, wall_start, audio, final, dictated)`.

The recorder (loopback + `MicService` subscription) pushes utterances to the worker instead of cutting windows. The worker transcribes each utterance with `vad_filter` off. The echo guard keeps its ≥80% in-order normalized-word match but compares a mic utterance with system text whose wall-time span overlaps it (±1 s). Overlap dedup, overlap tails, window cutting, and the chunk/overlap constants are deleted. The writer appends per utterance; Remote/Local labels and ≥2 s paragraph gaps work on wall-clock times. The silence monitor is fed per frame-block RMS.

## Acceptance criteria

- [ ] In a live session, text for an utterance appears roughly 1–1.5 s after the speaker pauses (GPU); a non-stop speaker still produces text at least every ~15 s.
- [ ] Segmenter unit tests with scripted probabilities: ends after 600 ms silence; pre/post padding present; 15 s force-cut lands on the lowest-energy frame in the last 2 s; short blips below threshold produce nothing.
- [ ] Worker+writer tests: overlapping mic echo dropped; non-overlapping mic speech with similar words kept; labels on source switch; paragraph on ≥2 s gap; empty session message.
- [ ] Window cutting, `AudioChunk` windows, overlap dedup, and chunk/overlap constants are removed; VAD constants added.
- [ ] Silent-capture warning (~60 s, repeat ~120 s), `on_fatal`, and sub-second stop still work.
- [ ] Manual device check script updated for per-utterance output and logs `Utterance transcribed in X.Xs`; run it (after confirming no live session) before closing.
- [ ] CLAUDE.md architecture updated (VAD segmentation; remove window/overlap/dedup text); installer builds.
