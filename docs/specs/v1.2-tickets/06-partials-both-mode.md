## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

In Both mode the main window shows greyed in-progress text for the utterance currently being spoken, replaced by the final text when the utterance ends. The segmenter emits a partial snapshot of the in-progress utterance about every 1 s when partials are enabled (Both mode only). The worker gives finals priority over partials: partials are latest-only per source and are dropped while finals are waiting, so live feedback never delays final text. Partials are never written to the transcript file.

## Acceptance criteria

- [ ] Both mode: greyed partial line updates about once a second while someone speaks and is replaced in place by the final line.
- [ ] System-only and Mic-only modes produce no partials.
- [ ] Segmenter test: partial cadence ~1 s only when enabled.
- [ ] Worker test: with finals queued, partials wait or are dropped; only the latest partial per source is ever transcribed.
- [ ] Writer test: partials never reach the markdown file.
- [ ] Final-text latency in Both mode is not measurably worse than without partials (check the utterance latency log).
- [ ] CLAUDE.md updated (worker priorities); installer builds.
