## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

A benchmark script that tells the maintainer which model and beam size to ship as the GPU default, then that choice wired into the app.

The script generates known-text reference speech to WAV with Windows speech synthesis (written to file, never played through speakers), optionally takes a user recording (`--record 30`), and clips it into 3 s / 8 s / 15 s utterances, the sizes the new design sends. It compares `small.en`, `medium.en`, `turbo` (optionally `distil-large-v3`), beam size 1 vs 5, CUDA fp16, plus CPU int8 for `small.en`. Per combination it reports load time, median/p90 latency per clip length (warm-up excluded), WER vs the reference text, and peak VRAM. Before running it refuses to start if a live session appears to be recording (recent transcription lines in today's log).

**Human in the loop:** the maintainer reads the table and picks the default GPU model and beam size. Then the engine gains a `beam_size` parameter (and `condition_on_previous_text=False`), config gains `beam_size` with the chosen default, Settings exposes it, and the default GPU model is set to the chosen one.

## Acceptance criteria

- [ ] Script runs from the project venv, produces the table above, and never plays audio aloud.
- [ ] Script checks for a live session first and exits with a clear message if one is found.
- [ ] Results table and the maintainer's choice are recorded in a comment on this issue.
- [ ] Engine accepts `beam_size` and uses `condition_on_previous_text=False`.
- [ ] Config has `beam_size` (default = chosen value); existing configs without it load fine.
- [ ] Settings shows a beam-size control; changing it takes effect for the next job without restarting.
- [ ] Default GPU model = chosen model; CPU default still works.
- [ ] README/CLAUDE.md updated; installer builds.
