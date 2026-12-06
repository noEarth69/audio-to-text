## Parent

v1.2: real-time pause-driven transcription, push-to-talk dictation, main window & hotkeys — #1

## What to build

Push-to-talk during an active session: the dictation is transcribed once, pasted at the cursor, and written to the session transcript as Local with a *(dictated)* marker. While Right Ctrl is held, the session's mic segmenter is gated so the dictated audio is not also transcribed as ordinary Local speech. System audio keeps being transcribed normally.

## Acceptance criteria

- [ ] During a session, a dictation is pasted and appears in the transcript as Local marked *(dictated)*, in wall-clock order with other utterances.
- [ ] The same speech does not also appear as an ordinary Local utterance.
- [ ] Segmenter test: gating suppresses mic utterances for the held interval and resumes after.
- [ ] Writer test: *(dictated)* marker rendered; labels and paragraph gaps intact around it.
- [ ] Outside a session, dictation still goes only to window history (never disk).
- [ ] README/CLAUDE.md updated; installer builds.
