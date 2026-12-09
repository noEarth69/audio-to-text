# Code review: changes since v1.2.0

- **Reviewed:** 2026-12-09
- **Range:** `v1.2.0` (0444fd1) to `master` at 5c55516. That is 46 commits and 41 files (+2261 / −599).
- **Specs:** GitHub issues #14–#20 (live typing), #25–#29 and #34 (bug fixes), and PRs #21–#23.
- **Standards:** `CODING_STANDARDS.md`, `CLAUDE.md`, plus a fixed list of Fowler code smells.

The review has two separate parts. **Standards** asks whether the code follows the repo's rules. **Spec** asks whether it does what the issues asked for. They are kept apart on purpose, so findings are not ranked against each other.

Line numbers refer to 5c55516 and will drift as fixes land.

---

## Standards

**No hard violations.** The thread rules in `CODING_STANDARDS.md` hold:
- `LiveTyper` subclasses `StoppableThread`.
- Every one-off thread has a name: `SessionStart`, `LiveTypingStart`, `LiveTypingStop`, `DictationPaste`, `WizardGpuDetect` and `WizardModelDownload`.
- Every hop onto the Tk thread goes through `safe_after`. That covers the hotkey, tray and fatal callbacks, the wizard, and the off-main path of `_consume_results`.

Nothing conflicts with `CLAUDE.md`. For example, there are no new lazy imports that would need `Hearsay.spec` hidden imports.

### Breaches of documented standards (judgement calls)

These break the "Known limits reach the README" rule:

- [x] **S1. A silent capture during live typing gets no warning.** `src/hearsay/app.py:134` says so in a docstring: "Silence is not a failure: the standalone capture has no no-audio handler". The Live typing section of the README (README.md:31-56) never mentions it, which also cuts against "recording failures must be loud" in CLAUDE.md. Fix this by documenting the limit or by adding a no-audio handler.
  - **Fixed by documenting the limit.** The README now lists it as a known limit, and the `HearsayApp` docstring says why. A no-audio handler would fire whenever nothing is playing, because loopback is silent then. A System session still warns.
- [x] **S2. The hotkey-fallback notice can be lost.** `_LOAD_NOTICE_ATTEMPTS` (`app.py:58`): if the tray icon doesn't show within 60 s, the one-time hotkey-fallback notice is only logged. README.md:67 promises "a one-time notification".
  - **Fixed.** `_show_load_notice` now retries once a second until the tray shows the notice or Hearsay quits, and logs a warning once at 60 s (`_LOAD_NOTICE_WARN_S`).
- [x] **S3. A late paste can be split by typing.** In `live_typer.py`, `_waiting_for_paste` gives up after `PASTE_WAIT_S` (10 s) without a paste, and typing resumes, so live-typed text can split a paste that arrives late. The README only covers the reverse case, a paste waiting for a typed utterance. See also **P3**.
  - **Documented** as a README known limit: "Typing waits at most 10 s for a dictation's paste." The behaviour itself is P3.

This one breaks the "Docs stay consistent" rule:

- [x] **S4. The README tree describes the recorder wrongly.** README.md:191 still says `recorder.py  # AudioRecorder thread (per session)`. Live typing's standalone capture now uses `AudioRecorder` too (`app.py` `_start_live_recorder`).
  - **Fixed:** the README tree now says "per session, and live typing's standalone capture".

### Code smells (judgement calls)

- [x] **S5. Duplicated Code: device handover.** The handover steps appear twice, at `app.py:784` and `app.py:1069`. Each does `previous, released = self._devices_released, threading.Event()` and later `previous.wait(timeout=60); released.set()` (`:837`, `:1078`). Extract one helper.
  - **Fixed:** `_begin_device_release()` returns the release function; the teardown and `_LiveCapture.shut_down` both call it.
- [x] **S6. Duplicated Code: draining results.** `_poll_live_capture` (`app.py:1024`) repeats the drain / show / offer loop of `_consume_results` (`app.py:889`).
  - **Fixed:** `_poll_live_capture` calls `_consume_results` with no writer.
- [x] **S7. Duplicated Code / Repeated Switches:**
  - `self._worker is not None and self._worker.loaded` is repeated at `app.py:349`, `:691`, `:804`, `:875` and `:996`, next to an existing model-ready check at `:435`. Use one helper.
  - The idle status is picked with a ternary on `self._live_typing` in several places, such as `:350` (`'Live typing on' if self._live_typing else 'Ready'`), `:876` and `_apply_config_changes`. Add one `_idle_status()`.
  - **Fixed:** added `_model_loaded()` and `_idle_status()`. The endpoint-change status keeps its short "Live typing on" label, and the reload keeps its explicit status, because `reload()` is asynchronous and `loaded` is still True right after it.
- [x] **S8. Data Clumps.** `origin` and `live_gen` always travel together through `_consume_results`, `_offer_live` and the teardown arguments. `_teardown_recording` (`app.py:811`) now takes 10 positional parameters, including `devices_released` and `previous_release`. Bundle them into a small type.
  - **Fixed:** `_LiveTarget(origin, gen)` replaces the origin/live_gen pair. `_EndedSession` holds the teardown's state, so `_teardown_recording(ended, release_devices, final_status)` now takes three parameters.
- [x] **S9. Divergent Change / Feature Envy.** `app.py` grew by 431 lines, so `HearsayApp` now also runs the live-capture lifecycle. `_poll_live_capture`, `_watch_live_recorder` and `_stop_live_capture` mostly work on `_LiveCapture`'s data (`app.py:94`). `_LiveCapture` is a bare data holder that could own these methods.
  - **Fixed, in part:** `_LiveCapture` now owns `start_recorder`, `recorder_died`, `live_target` and `shut_down`. Polling and failure handling stay in `HearsayApp`, because they need Tk and the app's live-typing state.
- [x] **S10. Speculative Generality.** `on_toggle_live_typing` is optional (`None`) in `ui/tray.py:46` and `dictation/hotkeys.py:307`, but the only production caller always passes it. The tray also has a "no item" branch for the `None` case. Make it required and drop that branch.
  - **Fixed:** the toggle is required in the tray and in `KeyRouter`. The tray's "no item" branch and the router-without-toggle test are gone, and the `test_pipeline_writer.py` fixture passes the toggle.
- [x] **S11. Mysterious Name (mild):**
  - `_Item` (`live_typer.py:40`) could be `_QueuedUtterance`.
  - `_live_typing_combo` (`hotkeys.py:321`) doesn't match the naming of its neighbours `_session` and `_window`.
  - The magic `8` in `del self._pasted_early[:-8]` (`live_typer.py:194`) needs a named constant.
  - **Fixed:** `_QueuedUtterance`, `KeyRouter._live_typing`, and `_PASTED_EARLY_MAX`.

---

## Spec

### (a) Missing or partial

Nothing significant. The tests asked for in #18, #19 and #20 are all in `tests/test_live_typer.py` (553–696). `tests/test_pipeline_writer.py` is unchanged.

- [x] **P1. The README hardcodes the push-to-talk key.** README.md:121 says "while you hold Right Ctrl". #14 story 7 makes push-to-talk rebindable ("rebind… in Settings"), so the README should refer to the configured push-to-talk key rather than a fixed one.
  - **Fixed:** line 121 and the same wording in the Push-to-talk section (the cancel, mic-gate and release-mic bullets) now say "the push-to-talk key". Right Ctrl is named only as the default. The main window's label already follows the configured key.

### (b) Behaviour that wasn't asked for

- **Wizard GPU-detection rework** (c9220ce, 5c55516). This is **in scope**: the commits close **#34**, a follow-up to #29. #34 asks for config to be applied on the Tk thread and for Next to stay disabled until detection finishes (`src/hearsay/ui/wizard.py:126-131`). Only the detection-failed path (`wizard.py:173-201`) goes beyond what #34 suggests, and it is a reasonable addition. `tests/test_wizard_gpu.py` covers it. Nothing to fix.
- [x] **P2. `SystemTrayIcon.notify` now skips silently for every caller.** It returns False and does nothing when `not self._icon.visible` (`src/hearsay/ui/tray.py:119-131`). This was added for the #27 retry, but other early notices use the same path with no retry, so they can now be lost silently. One example is the model-failed notice at startup (`app.py` `_on_model_failed`). Either retry or queue notices until the tray shows, or limit the skip to the #27 caller.
  - **Fixed by queueing.** `SystemTrayIcon.notify` queues notices until the icon shows. The icon now starts through a pystray `setup` callback, which makes it visible and then sends the queue. Notices still queued at quit are logged. This replaces S2's once-a-second retry, so `_show_load_notice` and `_LOAD_NOTICE_WARN_S` are gone. The tray test is in `tests/test_pipeline_writer.py`.
- **Accepted extras.** `Paster.paste_async(on_done, before)` and `DictationController(on_done)` go beyond the #14 interface, but the #20 and #25 comments justify them. Nothing to fix.

### (c) Implemented but looks wrong

- [x] **P3. Two 10 s timers that don't line up.** #14 says: "Before typing each item it waits until… no earlier dictation is pending".
  - The live typer's paste deadline starts when the push-to-talk key is released (`live_typer.py:172`, `PASTE_WAIT_S`).
  - The paste thread separately waits up to `STARTED_FINISH_WAIT_S` (also 10 s) in `before()` (`paster.py` run, `app.py` `_on_dictation_done`). That wait only starts after the dictation is transcribed.
  - If transcription plus that wait goes past 10 s (CPU-only, or a long hold), `_waiting_for_paste` gives up (`live_typer.py:197-206`). Queued items start typing, and the paste then lands among them.

  That is the split #20 set out to prevent. The README mentions only the started-utterance case (README.md:133). Possible fixes:
  - start the live typer's deadline when the paste is ready, not at key release
  - have the paster tell the typer when it is done or has failed, instead of relying on a timeout
  - **Fixed** by combining both. Typing now waits for the paste report, and each dictation has its own deadline that follows it through two stages:
    - From release until transcription, the wait is a `TRANSCRIBE_WAIT_S` (300 s) safety net. The worker reports every dictation, including failed and dropped ones.
    - `_on_dictation_done` calls the new `LiveTyper.dictation_transcribed()`, which restarts the deadline at `PASTE_WAIT_S`. That is now `STARTED_FINISH_WAIT_S` + 10 s, so it always outlasts the paste's own wait.
    - A dictation already transcribed when `dictation_finished()` runs gets `PASTE_WAIT_S` straight away.
  - The README limit (S3) is reworded to match, and `tests/test_live_typer.py` covers the slow-transcription case.
- **P4. The focus pause drops queued utterances.** This is noted, not a defect. #14 story 23 says "nothing typed while a Hearsay window… has focus". That holds, because an utterance that has started pauses: `pump` returns before `_send_text` (`live_typer.py:269-274`). Meanwhile, every queued utterance that hasn't started is dropped. This matches the spec and the README (README.md:129).

### Spot-checks that are correct

- Handover event order: `_stop_live_capture` runs before `_after_devices_released` (`app.py:614-620`, `647`).
- The teardown drain is tagged with the `live_gen` at stop time, so after an off/on it isn't typed.
- The loopback reopen applies to both recorders (`app.py:168-172`).
- A refused toggle snaps back (`main_window.py` `_on_live_typing_clicked`).
- The #27 fallback keeps the other hotkeys and saves them (`config.py:132-147`).

---

## Summary

| Axis | Hard | Judgement calls / defects | Worst |
|---|---|---|---|
| Standards | 0 | 11 (S1–S11) | S1: a silent capture during live typing gets no warning, and the README doesn't say so |
| Spec | 0 gaps | 3 to fix (P1–P3) | P3: the two 10 s timers don't line up, so a slow dictation paste can still be split |
