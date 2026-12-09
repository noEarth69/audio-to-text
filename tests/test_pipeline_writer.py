"""Fast logic tests for segmentation, the transcription worker and markdown writer.

Runs against a stub engine and scripted speech probabilities — no audio
hardware, no Whisper model, no ONNX runtime, finishes in seconds:

    python tests/test_pipeline_writer.py

Covers: the UtteranceSegmenter state machine (end-of-utterance silence,
pre/post padding, 15 s force-cut at the quietest frame, blips, stream
stalls), worker sessions (per-utterance transcription, result routing,
close/drain, priorities, load failure, reload), the time-overlap echo guard
(and its headset-mode off switch), headset/speakers classification and route
planning, the EndpointWatcher (debounce, change filtering, failure fallback),
push-to-talk (key state machine, capture with pre-roll, top-priority
dictation jobs, paste format and clipboard restore), dictation during a
session (segmenter gate, recorder gating + dictation placement, worker uses
the dictated text, *(dictated)* marker), release-mic-when-idle,
source-label placement (switches, single-source, gap paragraphs),
post-process label preservation, empty-session output, global hotkeys
(binding validation, key routing for push-to-talk / combos / Settings
capture), config beam_size and hotkey loading, and engine beam_size
passthrough.
"""
import queue
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from hearsay.audio.devices import AudioDevice, match_device_by_name
from hearsay.audio.mic_service import MIC_OPEN_ATTEMPTS, MicService
from hearsay.audio.recorder import _DictationOrder, _MicHold, _SilenceMonitor
from hearsay.audio.segmenter import Utterance, UtteranceSegmenter
from hearsay.constants import AUDIO_SOURCE_MIC, AUDIO_SOURCE_SYSTEM
from hearsay.output.markdown_writer import MarkdownWriter
from hearsay.transcription.engine import TranscriptionResult
from hearsay.dictation.paster import Paster, format_paste_text
from hearsay.dictation.push_to_talk import (
    PTT_IDLE,
    PTT_RECORDING,
    PTT_TRANSCRIBING,
    Dictation,
    DictationController,
    DictationJob,
    PttStateMachine,
)
from hearsay.transcription.worker import (
    PRIORITY_FINAL,
    PRIORITY_PARTIAL,
    PRIORITY_PTT,
    TranscriptionWorker,
)

OUT = Path(tempfile.mkdtemp(prefix="hearsay_test_"))

FAILURES = []


def check(cond, msg):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {msg}")
    if not cond:
        FAILURES.append(msg)


class FakeEngine:
    """Returns canned results keyed by id() of the audio array."""

    def __init__(self):
        self.responses = {}
        self.loaded = False
        self.vad_flags = []

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def register(self, arr, text, segments):
        self.responses[id(arr)] = (text, segments)
        return arr

    def transcribe(self, audio, chunk_index=0, vad_filter=None, beam_size=None):
        self.vad_flags.append(vad_filter)
        text, segments = self.responses[id(audio)]
        return TranscriptionResult(
            text=text,
            segments=[dict(s) for s in segments],
            language="en",
            language_probability=0.99,
            chunk_index=chunk_index,
        )


_counter = 0


def new_arr(seconds=1.0):
    """Distinct dummy audio array (identity is what matters, not content)."""
    global _counter
    _counter += 1
    return np.random.default_rng(_counter).random(int(seconds * 16000)).astype(np.float32)


def drain(q):
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def utt(engine, source, start, seconds, text, segments=None):
    """Register canned text for a fresh utterance and return the Utterance."""
    if segments is None:
        segments = [{"start": 0.2, "end": seconds - 0.2, "text": text}]
    audio = engine.register(new_arr(seconds), text, segments)
    return Utterance(source=source, wall_start=start, audio=audio)


def run_utterances(engine, utterances):
    """Feed Utterances through a real worker session, return its results."""
    worker = TranscriptionWorker(engine)
    worker.start()
    tq = queue.Queue()
    session = worker.open_session(tq)
    for u in utterances:
        session.submit_utterance(u)
    check(session.close(timeout=10), "session drained on close")
    worker.stop()
    worker.join(timeout=5)
    return drain(tq)


# ── UtteranceSegmenter (scripted probabilities, no ONNX) ─────────────

FS = 512
FRAME_S = FS / 16000  # 32 ms
SPEECH_AMP, QUIET_AMP = 0.1, 0.001


def frames_audio(amps):
    return np.concatenate([np.full(FS, a, np.float32) for a in amps])


class Scripted:
    """Speech-probability function replaying a fixed script, frame by frame."""

    def __init__(self, probs):
        self.probs = list(probs)
        self.calls = 0

    def __call__(self, frame):
        p = self.probs[self.calls] if self.calls < len(self.probs) else 0.0
        self.calls += 1
        return p


def energy_prob(frame):
    """Speech iff the frame is loud — for tests that insert silence frames."""
    return 0.9 if float(np.sqrt(np.mean(frame.astype(np.float64) ** 2))) > 0.05 else 0.0


def make_seg(prob_fn, **kw):
    out = []
    seg = UtteranceSegmenter(AUDIO_SOURCE_MIC, out.append, speech_prob=prob_fn, **kw)
    return seg, out


print("== Segmenter: utterance ends after ~600 ms of silence ==")
lead, speech, tail = 20, 31, 30
probs = [0.0] * lead + [0.9] * speech + [0.0] * tail
amps = [QUIET_AMP] * lead + [SPEECH_AMP] * speech + [QUIET_AMP] * tail
seg, out = make_seg(Scripted(probs))
audio = frames_audio(amps)
emit_frame = None
for i in range(len(probs)):  # one frame at a time to see exactly when it ends
    seg.feed(audio[i * FS:(i + 1) * FS])
    if out and emit_frame is None:
        emit_frame = i
last_speech = lead + speech - 1
silence_s = (emit_frame - last_speech) * FRAME_S if emit_frame is not None else None
check(len(out) == 1, f"one utterance emitted ({len(out)})")
check(silence_s is not None and 0.6 <= silence_s < 0.65,
      f"emitted once ~600 ms of silence followed the speech ({silence_s})")
check(not seg.in_utterance, "segmenter back to idle after the utterance")

print("== Segmenter: pre/post padding ==")
u = out[0]
pre = round(lead * FRAME_S - u.wall_start, 3)
post = round(u.duration - pre - speech * FRAME_S, 3)
check(0.2 <= pre < 0.25, f"~200 ms of pre-padding before the first speech frame ({pre}s)")
check(0.2 <= post < 0.25, f"~200 ms of post-padding after the last speech frame ({post}s)")
pad_n = int(round(pre * 16000))
check(np.allclose(u.audio[:pad_n], QUIET_AMP) and np.allclose(u.audio[pad_n:pad_n + FS], SPEECH_AMP),
      "pre-pad is the audio just before speech onset")
check(np.allclose(u.audio[-int(round(post * 16000)):], QUIET_AMP), "post-pad is the trailing audio")
check(u.source == AUDIO_SOURCE_MIC and u.final and not u.dictated,
      "utterance tagged with its source, final, not dictated")

print("== Segmenter: irregular block sizes give the same result ==")
seg_b, out_b = make_seg(Scripted(probs))
for i in range(0, len(audio), 700):
    seg_b.feed(audio[i:i + 700])
seg_b.flush()
check(len(out_b) == 1 and np.array_equal(out_b[0].audio, u.audio)
      and abs(out_b[0].wall_start - u.wall_start) < 1e-9,
      "reframing arbitrary blocks into 512-sample frames is exact")

print("== Segmenter: hysteresis keeps mid-level frames inside an utterance ==")
probs_h = [0.9] * 10 + [0.4] * 30 + [0.0] * 25
seg_h, out_h = make_seg(Scripted(probs_h))
seg_h.feed(np.zeros(len(probs_h) * FS, np.float32))
check(len(out_h) == 1 and out_h[0].duration >= 40 * FRAME_S,
      f"0.4 (between off 0.35 and on 0.5) continues speech ({[round(o.duration, 2) for o in out_h]})")

print("== Segmenter: blips produce nothing ==")
seg_c, out_c = make_seg(Scripted([0.45] * 100))  # never reaches the on-threshold
seg_c.feed(np.zeros(100 * FS, np.float32))
seg_c.flush()
check(out_c == [], "sub-threshold probabilities never start an utterance")
seg_d, out_d = make_seg(Scripted([0.0] * 10 + [0.9] * 3 + [0.0] * 40))  # 96 ms blip
seg_d.feed(np.zeros(53 * FS, np.float32))
seg_d.flush()
check(out_d == [], "a sub-250 ms speech blip is discarded")

print("== Segmenter: 15 s force-cut at the quietest frame of the last 2 s ==")
n = 1250  # 40 s of non-stop speech
amps_f = [SPEECH_AMP] * n
amps_f[300] = 0.0001  # quieter, but outside the last-2 s search window
amps_f[440] = 0.01    # quietest frame inside the window (frames 406..468)
seg_f, out_f = make_seg(Scripted([0.9] * n))
seg_f.feed(frames_audio(amps_f))
seg_f.flush()
check(len(out_f) >= 3, f"non-stop speech split into several utterances ({len(out_f)})")
first = out_f[0]
check(first.wall_start == 0.0 and len(first.audio) == 440 * FS,
      f"first cut lands on the quietest frame of the last 2 s ({len(first.audio) / FS} frames)")
check(abs(out_f[1].wall_start - 440 * FRAME_S) < 1e-9,
      "next utterance starts at the cut frame (no audio lost or repeated)")
check(sum(len(o.audio) for o in out_f) == n * FS, "cuts partition the audio exactly")
check(all(o.duration <= 15.0 for o in out_f),
      f"no utterance exceeds 15 s ({[round(o.duration, 1) for o in out_f]})")

print("== Segmenter: stalled stream (loopback goes quiet) still ends the utterance ==")
seg_s, out_s = make_seg(energy_prob)
seg_s.advance_to(9.0)  # nothing captured for the first 9 s
seg_s.feed(np.full(16000, SPEECH_AMP, np.float32), end_time=10.0)
check(out_s == [], "no utterance while speech is in progress")
seg_s.advance_to(10.2)
check(out_s == [], "a lag within callback jitter is not treated as silence")
seg_s.advance_to(11.0)
check(len(out_s) == 1, "time without audio counts as silence and ends the utterance")
if out_s:
    check(abs(out_s[0].wall_start - 9.0) < 1e-6,
          f"wall_start follows capture time, not sample count ({out_s[0].wall_start})")
seg_s.advance_to(100.0)
seg_s.feed(np.full(16000, SPEECH_AMP, np.float32), end_time=101.0)
seg_s.flush()
check(len(out_s) == 2 and abs(out_s[1].wall_start - 100.0) < 0.05,
      f"long gaps skip ahead without emitting silence ({[round(o.wall_start, 2) for o in out_s]})")

print("== Segmenter: flush emits the in-progress utterance ==")
seg_e, out_e = make_seg(Scripted([0.9] * 20))
seg_e.feed(np.full(20 * FS, SPEECH_AMP, np.float32))
check(out_e == [] and seg_e.in_utterance and seg_e.utterance_start == 0.0,
      "utterance still in progress")
seg_e.flush()
check(len(out_e) == 1 and len(out_e[0].audio) == 20 * FS, "flush emits it")

print("== Segmenter: partial snapshots about every 1 s, only when enabled ==")
# 3.84 s of speech starting at 0.64 s, then silence that ends the utterance.
probs_p = [0.0] * 20 + [0.9] * 120 + [0.0] * 30
seg_p, out_p = make_seg(Scripted(probs_p), partial_interval_s=1.0)
seg_p.feed(np.zeros(len(probs_p) * FS, np.float32))
partials_p = [o for o in out_p if not o.final]
finals_p = [o for o in out_p if o.final]
check(len(finals_p) == 1 and out_p[-1].final, "the utterance still ends with one final")
check(len(partials_p) == 3, f"a partial for each full second of speech ({len(partials_p)})")
ends_p = [round(p.wall_end, 2) for p in partials_p]
gaps_p = [round(b - a, 2) for a, b in zip(ends_p, ends_p[1:])]
check(all(0.95 <= g <= 1.05 for g in gaps_p), f"partials ~1 s apart ({ends_p})")
check(all(p.wall_start == finals_p[0].wall_start and p.source == AUDIO_SOURCE_MIC
          for p in partials_p),
      "each partial snapshots the in-progress utterance from its start")
check(all(p.wall_end <= finals_p[0].wall_end for p in partials_p),
      "partials never run past the final utterance")

seg_q, out_q = make_seg(Scripted(probs_p))
seg_q.feed(np.zeros(len(probs_p) * FS, np.float32))
check(len(out_q) == 1 and out_q[0].final, "no partials when partials are disabled (default)")

# Speech then a long pause before the end: no repeat partial for silence alone.
probs_r = [0.9] * 40 + [0.0] * 18
seg_r, out_r = make_seg(Scripted(probs_r), partial_interval_s=1.0, min_silence_s=2.0)
seg_r.feed(np.zeros(len(probs_r) * FS, np.float32))
seg_r.feed(np.zeros(40 * FS, np.float32))  # Scripted returns 0.0 once exhausted
part_r = [o for o in out_r if not o.final]
check(len(part_r) == 1, f"no new partial while only silence was added ({len(part_r)})")

print("== Segmenter: push-to-talk gate suppresses mic speech while held ==")
SR = 16000


def tone(seconds, amp):
    return np.full(int(seconds * SR), amp, np.float32)


seg_g, out_g = make_seg(energy_prob)
seg_g.feed(tone(1.0, SPEECH_AMP))   # 0-1 s speech
seg_g.feed(tone(1.0, 0.0))          # 1-2 s pause -> emitted
seg_g.feed(tone(1.0, SPEECH_AMP))   # 2-3 s speech, still in progress at the press
check(len(out_g) == 1 and seg_g.in_utterance, "earlier utterance out, next one in progress")
seg_g.set_gated(True, cutoff=2.5)   # press at 3.0 s; the dictation owns audio from 2.5 s
check(len(out_g) == 2 and not seg_g.in_utterance,
      f"gate emits the in-progress speech before the cutoff ({len(out_g)})")
if len(out_g) == 2:
    check(1.7 < out_g[1].wall_start < 2.0,
          f"pre-cutoff utterance keeps its pre-pad ({out_g[1].wall_start:.2f})")
    check(out_g[1].wall_end <= 2.5 + 1e-6,
          f"nothing at or after the cutoff is emitted ({out_g[1].wall_end:.3f})")
seg_g.feed(tone(2.0, SPEECH_AMP))   # 3-5 s dictated speech
seg_g.feed(tone(1.0, 0.0))          # 5-6 s pause while still held
check(len(out_g) == 2 and not seg_g.in_utterance, "speech while gated produces nothing")
seg_g.set_gated(False)              # release at 6.0 s
seg_g.feed(tone(1.0, SPEECH_AMP))   # 6-7 s ordinary speech again
seg_g.feed(tone(1.0, 0.0))
check(len(out_g) == 3, f"speech after release is segmented again ({len(out_g)})")
if len(out_g) == 3:
    check(out_g[2].wall_start >= 6.0 - FRAME_S,  # the frame straddling the release
          f"no pre-pad spliced in from the gated audio ({out_g[2].wall_start:.3f})")

seg_b, out_b = make_seg(energy_prob)
seg_b.feed(tone(1.0, 0.0))
seg_b.feed(tone(1.0, SPEECH_AMP))   # speech starts 1.0 s; press at 2.0 s
seg_b.set_gated(True, cutoff=1.1)   # only 0.1 s of speech before the cutoff: a blip
check(out_b == [] and not seg_b.in_utterance, "too little pre-cutoff speech is discarded")
seg_b.flush()
check(out_b == [], "flush while gated emits nothing")

print("== Recorder: mic utterances wait for overlapping system speech ==")
hold = _MicHold(tolerance_s=1.0)
m1 = Utterance(AUDIO_SOURCE_MIC, 10.0, np.zeros(32000, np.float32))  # 10-12 s
hold.add(m1)
check(hold.release(system_busy_since=9.0) == [], "held while system speech started before it is open")
check(hold.release(system_busy_since=12.5) == [], "held while system speech is within tolerance")
check(hold.release(system_busy_since=13.5) == [m1], "released once system speech began after it")
hold.add(m1)
check(hold.release(system_busy_since=None) == [m1], "released when the system segmenter is idle")
hold.add(m1)
check(hold.release(system_busy_since=5.0, force=True) == [m1], "force releases everything (stop)")

print("== Recorder: a dictation goes ahead of system speech that started after it ==")


def sys_u(start, seconds=1.0):
    return Utterance(AUDIO_SOURCE_SYSTEM, start, np.zeros(int(seconds * 16000), np.float32))


order_o = _DictationOrder()
early, during, across = sys_u(5.0, 6.0), sys_u(11.0), sys_u(13.5, 3.0)
order_o.opened(10.0)                      # key pressed; dictation starts at 10 s
check(not order_o.defer(early), "system speech that started before the dictation goes first")
check(order_o.defer(during) and order_o.defer(across),
      "system speech starting during (or running past) the dictation waits")
check(not order_o.defer(Utterance(AUDIO_SOURCE_MIC, 12.0, np.zeros(16000, np.float32))),
      "mic utterances are never deferred (the mic hold orders them)")
check(order_o.placed() == [during, across], "deferred speech follows once the dictation is placed")
check(not order_o.defer(sys_u(20.0)), "nothing deferred with no dictation pending")

order_o.opened(10.0)
order_o.opened(20.0)                      # a second dictation before the first is placed
s15, s25 = sys_u(15.0), sys_u(25.0)
order_o.defer(s15)
order_o.defer(s25)
check(order_o.placed() == [s15], "after the first dictation: only speech that started before the second")
check(order_o.placed() == [s25], "after the second dictation: the rest")

order_o.opened(30.0)
s31 = sys_u(31.0)
order_o.defer(s31)
check(order_o.cancelled() == [s31], "a cancelled capture releases what it held back")
order_o.opened(40.0)
s41 = sys_u(41.0)
order_o.defer(s41)
check(order_o.drain() == [s41], "stop releases everything still deferred")

print("== Worker + writer: Both-mode conversation ==")
eng = FakeEngine()
convo = [
    utt(eng, AUDIO_SOURCE_SYSTEM, 0.0, 3.0, "Hello this is the remote speaker talking now."),
    utt(eng, AUDIO_SOURCE_MIC, 3.5, 2.5, "Hi there this is the local person."),
    utt(eng, AUDIO_SOURCE_SYSTEM, 30.0, 4.0, "And here is more remote speech."),
    # speaker echo of the line above, overlapping it in time -> dropped
    utt(eng, AUDIO_SOURCE_MIC, 30.3, 4.0, "And here is more remote speech."),
    utt(eng, AUDIO_SOURCE_MIC, 36.0, 3.0, "Yes I agree completely with that."),
    utt(eng, AUDIO_SOURCE_MIC, 39.5, 1.5, "And one more thing."),  # <2 s gap: same paragraph
    utt(eng, AUDIO_SOURCE_MIC, 45.0, 3.0, "Now some more local talk after a pause."),
    utt(eng, AUDIO_SOURCE_SYSTEM, 60.0, 3.0, "Remote is back um talking again."),
    utt(eng, AUDIO_SOURCE_SYSTEM, 90.0, 4.0, "The quick brown fox jumps over the lazy dog today."),
    # fuzzy echo (box/fox) segment dropped, the genuine reply in the same utterance kept
    utt(eng, AUDIO_SOURCE_MIC, 90.4, 8.0,
        "The quick brown box jumps over the lazy dog today. Should I restart it now or wait?",
        [{"start": 0.5, "end": 4.0, "text": "The quick brown box jumps over the lazy dog today."},
         {"start": 5.6, "end": 7.6, "text": "Should I restart it now or wait?"}]),
    # same words as the 30 s remote line, but nowhere near it in time -> kept
    utt(eng, AUDIO_SOURCE_MIC, 200.0, 3.0, "And here is more remote speech."),
]
results = run_utterances(eng, convo)
check(all(flag is False for flag in eng.vad_flags),
      f"utterances transcribed with Whisper's vad_filter off ({set(eng.vad_flags)})")
check(len(results) == 10, f"10 results: one per utterance, echo-only one dropped ({len(results)})")
mic_texts = [r.text for r in results if r.segments[0]["source"] == AUDIO_SOURCE_MIC]
check("And here is more remote speech." in mic_texts and mic_texts.count("And here is more remote speech.") == 1,
      "overlapping mic echo dropped; non-overlapping mic speech with the same words kept")
echo_utt = [r for r in results if r.window_start == 90.4]
check(len(echo_utt) == 1 and [s["text"] for s in echo_utt[0].segments] == ["Should I restart it now or wait?"],
      "fuzzy echo segment dropped, dissimilar reply in the same utterance kept")
check([r.window_start for r in results][:3] == [0.0, 3.5, 30.0], "window_start = utterance wall start")
check(all(len({s["source"] for s in r.segments}) == 1 for r in results), "each result is single-source")

writer = MarkdownWriter(OUT, title="Test Both")
for r in results:
    writer.append(r)
writer.finalize(total_duration=205)
writer.post_process()
content = writer.file_path.read_text(encoding="utf-8")
print("---- transcript ----")
print(content)
print("--------------------")
check(content.count("**Remote:**") == 3, f"3 Remote labels ({content.count('**Remote:**')})")
check(content.count("**Local:**") == 3, f"3 Local labels ({content.count('**Local:**')})")
check("**Remote:** Hello" in content, "first label at top")
check(re.findall(r"\*\*(Remote|Local):\*\*", content) == ["Remote", "Local"] * 3,
      "labels alternate on every source switch")
check("]:**" not in content, "no [m:ss] timestamps in labels")
check("with that. And one more thing." in content, "same-source utterances <2 s apart share a paragraph")
check("\n\nNow some more local talk" in content,
      "same-source >=2 s gap gets a paragraph break without a new label")
check("\n\nThe quick brown fox" in content, "paragraph gap measured on wall-clock utterance times")
check(" um " not in content, "post-process still strips fillers")
check("Recording duration: 3m 25s" in content, "footer duration present")
check("No speech was captured" not in content, "no empty-session note for real session")

print("== Echo guard: time overlap with ±1 s tolerance ==")
eng_e = FakeEngine()
line = "Testing the tolerance window right now."
res_e = run_utterances(eng_e, [
    utt(eng_e, AUDIO_SOURCE_SYSTEM, 300.0, 2.0, line),
    utt(eng_e, AUDIO_SOURCE_MIC, 302.8, 2.0, line),   # starts 0.8 s after -> within tolerance
    utt(eng_e, AUDIO_SOURCE_MIC, 303.5, 2.0, line),   # starts 1.5 s after -> kept
    utt(eng_e, AUDIO_SOURCE_MIC, 300.5, 1.0, "Yes exactly."),  # short reply never dropped
])
starts_e = [r.window_start for r in res_e]
check(starts_e == [300.0, 303.5, 300.5],
      f"echo within ±1 s dropped; later repeat and short reply kept ({starts_e})")

print("== Echo guard: off in headset mode, toggled live ==")
eng_h = FakeEngine()
worker_h = TranscriptionWorker(eng_h)
worker_h.start()
q_h = queue.Queue()
sess_h = worker_h.open_session(q_h, echo_guard=False)  # session started on a headset
sess_h.submit_utterance(utt(eng_h, AUDIO_SOURCE_SYSTEM, 400.0, 3.0, line))
sess_h.submit_utterance(utt(eng_h, AUDIO_SOURCE_MIC, 400.3, 3.0, line))  # overlapping, same words
sess_h.close(timeout=10)
res_h = drain(q_h)
check([r.source for r in res_h] == [AUDIO_SOURCE_SYSTEM, AUDIO_SOURCE_MIC],
      f"headset: overlapping similar mic text kept ({[r.source for r in res_h]})")

q_h2 = queue.Queue()
sess_h2 = worker_h.open_session(q_h2, echo_guard=False)
sess_h2.set_echo_guard(True)  # headset unplugged mid-session -> speakers
sess_h2.submit_utterance(utt(eng_h, AUDIO_SOURCE_SYSTEM, 500.0, 3.0, line))
sess_h2.submit_utterance(utt(eng_h, AUDIO_SOURCE_MIC, 500.3, 3.0, line))
sess_h2.set_echo_guard(False)  # headset plugged back in
sess_h2.submit_utterance(utt(eng_h, AUDIO_SOURCE_SYSTEM, 510.0, 3.0, line))
sess_h2.submit_utterance(utt(eng_h, AUDIO_SOURCE_MIC, 510.3, 3.0, line))
sess_h2.close(timeout=10)
res_h2 = [(r.source, r.window_start) for r in drain(q_h2)]
# The setting in force when an utterance is submitted applies to it (its
# audio was captured on that output), even if it changes before the job runs.
check(res_h2 == [(AUDIO_SOURCE_SYSTEM, 500.0), (AUDIO_SOURCE_SYSTEM, 510.0), (AUDIO_SOURCE_MIC, 510.3)],
      f"toggling mid-session: echo dropped on speakers, kept on headset ({res_h2})")
worker_h.stop()
worker_h.join(timeout=5)

print("== Worker: a dictated utterance uses the push-to-talk text ==")


def dictated_utt(start, seconds, text):
    """A session utterance for a push-to-talk capture already transcribed as *text*.

    Its audio is never registered with the FakeEngine, so transcribing it
    again would raise (and drop the result).
    """
    dictation = Dictation(audio=new_arr(seconds), started=0.0, ended=seconds, text=text)
    return Utterance(AUDIO_SOURCE_MIC, start, dictation.audio, dictation=dictation)


eng_d = FakeEngine()
said = "Please send the report by Friday."
res_d = run_utterances(eng_d, [
    utt(eng_d, AUDIO_SOURCE_SYSTEM, 10.0, 3.0, said),   # remote says the same words, same time
    dictated_utt(10.2, 3.0, said),
    dictated_utt(20.0, 1.0, None),                      # dictation failed / was empty
])
check(len(eng_d.vad_flags) == 1, f"only the system utterance hit the engine ({len(eng_d.vad_flags)})")
dict_res = [r for r in res_d if r.dictated]
check(len(dict_res) == 1, f"one dictated result; a failed dictation writes nothing ({len(dict_res)})")
if dict_res:
    d = dict_res[0]
    check(d.text == said and d.window_start == 10.2, "dictated text placed at the dictation's wall start")
    check(d.segments == [{"start": 0.0, "end": 3.0, "text": said, "source": AUDIO_SOURCE_MIC}],
          f"one Local segment spanning the dictation, never dropped as echo ({d.segments})")
check(not any(r.dictated for r in res_d if r.segments[0]["source"] == AUDIO_SOURCE_SYSTEM),
      "session utterances are not marked dictated")

print("== Writer: single source -> one label ==")
eng2 = FakeEngine()
results2 = run_utterances(eng2, [
    utt(eng2, AUDIO_SOURCE_SYSTEM, 0.0, 2.0, "Only remote speech here."),
    utt(eng2, AUDIO_SOURCE_SYSTEM, 30.0, 2.5, "Continuing without switching."),
])
writer2 = MarkdownWriter(OUT, title="Test Single")
for r in results2:
    writer2.append(r)
writer2.finalize(total_duration=61)
writer2.post_process()
content2 = writer2.file_path.read_text(encoding="utf-8")
check(content2.count("**Remote:**") == 1, f"exactly one label ({content2.count('**Remote:**')})")
check(content2.count("**Local:**") == 0, "no Local label")

print("== Writer: *(dictated)* marker, labels and paragraphs around it ==")


def result(source, start, end, text, dictated=False):
    return TranscriptionResult(
        text=text, segments=[{"start": 0.0, "end": end - start, "text": text, "source": source}],
        language="en", language_probability=1.0, chunk_index=0, window_start=start, dictated=dictated,
    )


writer_d = MarkdownWriter(OUT, title="Test Dictated")
for r in [
    result(AUDIO_SOURCE_SYSTEM, 0.0, 3.0, "Can you send me the numbers?"),
    result(AUDIO_SOURCE_MIC, 3.2, 4.5, "Sure, one moment."),
    result(AUDIO_SOURCE_MIC, 4.8, 8.0, "Here are the numbers for March.", dictated=True),
    result(AUDIO_SOURCE_MIC, 8.3, 9.5, "Did that come through?"),       # <2 s after: still its own paragraph
    result(AUDIO_SOURCE_SYSTEM, 10.0, 12.0, "Got it, thanks."),
    result(AUDIO_SOURCE_MIC, 12.5, 15.0, "Thanks for the call.", dictated=True),  # label, then marker
    result(AUDIO_SOURCE_MIC, 15.2, 17.0, "Follow up next week.", dictated=True),
]:
    writer_d.append(r)
writer_d.finalize(total_duration=17)
writer_d.post_process()
content_d = writer_d.file_path.read_text(encoding="utf-8")
body_d = content_d.split("\n\n", 1)[1].split("\n\n---")[0]
print("---- transcript ----")
print(content_d)
print("--------------------")
check(body_d == (
    "**Remote:** Can you send me the numbers?\n\n"
    "**Local:** Sure, one moment.\n\n"
    "*(dictated)* Here are the numbers for March.\n\n"
    "Did that come through?\n\n"
    "**Remote:** Got it, thanks.\n\n"
    "**Local:** *(dictated)* Thanks for the call.\n\n"
    "*(dictated)* Follow up next week."
), "dictations are Local paragraphs marked *(dictated)*; labels intact after post-processing")

print("== Writer: empty session ==")
writer3 = MarkdownWriter(OUT, title="Test Empty")
writer3.finalize(total_duration=3566)
writer3.post_process()
content3 = writer3.file_path.read_text(encoding="utf-8")
check("No speech was captured during this session." in content3, "empty-session note present")
check(not writer3.body_written, "body_written False for empty session")

print("== Worker: results go only to the submitting session ==")
eng5 = FakeEngine()
a0 = eng5.register(new_arr(), "Session A speech.", [{"start": 0.0, "end": 1.0, "text": "Session A speech."}])
b0 = eng5.register(new_arr(), "Session B speech.", [{"start": 0.0, "end": 1.0, "text": "Session B speech."}])
worker5 = TranscriptionWorker(eng5)
worker5.start()
qa, qb = queue.Queue(), queue.Queue()
sess_a, sess_b = worker5.open_session(qa), worker5.open_session(qb)
sess_a.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 0.0, a0))
sess_b.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 0.0, b0))
check(sess_a.close(timeout=5) and sess_b.close(timeout=5), "both sessions drained")
texts_a, texts_b = [r.text for r in drain(qa)], [r.text for r in drain(qb)]
check(texts_a == ["Session A speech."], f"session A got only its result ({texts_a})")
check(texts_b == ["Session B speech."], f"session B got only its result ({texts_b})")
r_flags = eng5.transcribe(a0)
check(r_flags.is_partial is False and r_flags.dictated is False,
      "TranscriptionResult flags default to False")

print("== Worker: close() waits for in-flight work, worker survives ==")


class GatedEngine(FakeEngine):
    """FakeEngine whose transcribe() blocks until the gate is opened."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()
        self.entered = threading.Event()

    def transcribe(self, audio, chunk_index=0, vad_filter=None, beam_size=None):
        self.entered.set()
        self.gate.wait(timeout=10)
        return super().transcribe(audio, chunk_index, vad_filter)


eng6 = GatedEngine()
g0 = eng6.register(new_arr(), "Slow utterance.", [{"start": 0.0, "end": 1.0, "text": "Slow utterance."}])
g1 = eng6.register(new_arr(), "Next session.", [{"start": 0.0, "end": 1.0, "text": "Next session."}])
worker6 = TranscriptionWorker(eng6)
worker6.start()
q6 = queue.Queue()
sess6 = worker6.open_session(q6)
sess6.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 0.0, g0))
check(eng6.entered.wait(timeout=5), "window job is in flight")
check(sess6.close(timeout=0.2) is False, "close() times out while work is still in flight")
closed = []
closer = threading.Thread(target=lambda: closed.append(sess6.close(timeout=10)))
closer.start()
time.sleep(0.2)
check(not closed, "close() is still waiting on the in-flight job")
eng6.gate.set()
closer.join(timeout=5)
check(closed == [True], f"close() returns True once drained ({closed})")
check([r.text for r in drain(q6)] == ["Slow utterance."], "in-flight result delivered before close returned")
check(worker6.is_alive(), "worker keeps running after session close")
sess6.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 30.0, g1))
check(drain(q6) == [], "closed session no longer accepts utterances")
q6b = queue.Queue()
sess6b = worker6.open_session(q6b)
sess6b.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 0.0, g1))
check(sess6b.close(timeout=5), "later session drained")
check([r.text for r in drain(q6b)] == ["Next session."], "worker serves a later session")
worker6.stop()
worker6.join(timeout=5)
check(not worker6.is_alive(), "stop() ends the worker thread")
check(eng6.loaded is False, "stop() unloads the engine")

print("== Worker: higher-priority jobs run first ==")


class OrderEngine(FakeEngine):
    def __init__(self, order):
        super().__init__()
        self.order = order

    def transcribe(self, audio, chunk_index=0, vad_filter=None, beam_size=None):
        self.order.append(f"final{chunk_index}")
        return super().transcribe(audio, chunk_index, vad_filter)


class BlockingJob:
    priority = PRIORITY_FINAL

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def run(self, engine):
        self.started.set()
        self.release.wait(timeout=10)


class PttJob:
    priority = PRIORITY_PTT

    def __init__(self, order):
        self.order = order
        self.done = threading.Event()

    def run(self, engine):
        self.order.append("ptt")
        self.done.set()


order = []
eng7 = OrderEngine(order)
p0 = eng7.register(new_arr(), "First final.", [{"start": 0.0, "end": 1.0, "text": "First final."}])
p1 = eng7.register(new_arr(), "Second final.", [{"start": 0.0, "end": 1.0, "text": "Second final."}])
worker7 = TranscriptionWorker(eng7)
worker7.start()
blocker = BlockingJob()
worker7.submit(blocker)
check(blocker.started.wait(timeout=5), "worker held on a blocking job")
sess7 = worker7.open_session(queue.Queue())
sess7.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 0.0, p0))
sess7.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 30.0, p1))
ptt = PttJob(order)
worker7.submit(ptt)
blocker.release.set()
check(sess7.close(timeout=5) and ptt.done.wait(timeout=5), "all queued jobs ran")
check(order == ["ptt", "final0", "final1"],
      f"PTT ran before queued finals; finals stayed FIFO ({order})")
worker7.stop()
worker7.join(timeout=5)

print("== Worker: load failure, then reload ==")


class BrokenEngine(FakeEngine):
    def load(self):
        raise RuntimeError("no model for you")


loaded_calls, failures = [], []
broken = BrokenEngine()
worker8 = TranscriptionWorker(
    broken,
    on_loaded=lambda: loaded_calls.append(True),
    on_load_failed=failures.append,
)
worker8.start()
q8 = queue.Queue()
sess8 = worker8.open_session(q8)
x0 = broken.register(new_arr(), "Lost.", [{"start": 0.0, "end": 1.0, "text": "Lost."}])
sess8.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 0.0, x0))
check(sess8.close(timeout=5), "jobs are dropped (not stuck) while no engine is loaded")
check(len(failures) == 1 and isinstance(failures[0], RuntimeError),
      f"on_load_failed called with the exception ({failures})")
check(not loaded_calls, "on_loaded not called on failure")
check(worker8.is_alive() and not worker8.loaded, "worker survives a failed load, not loaded")
check(drain(q8) == [], "dropped job produced no result")

good = FakeEngine()
y0 = good.register(new_arr(), "Back in business.", [{"start": 0.0, "end": 1.0, "text": "Back in business."}])
worker8.reload(good)
deadline = time.monotonic() + 5
while not worker8.loaded and time.monotonic() < deadline:
    time.sleep(0.01)
check(worker8.loaded and worker8.engine is good, "reload() swapped in the new engine")
check(loaded_calls == [True], f"on_loaded fired after reload ({loaded_calls})")
q8b = queue.Queue()
sess8b = worker8.open_session(q8b)
sess8b.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 0.0, y0))
check(sess8b.close(timeout=5), "session on the reloaded engine drained")
check([r.text for r in drain(q8b)] == ["Back in business."], "reloaded engine transcribes")

other = FakeEngine()
worker8.reload(other)
deadline = time.monotonic() + 5
while not (worker8.engine is other and worker8.loaded) and time.monotonic() < deadline:
    time.sleep(0.01)
check(good.loaded is False and other.loaded, "reload unloads the old engine and loads the new one")
worker8.stop()
worker8.join(timeout=5)

print("== Silent-capture watchdog (_SilenceMonitor) ==")
mon = _SilenceMonitor(alert_s=60, repeat_s=120)
mon.start(1000.0)
check(mon.should_alert(1030.0) is False, "no alert before 60s of silence")
check(mon.should_alert(1060.0) is True, "alert fires at 60s of silence")
check(mon.should_alert(1090.0) is False, "no re-alert before the repeat interval")
check(mon.should_alert(1180.0) is True, "re-alert after the 120s repeat interval")
mon.note_audio(1200.0)
check(mon.should_alert(1230.0) is False, "audio re-arms the monitor (quiet <60s)")
check(mon.should_alert(1260.0) is True, "alert fires 60s after audio stops again")

mon2 = _SilenceMonitor(alert_s=60, repeat_s=120)
mon2.start(0.0)
alerted = False
for t in range(0, 600, 10):  # non-silent audio every 10s
    mon2.note_audio(float(t))
    if mon2.should_alert(float(t)):
        alerted = True
check(not alerted, "healthy capture (audio every 10s) never alerts")

class _FakeMicStream:
    def __init__(self, fail_counter):
        self._fail = fail_counter  # shared [n]; each start() consumes one failure
        self.started = self.stopped = self.closed = False

    def start(self):
        if self._fail[0] > 0:
            self._fail[0] -= 1
            raise RuntimeError("Error starting stream: Unanticipated host error [PaErrorCode -9999]")
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class _FakeSD:
    def __init__(self, fail_starts):
        self._fail = [fail_starts]
        self.reinit_count = 0
        self.streams = []

    def InputStream(self, **kwargs):
        s = _FakeMicStream(self._fail)
        self.streams.append(s)
        return s

    def _terminate(self):
        pass

    def _initialize(self):
        self.reinit_count += 1


print("== MicService: subscribe / fan-out / pre-roll ==")


class _FakeCallbackStream(_FakeMicStream):
    """A fake sounddevice stream whose callback the test drives by hand."""

    def __init__(self, fail_counter, callback):
        super().__init__(fail_counter)
        self.callback = callback

    def feed(self, samples):
        """Deliver one block of 16 kHz mono float32 audio, as PortAudio would."""
        block = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
        self.callback(block, len(block), None, None)


class _FakeCallbackSD(_FakeSD):
    def __init__(self, fail_starts=0):
        super().__init__(fail_starts)
        self.devices_opened = []

    def InputStream(self, **kwargs):
        s = _FakeCallbackStream(self._fail, kwargs["callback"])
        self.devices_opened.append(kwargs.get("device"))
        self.streams.append(s)
        return s


def _make_mic(sd, name=""):
    # resolve_device maps a configured name to (index, 16 kHz) without hardware
    mic = MicService(
        device_name=name,
        sd_module=sd,
        resolve_device=lambda nm: (len(nm), 16000),
        retry_delay_s=0.0,
    )
    check(mic.start().result(timeout=5), "mic service opened")
    return mic


sdm = _FakeCallbackSD()
mic = _make_mic(sdm)
got_a, got_b = [], []
sub_a = mic.subscribe(got_a.append)
sdm.streams[-1].feed(np.full(512, 0.1))
sub_b = mic.subscribe(got_b.append)
sdm.streams[-1].feed(np.full(512, 0.2))
check(len(got_a) == 2 and len(got_b) == 1,
      f"each subscriber gets every frame after subscribing ({len(got_a)}, {len(got_b)})")
check(np.allclose(got_b[0], 0.2), "late subscriber did not get earlier frames")
mic.unsubscribe(sub_a)
sdm.streams[-1].feed(np.full(512, 0.3))
check(len(got_a) == 2 and len(got_b) == 2, "detached subscriber stops receiving")

# Pre-roll: 0.5 s ring buffer of the most recent audio
for _ in range(40):  # 40 x 512 = 1.28 s of audio, 0.4 everywhere
    sdm.streams[-1].feed(np.full(512, 0.4))
got_c = []
mic.subscribe(got_c.append, include_preroll=True)
preroll = np.concatenate(got_c) if got_c else np.empty(0)
check(len(preroll) == 8000, f"pre-roll delivers the last 0.5 s ({len(preroll)} samples)")
check(np.allclose(preroll, 0.4), "pre-roll is the most recent audio")
sdm.streams[-1].feed(np.full(512, 0.5))
check(len(got_c) >= 2 and np.allclose(got_c[-1], 0.5), "pre-roll subscriber then gets live frames")

# reopen: new device, same subscribers, no re-subscribe
before = len(got_b)
check(mic.reopen("Headset (Poly)").result(timeout=5), "reopen succeeded")
check(len(sdm.streams) == 2 and sdm.streams[0].closed, "old stream closed on reopen")
check(sdm.devices_opened[-1] == len("Headset (Poly)"), "reopen resolved the new device name")
sdm.streams[-1].feed(np.full(512, 0.6))
check(len(got_b) == before + 1, "existing subscriber keeps receiving after reopen")
mic.stop()
check(sdm.streams[-1].closed, "stop closes the stream")

print("== MicService: reopen mid-session reads as alive ==")
import threading as _th

_gate = _th.Event()
_in_resolve = _th.Event()


def _slow_resolve(nm):
    if nm == "Slow headset":  # the swap target blocks until the test releases it
        _in_resolve.set()
        _gate.wait(timeout=5)
    return (len(nm), 16000)


sd_swap = _FakeCallbackSD()
mic_swap = MicService(sd_module=sd_swap, resolve_device=_slow_resolve, retry_delay_s=0.0)
check(mic_swap.start().result(timeout=5), "swap mic opened")
fut_swap = mic_swap.reopen("Slow headset")
_in_resolve.wait(timeout=5)
check(mic_swap.is_active(), "is_active stays True while reopen is swapping devices")
_gate.set()
check(fut_swap.result(timeout=5) and mic_swap.is_active(), "active again after the swap")

sd_swap_fail = _FakeCallbackSD()
mic_swap2 = MicService(sd_module=sd_swap_fail, resolve_device=lambda nm: (0, 16000), retry_delay_s=0.0)
check(mic_swap2.start().result(timeout=5), "second swap mic opened")
sd_swap_fail._fail[0] = 999  # every start after this fails
check(mic_swap2.reopen("Gone").result(timeout=5) is False, "reopen to a dead device fails")
check(not mic_swap2.is_active(), "failed reopen reads as inactive (so sessions fail loudly)")
mic_swap.stop()
mic_swap2.stop()

print("== MicService: stale-device self-heal ==")
sd_heal = _FakeCallbackSD(fail_starts=2)  # first two starts fail with -9999
mic2 = _make_mic(sd_heal)
check(sd_heal.reinit_count == 2, f"audio backend re-initialized between retries ({sd_heal.reinit_count})")
check(len(sd_heal.streams) == 3, f"open+start retried 3 times ({len(sd_heal.streams)})")
check(sd_heal.streams[0].closed and sd_heal.streams[1].closed, "failed streams closed, not leaked")
mic2.stop()

sd_dead = _FakeCallbackSD(fail_starts=999)  # never recovers
mic3 = MicService(sd_module=sd_dead, resolve_device=lambda nm: (0, 16000), retry_delay_s=0.0)
check(mic3.start().result(timeout=5) is False, "gives up after all attempts exhausted")
check(len(sd_dead.streams) == MIC_OPEN_ATTEMPTS, f"tried exactly the attempt limit ({len(sd_dead.streams)})")
check(not mic3.is_active(), "service reports inactive after failed open")
mic3.stop()

print("== MicService: pre-roll reset on reopen, restart after stop ==")
sd_pr = _FakeCallbackSD()
mic4 = _make_mic(sd_pr)
sd_pr.streams[-1].feed(np.full(8000, 0.7))
check(mic4.reopen().result(timeout=5), "reopen of the current device succeeded")
got_pr = []
mic4.subscribe(got_pr.append, include_preroll=True)
check(got_pr == [], "pre-roll is not spliced across streams after reopen")
mic4.stop()
check(mic4.start().result(timeout=5), "service can be restarted after stop()")
check(len(sd_pr.streams) == 3 and not sd_pr.streams[-1].closed, "restart opened a fresh stream")
mic4.stop()
check(mic4.ensure_open().exception(timeout=1) is not None, "commands after stop() fail fast")

print("== MicService: recorder segments a mic session ==")
import hearsay.audio.recorder as rec_mod  # noqa: E402


def _wait_subscribed(mic, deadline_s=5):
    deadline = time.monotonic() + deadline_s
    while not mic._subscribers and time.monotonic() < deadline:
        time.sleep(0.02)


def _wait_for(pred, deadline_s=5):
    deadline = time.monotonic() + deadline_s
    while not pred() and time.monotonic() < deadline:
        time.sleep(0.02)
    return pred()


sd_rec = _FakeCallbackSD()
mic5 = _make_mic(sd_rec)
emitted, fatal = [], []
rec = rec_mod.AudioRecorder(
    on_utterance=emitted.append, source=AUDIO_SOURCE_MIC, mic_service=mic5,
    on_fatal=fatal.append, speech_prob_factory=lambda: energy_prob,
)
rec.start()
_wait_subscribed(mic5)
check(len(mic5._subscribers) == 1, "recorder subscribed to the mic service")
sd_rec.streams[-1].feed(np.full(16000, 0.1))  # 1 s of speech...
sd_rec.streams[-1].feed(np.zeros(16000))      # ...then 1 s of pause
check(_wait_for(lambda: len(emitted) == 1),
      f"utterance emitted after the pause, while still recording ({len(emitted)})")
sd_rec.streams[-1].feed(np.full(24000, 0.1))  # 1.5 s of speech, no pause before stop
t0 = time.perf_counter()
rec.stop()
rec.join(timeout=5)
check(not rec.is_alive() and time.perf_counter() - t0 < 1.0, "recorder stops in under 1 s")
check(not mic5._subscribers, "recorder unsubscribed on stop")
check(len(emitted) == 2 and all(u.source == AUDIO_SOURCE_MIC for u in emitted)
      and len(emitted[1].audio) >= 24000,
      f"in-progress utterance flushed on stop ({[round(u.duration, 2) for u in emitted]})")
check(all(u.final for u in emitted), "Mic-only session emits no partials")
check(not fatal, "no fatal error on a user stop")
check(mic5.is_active(), "mic stream stays open after the session ends")

print("== Recorder: push-to-talk gates the mic and places the dictation ==")


class _Player:
    """Feeds a fake mic in real time (deadline-paced, so no drift builds up)."""

    BLOCK_S = 0.05

    def __init__(self, stream):
        self.stream = stream
        self.next_t = time.monotonic()

    def play(self, seconds, amp):
        for _ in range(int(round(seconds / self.BLOCK_S))):
            self.next_t += self.BLOCK_S
            delay = self.next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.stream.feed(np.full(int(self.BLOCK_S * 16000), amp))


got_p = []
rec_p = rec_mod.AudioRecorder(
    on_utterance=got_p.append, source=AUDIO_SOURCE_MIC, mic_service=mic5,
    on_fatal=fatal.append, speech_prob_factory=lambda: energy_prob,
)
rec_p.start()
_wait_subscribed(mic5)
player = _Player(sd_rec.streams[-1])
player.play(0.8, 0.1)                 # ordinary speech...
player.play(0.8, 0.0)                 # ...ended by a pause
player.play(0.8, 0.1)                 # speech running into the press
press = time.monotonic()
started_p = press - 0.3               # the dictation's pre-roll reaches back 0.3 s
rec_p.begin_dictation(started_p)
player.play(1.0, 0.1)                 # dictated speech: must not become a Local utterance
player.play(0.3, 0.0)
released = time.monotonic()
dictation_p = Dictation(audio=np.zeros(int((released - started_p) * 16000), np.float32),
                        started=started_p, ended=released, text="Dictated.")
rec_p.end_dictation(released, dictation_p)
player.play(0.8, 0.1)                 # ordinary speech again
player.play(0.8, 0.0)
check(_wait_for(lambda: len(got_p) == 4), f"4 utterances forwarded ({len(got_p)})")
rec_p.stop()
rec_p.join(timeout=5)
if len(got_p) == 4:
    first, head, dict_u, after = got_p
    check([u.dictated for u in got_p] == [False, False, True, False],
          "order: speech, pre-press speech, dictation, speech after release")
    check(dict_u.dictation is dictation_p and dict_u.audio is dictation_p.audio
          and dict_u.source == AUDIO_SOURCE_MIC, "dictated utterance carries the dictation as Local")
    check(abs(head.wall_end - dict_u.wall_start) < 0.1,
          f"speech before the pre-roll is kept up to where the dictation starts "
          f"({head.wall_end:.2f} vs {dict_u.wall_start:.2f})")
    check(after.wall_start >= dict_u.wall_end - 0.1,
          f"ordinary speech resumes after the release ({after.wall_start:.2f} >= {dict_u.wall_end:.2f})")

print("== Recorder: silent-capture warning fed by per-block RMS ==")
saved = rec_mod.SILENCE_ALERT_S, rec_mod.SILENCE_REALERT_S
rec_mod.SILENCE_ALERT_S, rec_mod.SILENCE_REALERT_S = 0.4, 60
try:
    alerts = []
    rec3 = rec_mod.AudioRecorder(
        on_utterance=emitted.append, source=AUDIO_SOURCE_MIC, mic_service=mic5,
        on_fatal=fatal.append, on_no_audio=lambda: alerts.append(time.monotonic()),
        speech_prob_factory=lambda: energy_prob,
    )
    rec3.start()
    _wait_subscribed(mic5)
    for _ in range(10):  # a live-but-silent device: blocks arrive, all below the floor
        sd_rec.streams[-1].feed(np.zeros(1600))
        time.sleep(0.1)
    check(len(alerts) == 1, f"silent capture alerts once ({len(alerts)})")
    alerts.clear()
    for _ in range(10):  # audible audio keeps re-arming the watchdog
        sd_rec.streams[-1].feed(np.full(1600, 0.01))
        time.sleep(0.1)
    check(alerts == [], "audible blocks keep the warning quiet")
    rec3.stop()
    rec3.join(timeout=5)
finally:
    rec_mod.SILENCE_ALERT_S, rec_mod.SILENCE_REALERT_S = saved

print("== Recorder: a mic that dies mid-session (headset unplugged) is reopened ==")
_saved_grace = rec_mod.DEAD_STREAM_GRACE_S
rec_mod.DEAD_STREAM_GRACE_S = 0.5
try:
    sd_un = _FakeCallbackSD()
    mic_un = _make_mic(sd_un, name="Headset Microphone")
    emitted_un, fatal_un, lost_un = [], [], []
    rec_un = rec_mod.AudioRecorder(
        on_utterance=emitted_un.append, source=AUDIO_SOURCE_MIC, mic_service=mic_un,
        on_fatal=fatal_un.append, on_source_lost=lost_un.append,
        speech_prob_factory=lambda: energy_prob,
    )
    rec_un.start()
    _wait_subscribed(mic_un)
    reinit_before = sd_un.reinit_count
    sd_un.streams[-1].active = False  # the headset was unplugged
    check(_wait_for(lambda: len(sd_un.streams) == 2),
          f"the recorder reopens the dead mic stream ({len(sd_un.streams)} streams)")
    check(sd_un.reinit_count > reinit_before, "the reopen refreshes the device list first")
    time.sleep(1.0)  # well past the grace period
    check(rec_un.is_alive() and fatal_un == [] and lost_un == [],
          f"a Mic-only session survives the unplug, no lost-source alarm ({fatal_un}, {lost_un})")
    sd_un.streams[-1].feed(np.full(16000, 0.1))
    sd_un.streams[-1].feed(np.zeros(16000))
    check(_wait_for(lambda: len(emitted_un) == 1),
          f"speech on the reopened mic is transcribed ({len(emitted_un)})")
    rec_un.stop()
    rec_un.join(timeout=5)
    mic_un.stop()

    rec2 = rec_mod.AudioRecorder(
        on_utterance=emitted.append, source=AUDIO_SOURCE_MIC, mic_service=mic5,
        on_fatal=fatal.append, speech_prob_factory=lambda: energy_prob,
    )
    rec2.start()
    _wait_subscribed(mic5)
    sd_rec._fail[0] = 10_000  # the device is gone for good: every reopen fails
    sd_rec.streams[-1].active = False
    rec2.join(timeout=5)
    check(not rec2.is_alive() and len(fatal) == 1,
          f"a mic that can't be reopened -> on_fatal after the grace period ({fatal})")
    mic5.stop()
finally:
    rec_mod.DEAD_STREAM_GRACE_S = _saved_grace

print("== Push-to-talk: PttStateMachine ==")


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def _ptt_machine():
    events, clock = [], FakeClock()
    sm = PttStateMachine(
        on_start=lambda: events.append("start"),
        on_cancel=lambda: events.append("cancel"),
        on_submit=lambda: events.append("submit"),
        clock=clock,
    )
    return sm, events, clock


sm, ev, clk = _ptt_machine()
sm.key_down(True)
clk.t += 0.2
sm.key_up(True)
check(ev == ["start", "cancel"], f"tap < 0.3 s is cancelled, not submitted ({ev})")
check(sm.state == PttStateMachine.IDLE, "back to idle after a tap")

sm, ev, clk = _ptt_machine()
sm.key_down(True)
clk.t += 0.5
sm.key_down(True)  # auto-repeat of the held key
sm.key_down(True)
clk.t += 1.0
sm.key_up(True)
check(ev == ["start", "submit"], f"normal hold submits once; auto-repeat ignored ({ev})")

sm, ev, clk = _ptt_machine()
sm.key_down(True)
clk.t += 0.5
sm.key_down(False)  # e.g. 'c' of Ctrl+C
sm.key_up(False)
clk.t += 1.0
sm.key_down(True)   # repeat while cancelled: still ignored
sm.key_up(True)
check(ev == ["start", "cancel"], f"other key while held cancels; release does not submit ({ev})")
check(sm.state == PttStateMachine.IDLE, "idle again after the cancelled hold's release")
sm.key_down(True)
clk.t += 0.4
sm.key_up(True)
check(ev == ["start", "cancel", "start", "submit"], f"next hold after a cancel works ({ev})")

sm, ev, clk = _ptt_machine()
sm.key_down(False)
sm.key_up(False)
sm.key_up(True)  # stray release with nothing held
check(ev == [], f"other keys and stray releases do nothing while idle ({ev})")

print("== Hotkeys: binding parse, validation, display ==")
from hearsay.dictation.hotkeys import (  # noqa: E402
    DEFAULT_BINDINGS,
    HotkeyBindings,
    display_binding,
    validate_bindings,
)

check(DEFAULT_BINDINGS == HotkeyBindings("ctrl_r", "<ctrl>+<alt>+h", "<ctrl>+<alt>+l"),
      "defaults are Right Ctrl, Ctrl+Alt+H, Ctrl+Alt+L")
check(validate_bindings(DEFAULT_BINDINGS) is None, "the defaults are valid")
check(display_binding("ctrl_r") == "Right Ctrl", "PTT key displays as 'Right Ctrl'")
check(display_binding("<ctrl>+<alt>+h") == "Ctrl+Alt+H", "combo displays as 'Ctrl+Alt+H'")
check(display_binding("<shift>+<ctrl>+<f5>") == "Ctrl+Shift+F5", "modifiers display in a fixed order")
check(validate_bindings(HotkeyBindings("f8", "<ctrl>+<alt>+<f9>", "<ctrl>+<shift>+1")) is None,
      "F-key PTT, F-key combo and Ctrl+Shift+digit are valid")
for _bad, _why in [
    (HotkeyBindings("a", "<ctrl>+<alt>+h", "<ctrl>+<alt>+l"), "a letter as PTT key"),
    (HotkeyBindings("space", "<ctrl>+<alt>+h", "<ctrl>+<alt>+l"), "Space as PTT key"),
    (HotkeyBindings("", "<ctrl>+<alt>+h", "<ctrl>+<alt>+l"), "empty PTT key"),
    (HotkeyBindings("ctrl_r", "h", "<ctrl>+<alt>+l"), "a combo with no modifier"),
    (HotkeyBindings("ctrl_r", "<shift>+h", "<ctrl>+<alt>+l"), "Shift alone (would type a capital)"),
    (HotkeyBindings("ctrl_r", "<alt>+<f4>", "<ctrl>+<alt>+l"), "Alt+F4 (would also close the app)"),
    (HotkeyBindings("ctrl_r", "<ctrl>+c", "<ctrl>+<alt>+l"), "Ctrl+C (the app would copy too)"),
    (HotkeyBindings("ctrl_r", "<alt>+<tab>", "<ctrl>+<alt>+l"), "Alt+Tab"),
    (HotkeyBindings("ctrl_r", "<ctrl>+<shift>+<esc>", "<ctrl>+<alt>+l"), "Ctrl+Shift+Esc"),
    (HotkeyBindings("ctrl_r", "<cmd>+<alt>+h", "<ctrl>+<alt>+l"), "a Windows-key combo"),
    (HotkeyBindings("ctrl_r", "<ctrl>+<alt>+<delete>", "<ctrl>+<alt>+l"), "Ctrl+Alt+Del"),
    (HotkeyBindings("ctrl_r", "<ctrl>+<alt>", "<ctrl>+<alt>+l"), "modifiers only"),
    (HotkeyBindings("ctrl_r", "<ctrl>+<alt>+<bogus>", "<ctrl>+<alt>+l"), "an unknown key name"),
    (HotkeyBindings("ctrl_r", "<ctrl>+<alt>+h", "<alt>+<ctrl>+H"), "session and window the same"),
    (HotkeyBindings("f8", "<ctrl>+<alt>+<f8>", "<ctrl>+<alt>+l"), "PTT key reused in a combo"),
]:
    _msg = validate_bindings(_bad)
    check(isinstance(_msg, str) and _msg, f"rejected with a message: {_why} ({_msg!r})")

print("== Hotkeys: key router (virtual-key codes in, PTT / combos / capture out) ==")
from hearsay.dictation.hotkeys import KeyRouter  # noqa: E402

LCTRL, RCTRL, LALT, RALT, LSHIFT, RSHIFT = 0xA2, 0xA3, 0xA4, 0xA5, 0xA0, 0xA1
K_C, K_H, K_J, K_L, ESC, F8 = 0x43, 0x48, 0x4A, 0x4C, 0x1B, 0x77


class _Keys:
    """Fake keyboard: router + event log; tracks physical key state for is_down."""

    def __init__(self, bindings=DEFAULT_BINDINGS, resync=False):
        self.events = []
        self.physical = set()
        self.router = KeyRouter(
            self, on_toggle_session=lambda: self.events.append("session"),
            on_toggle_window=lambda: self.events.append("window"),
            on_toggle_live_typing=lambda: self.events.append("live typing"),
            bindings=bindings, is_down=(self.physical.__contains__ if resync else None),
        )

    def key_down(self, is_ptt):  # DictationController stand-in
        self.events.append(("down", is_ptt))

    def key_up(self, is_ptt):
        self.events.append(("up", is_ptt))

    def down(self, *vks):
        for vk in vks:
            self.router.key_down(vk)  # the hook runs before the async state updates
            self.physical.add(vk)

    def up(self, *vks):
        for vk in vks:
            self.router.key_up(vk)
            self.physical.discard(vk)

    def take(self):
        ev, self.events = self.events, []
        return ev


kb = _Keys()
kb.down(RCTRL, RCTRL, RCTRL)  # auto-repeat
kb.down(K_C)
kb.up(K_C, RCTRL)
check(kb.take() == [("down", True), ("down", False), ("up", False), ("up", True)],
      "PTT key forwarded once per press; other keys forwarded as non-PTT")

kb.down(LCTRL, LALT, K_H, K_H, K_H)
check(kb.take().count("session") == 1, "Ctrl+Alt+H fires once per press, not on auto-repeat")
kb.up(K_H)
kb.down(K_H)
check("session" in kb.take(), "releasing and pressing H again fires again")
kb.up(K_H)
kb.down(K_L)
kb.up(K_L, LALT, LCTRL)
check([e for e in kb.take() if isinstance(e, str)] == ["window"], "Ctrl+Alt+L toggles the window")

kb.down(LCTRL, LALT, LSHIFT, K_H)
kb.up(K_H, LSHIFT, LALT, LCTRL)
check("session" not in kb.take(), "Ctrl+Alt+Shift+H does not match Ctrl+Alt+H (exact modifiers)")

kb.down(LCTRL, RALT, K_H)  # AltGr arrives as a fake Left Ctrl + Right Alt
kb.up(K_H, RALT, LCTRL)
check("session" not in kb.take(), "AltGr+H is not Ctrl+Alt+H")

kb.down(RCTRL, LALT, K_H)
ev = kb.take()
check(ev == [("down", True), ("down", False), ("down", False), "session"],
      f"Right Ctrl+Alt+H fires the combo and cancels the dictation it started ({ev})")
kb.up(K_H, LALT, RCTRL)
kb.take()

kb.router.set_bindings(HotkeyBindings("f8", "<ctrl>+<alt>+h", "<ctrl>+<alt>+l"))
kb.down(RCTRL)
kb.up(RCTRL)
kb.down(F8)
kb.up(F8)
check(kb.take() == [("down", False), ("up", False), ("down", True), ("up", True)],
      "a new PTT key takes effect at once; the old one is an ordinary key")
kb.down(F8)
kb.router.set_bindings(DEFAULT_BINDINGS)
kb.up(F8)
check(kb.take() == [("down", True), ("up", True)], "the key that started a hold ends it after a rebind")

kb = _Keys(resync=True)
kb.down(LCTRL, LALT)
kb.physical.clear()  # their key-ups were lost (Win+L, secure desktop)
kb.down(K_H)
check("session" not in kb.take(), "lost modifier key-ups are resynced: plain H fires nothing")
kb.up(K_H)
kb.take()
kb.down(RCTRL)
kb.physical.clear()  # PTT key-up lost too
kb.down(RCTRL)
check(kb.take() == [("down", True), ("up", True), ("down", True)],
      "a PTT press after a lost key-up ends the old hold and starts a new one")

kb = _Keys()
got = []
kb.down(RCTRL)
kb.router.begin_capture("combo", got.append)
kb.down(LCTRL, LALT)
kb.up(LALT, LCTRL)  # modifiers alone don't end a combo capture
kb.down(LCTRL, LALT, K_H)
check(got == ["<ctrl>+<alt>+h"], f"combo capture returns the pressed combination ({got})")
check(kb.take() == [("down", True), ("down", False)],
      "capture cancels a dictation in progress and neither feeds PTT nor fires combos")
kb.down(K_H)  # auto-repeat after the capture ended
kb.up(K_H, LALT, LCTRL, RCTRL)
check(kb.take() == [("up", False), ("up", False), ("up", False), ("up", True)],
      "keys held through the end of a capture are not replayed as presses")
got.clear()
kb.router.begin_capture("key", got.append)
kb.down(RSHIFT)
check(got == ["shift_r"], f"key capture returns the first key pressed ({got})")
kb.up(RSHIFT)
got.clear()
kb.router.begin_capture("key", got.append)
kb.down(ESC)
kb.up(ESC)
kb.router.begin_capture("combo", got.append)
kb.router.cancel_capture()
check(got == [None, None], f"Esc and cancel_capture end a capture with None ({got})")
kb.take()
kb.down(LCTRL, LALT, K_H)
check("session" in kb.take(), "hotkeys work again after a capture")

print("== Push-to-talk: paste format and clipboard swap ==")
check(format_paste_text("  Hello there. \n") == "Hello there. ",
      "pasted text is stripped + exactly one trailing space")
check(format_paste_text("") == "" and format_paste_text("  \n ") == "" and format_paste_text(None) == "",
      "empty / whitespace-only text pastes nothing")


class FakeClipboard:
    def __init__(self, text):
        self.text = text
        self.log = []

    def get_text(self):
        return self.text

    def set_text(self, text):
        self.log.append(("set", text))
        self.text = text
        return True

    def clear(self):
        self.log.append(("clear",))
        self.text = None
        return True


cb = FakeClipboard("copied before")
sent = []
paster = Paster(clipboard=cb, send_paste=lambda: sent.append(cb.text),
                sleep=lambda s: sent.append(("sleep", s)))
check(paster.paste("  dictated words ") is True, "paste() reports a paste")
check(sent[0] == "dictated words ", f"Ctrl+V sent while the clipboard held the dictation ({sent})")
check(sent[1] == ("sleep", 0.2), f"waits ~200 ms before restoring ({sent})")
check(cb.text == "copied before", "previous clipboard text restored")

cb2 = FakeClipboard("keep me")
sent2 = []
paster2 = Paster(clipboard=cb2, send_paste=lambda: sent2.append(1), sleep=lambda s: None)
check(paster2.paste("   ") is False and sent2 == [] and cb2.log == [],
      "empty text: no paste, clipboard untouched")

cb3 = FakeClipboard(None)  # clipboard held no text (e.g. an image)
Paster(clipboard=cb3, send_paste=lambda: None, sleep=lambda s: None).paste("hi")
check(cb3.text is None and cb3.log[-1] == ("clear",), "no previous text: dictation removed afterwards")

cb4 = FakeClipboard("old")
Paster(clipboard=cb4, send_paste=lambda: None,
       sleep=lambda s: setattr(cb4, "text", "user copied this")).paste("hi")
check(cb4.text == "user copied this", "a clipboard change during the delay is not overwritten")

print("== Worker: push-to-talk before queued finals and partials ==")


class DictEngine(FakeEngine):
    """Records the order of transcribe calls and the VAD override used."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def transcribe(self, audio, chunk_index=0, vad_filter=None, beam_size=None):
        text, _ = self.responses[id(audio)]
        self.calls.append((text, vad_filter))
        self.beams = getattr(self, "beams", []) + [(text, beam_size)]
        return super().transcribe(audio, chunk_index)


class PartialJob:
    priority = PRIORITY_PARTIAL

    def __init__(self, order):
        self.order = order
        self.done = threading.Event()

    def run(self, engine):
        self.order.append("partial")
        self.done.set()


eng9 = DictEngine()
f0 = eng9.register(new_arr(), "Final zero.", [{"start": 0.0, "end": 1.0, "text": "Final zero."}])
f1 = eng9.register(new_arr(), "Final one.", [{"start": 0.0, "end": 1.0, "text": "Final one."}])
d0 = eng9.register(new_arr(), "  Dictated text. ", [{"start": 0.0, "end": 1.0, "text": "Dictated text."}])
worker9 = TranscriptionWorker(eng9)
worker9.start()
blocker9 = BlockingJob()
worker9.submit(blocker9)
check(blocker9.started.wait(timeout=5), "worker held on a blocking job")
order9 = []
partial9 = PartialJob(order9)
worker9.submit(partial9)
sess9 = worker9.open_session(queue.Queue())
sess9.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 0.0, f0))
sess9.submit_utterance(Utterance(AUDIO_SOURCE_SYSTEM, 30.0, f1))
dictated, dict_done = [], threading.Event()


def _dict_done(text):
    dictated.append(text)
    order9.append("ptt")
    dict_done.set()


worker9.submit(DictationJob(d0, _dict_done))  # queued last, runs first
blocker9.release.set()
check(sess9.close(timeout=5) and dict_done.wait(timeout=5) and partial9.done.wait(timeout=5),
      "all queued jobs ran")
check([c[0] for c in eng9.calls] == ["  Dictated text. ", "Final zero.", "Final one."],
      f"dictation transcribed before queued finals ({[c[0] for c in eng9.calls]})")
check(order9 == ["ptt", "partial"], f"dictation ran before the queued partial ({order9})")
check(eng9.calls[0][1] is True and eng9.calls[1][1] is False,
      f"dictation runs with vad_filter on; session utterances with it off ({eng9.calls})")
check(dictated == ["Dictated text."], f"dictation result is the stripped text ({dictated})")
worker9.stop()
worker9.join(timeout=5)

print("== Worker: partials wait behind finals, latest-only per source ==")


def part(engine, source, start, seconds, text):
    u = utt(engine, source, start, seconds, text)
    u.final = False
    return u


def held_session(engine):
    """A worker held on a blocking job, plus a fresh session and its queue."""
    worker = TranscriptionWorker(engine)
    worker.start()
    blocker = BlockingJob()
    worker.submit(blocker)
    check(blocker.started.wait(timeout=5), "worker held on a blocking job")
    q = queue.Queue()
    return worker, blocker, worker.open_session(q), q


eng10 = DictEngine()
worker10, blocker10, sess10, q10 = held_session(eng10)
sess10.submit_utterance(part(eng10, AUDIO_SOURCE_MIC, 5.0, 1.0, "Mic partial one"))
sess10.submit_utterance(part(eng10, AUDIO_SOURCE_MIC, 5.0, 2.0, "Mic partial two"))
sess10.submit_utterance(utt(eng10, AUDIO_SOURCE_SYSTEM, 0.0, 3.0, "System final."))
blocker10.release.set()
res10 = [q10.get(timeout=5), q10.get(timeout=5)]
check(sess10.close(timeout=5), "session drained")
check([c[0] for c in eng10.calls] == ["System final.", "Mic partial two"],
      f"the queued final ran first; only the latest mic partial ran ({[c[0] for c in eng10.calls]})")
check([(r.text, r.is_partial, r.source) for r in res10]
      == [("System final.", False, AUDIO_SOURCE_SYSTEM), ("Mic partial two", True, AUDIO_SOURCE_MIC)],
      f"final then partial result, each tagged with its source "
      f"({[(r.text, r.is_partial, r.source) for r in res10]})")
check(dict(eng10.beams) == {"System final.": None, "Mic partial two": 1},
      f"finals use the configured beam; partials decode greedily ({eng10.beams})")
check(res10[-1].window_start == 5.0 and res10[-1].segments[0]["source"] == AUDIO_SOURCE_MIC,
      "partial result carries its wall start and source-tagged segments")
worker10.stop()
worker10.join(timeout=5)

print("== Worker: a partial superseded by its source's final is dropped ==")
eng11 = DictEngine()
worker11, blocker11, sess11, q11 = held_session(eng11)
sess11.submit_utterance(part(eng11, AUDIO_SOURCE_SYSTEM, 0.0, 1.0, "Stale partial"))
sess11.submit_utterance(utt(eng11, AUDIO_SOURCE_SYSTEM, 0.0, 2.0, "Final text."))
blocker11.release.set()
sess11.submit_utterance(part(eng11, AUDIO_SOURCE_SYSTEM, 3.0, 1.0, "Next partial"))
check(q11.get(timeout=5).text == "Final text.", "final delivered")
check(q11.get(timeout=5).text == "Next partial", "a partial submitted after the final still runs")
check(sess11.close(timeout=5), "session drained")
check([c[0] for c in eng11.calls] == ["Final text.", "Next partial"],
      f"stale partial never transcribed ({[c[0] for c in eng11.calls]})")

print("== Worker: partials still queued when the session closes are skipped ==")
eng13 = DictEngine()
worker13, blocker13, sess13, q13 = held_session(eng13)
sess13.submit_utterance(part(eng13, AUDIO_SOURCE_SYSTEM, 0.0, 1.0, "Late partial"))
check(sess13.close(timeout=0.05) is False, "close() waits on the queued partial job")
blocker13.release.set()
check(sess13.close(timeout=5) and eng13.calls == [] and drain(q13) == [],
      f"closing skips a queued partial ({eng13.calls})")
worker13.stop()
worker13.join(timeout=5)
worker11.stop()
worker11.join(timeout=5)

print("== Worker: an empty final clears its source's shown partial ==")
eng12 = DictEngine()
worker12 = TranscriptionWorker(eng12)
worker12.start()
q12 = queue.Queue()
sess12 = worker12.open_session(q12)
sess12.submit_utterance(part(eng12, AUDIO_SOURCE_MIC, 1.0, 1.0, "Echo partial"))
first12 = q12.get(timeout=5)
check(first12.is_partial and first12.text == "Echo partial", "partial shown first")
sess12.submit_utterance(utt(eng12, AUDIO_SOURCE_MIC, 1.0, 2.0, "", segments=[]))
sess12.submit_utterance(utt(eng12, AUDIO_SOURCE_SYSTEM, 9.0, 1.0, "", segments=[]))
check(sess12.close(timeout=5), "session drained")
res12 = drain(q12)
check([(r.text, r.is_partial, r.source) for r in res12] == [("", True, AUDIO_SOURCE_MIC)],
      f"empty mic final clears the mic partial; empty system final with no partial "
      f"shown emits nothing ({[(r.text, r.is_partial, r.source) for r in res12]})")
worker12.stop()
worker12.join(timeout=5)

print("== Live view: paragraphs like the transcript, greyed text inline ==")
from hearsay.output.live_layout import LiveLayout  # noqa: E402


def fin(source, start, pieces, dictated=False):
    """A final result; pieces are (offset_start, offset_end, text) within it."""
    return TranscriptionResult(
        text=" ".join(t for _, _, t in pieces),
        segments=[{"start": a, "end": b, "text": t, "source": source} for a, b, t in pieces],
        language="en", language_probability=1.0, chunk_index=0,
        window_start=start, dictated=dictated, source=source,
    )


def grey(source, start, text):
    r = fin(source, start, [(0.0, 1.0, text)] if text else [])
    r.is_partial = True
    r.text = text
    return r


R, L = AUDIO_SOURCE_SYSTEM, AUDIO_SOURCE_MIC
lay = LiveLayout()
check(lay.final(fin(R, 12.0, [(0.0, 3.5, "In the previous exercise,"), (3.5, 7.0, "we saw"),
                              (7.0, 13.0, "a lot of steps.")]))
      == "[0:12] [Remote] In the previous exercise, we saw a lot of steps.",
      "Whisper's pieces of one utterance flow into one paragraph under one timestamp")
check(lay.final(fin(R, 25.5, [(0.0, 3.0, "The main thing")])) == " The main thing",
      "the same speaker after a short pause continues the paragraph")
check(lay.partial(grey(R, 29.0, "are those permission")) == " are those permission",
      "greyed text continues inline at the end of the speaker's paragraph")
check(lay.partial(grey(L, 30.0, "well I")) == " are those permission\n\n[0:30] [Local] well I",
      "the other side's greyed text opens its own paragraph below")
check(lay.partial(grey(R, 29.0, "are those permission requests"))
      == " are those permission requests\n\n[0:30] [Local] well I",
      "a newer partial replaces its source's greyed text in place")
check(lay.final(fin(R, 29.0, [(0.0, 4.0, "are those permission requests,")]))
      == " are those permission requests,",
      "the final lands where its greyed text was")
check(lay.greyed() == "\n\n[0:30] [Local] well I", "only the other side's greyed text remains")
check(lay.final(fin(L, 30.0, [(0.0, 1.5, "Well, I think so.")]))
      == "\n\n[0:30] [Local] Well, I think so." and lay.greyed() == "",
      "a speaker switch starts a new timestamped paragraph; its greyed text is gone")
check(lay.final(fin(L, 40.0, [(0.0, 1.0, "Later.")])) == "\n\n[0:40] [Local] Later.",
      "a 2 s+ pause starts a new timestamped paragraph")
check(lay.partial(grey(L, 45.0, "after a pause")) == "\n\n[0:45] [Local] after a pause",
      "greyed text after a 2 s+ pause opens a new paragraph too")
check(lay.partial(grey(L, 45.0, "")) == "", "an empty partial clears that source's greyed text")
check(lay.final(fin(L, 41.2, [(0.0, 1.0, "Noted.")], dictated=True))
      == "\n\n[0:41] [Local] (dictated) Noted.",
      "a dictation is its own paragraph, marked (dictated)")
check(lay.final(fin(L, 42.5, [(0.0, 1.0, "Next.")])) == "\n\n[0:42] [Local] Next.",
      "speech after a dictation starts a new paragraph")
lay2 = LiveLayout()
check(lay2.partial(grey(R, 3.0, "hello")) == "[0:03] [Remote] hello",
      "first greyed text of a session needs no blank line before it")

print("== Writer: partials never reach the markdown file ==")
w_p = MarkdownWriter(OUT, title="Partials")
w_p.append(TranscriptionResult(
    text="Greyed words", segments=[{"start": 0.0, "end": 1.0, "text": "Greyed words",
                                    "source": AUDIO_SOURCE_SYSTEM}],
    language="en", language_probability=0.9, chunk_index=0, is_partial=True,
    source=AUDIO_SOURCE_SYSTEM))
w_p.append(result(AUDIO_SOURCE_SYSTEM, 0.0, 1.0, "Final words."))
w_p.finalize()
md_p = w_p.file_path.read_text(encoding="utf-8")
check("Greyed words" not in md_p and "Final words." in md_p,
      "partial text absent, final text written")

dropped_texts = []
DictationJob(new_arr(), dropped_texts.append).dropped()
check(dropped_texts == [None], "a dropped dictation job reports None (indicator clears)")

print("== MicService: release mic when idle ==")
sd_idle = _FakeCallbackSD()
mic_idle = MicService(sd_module=sd_idle, resolve_device=lambda nm: (0, 16000),
                      retry_delay_s=0.0, release_when_idle=True)
check(mic_idle.start().result(timeout=5) is False and not sd_idle.streams,
      "release-when-idle: nothing opens at start")
check(mic_idle.acquire().result(timeout=5) and mic_idle.is_active(), "acquire() opens the mic")
check(mic_idle.acquire().result(timeout=5) and len(sd_idle.streams) == 1,
      "second user shares the open stream")
mic_idle.release().result(timeout=5)
check(mic_idle.is_active(), "mic stays open while a user remains")
mic_idle.release().result(timeout=5)
check(not mic_idle.is_active() and sd_idle.streams[0].closed, "last release closes the mic")
check(mic_idle.reopen("Other mic").result(timeout=5) and len(sd_idle.streams) == 1,
      "device change while idle does not open the mic")
check(mic_idle.set_release_when_idle(False).result(timeout=5) and mic_idle.is_active(),
      "turning the setting off opens the mic")
mic_idle.acquire().result(timeout=5)
mic_idle.release().result(timeout=5)
check(mic_idle.is_active(), "setting off: release keeps the mic open")
check(mic_idle.set_release_when_idle(True).result(timeout=5) is False and not mic_idle.is_active(),
      "turning the setting on closes an idle mic")
mic_idle.stop()

print("== Push-to-talk: DictationController capture ==")
sd_ptt = _FakeCallbackSD()
mic_ptt = _make_mic(sd_ptt)
for _ in range(20):  # 20 x 512 samples of 0.3 before the key goes down
    sd_ptt.streams[-1].feed(np.full(512, 0.3))
jobs, states, texts = [], [], []
allowed = [True]
clk = FakeClock()
ctl = DictationController(
    mic_ptt,
    submit_job=jobs.append,
    can_start=lambda: allowed[0],
    on_state=states.append,
    on_text=texts.append,
    clock=clk,
)
ctl.key_down(True)
check(states[-1] == PTT_RECORDING, f"indicator: recording while held ({states})")
sd_ptt.streams[-1].feed(np.full(8000, 0.9))  # 0.5 s spoken while held
clk.t += 0.6
ctl.key_up(True)
check(not mic_ptt._subscribers, "capture unsubscribed on release")
check(len(jobs) == 1 and isinstance(jobs[0], DictationJob), "release submits one dictation job")
audio = jobs[0]._audio
check(len(audio) == 16000 and np.allclose(audio[:8000], 0.3) and np.allclose(audio[8000:], 0.9),
      f"job audio = 0.5 s pre-roll + held audio ({len(audio)} samples)")
check(states[-1] == PTT_TRANSCRIBING, f"indicator: transcribing until text arrives ({states})")
eng_ptt = DictEngine()
eng_ptt.responses[id(audio)] = (" Hello world. ", [])
jobs[0].run(eng_ptt)
check(texts == ["Hello world."] and states[-1] == PTT_IDLE,
      f"text delivered, indicator idle ({texts}, {states[-1]})")

eng_empty = DictEngine()
ctl.key_down(True)
sd_ptt.streams[-1].feed(np.full(8000, 0.0))
clk.t += 1.0
ctl.key_up(True)
eng_empty.responses[id(jobs[-1]._audio)] = ("", [])
jobs[-1].run(eng_empty)
check(texts == ["Hello world."] and states[-1] == PTT_IDLE, "empty transcription delivers no text")

n_jobs = len(jobs)
ctl.key_down(True)
clk.t += 0.1
ctl.key_up(True)
check(len(jobs) == n_jobs and states[-1] == PTT_IDLE and not mic_ptt._subscribers,
      "short tap: no job, capture released")
ctl.key_down(True)
clk.t += 1.0
ctl.key_down(False)  # Ctrl+C
ctl.key_up(True)
check(len(jobs) == n_jobs and states[-1] == PTT_IDLE, "other key while held: no job")

allowed[0] = False  # e.g. a session is running
n_states = len(states)
ctl.key_down(True)
clk.t += 1.0
ctl.key_up(True)
check(len(jobs) == n_jobs and len(states) == n_states and not mic_ptt._subscribers,
      "press while unavailable does nothing")
mic_ptt.stop()

sd_ptt2 = _FakeCallbackSD()
mic_ptt2 = MicService(sd_module=sd_ptt2, resolve_device=lambda nm: (0, 16000),
                      retry_delay_s=0.0, release_when_idle=True)
mic_ptt2.start().result(timeout=5)
jobs2 = []
ctl2 = DictationController(mic_ptt2, submit_job=jobs2.append, can_start=lambda: True,
                           on_state=lambda s: None, on_text=lambda t: None, clock=clk)
ctl2.key_down(True)
mic_ptt2.ensure_open().result(timeout=5)  # barrier: queued behind the press's acquire()
check(mic_ptt2.is_active(), "release-when-idle: push-to-talk press opens the mic")
sd_ptt2.streams[-1].feed(np.full(8000, 0.5))
clk.t += 1.0
ctl2.key_up(True)
deadline = time.monotonic() + 5
while mic_ptt2.is_active() and time.monotonic() < deadline:
    time.sleep(0.01)
check(not mic_ptt2.is_active(), "release-when-idle: mic closed again after the dictation")
check(len(jobs2) == 1 and len(jobs2[0]._audio) == 8000, "captured audio after the mic opened")
mic_ptt2.stop()

print("== Push-to-talk: capture callbacks place a dictation in time ==")
sd_cb = _FakeCallbackSD()
mic_cb = _make_mic(sd_cb)
sd_cb.streams[-1].feed(np.full(16000, 0.2))  # 1 s of history: a full 0.5 s pre-roll
events_cb, jobs_cb, texts_cb = [], [], []
clk_cb = FakeClock()
ctl_cb = DictationController(
    mic_cb,
    submit_job=lambda job: (jobs_cb.append(job), events_cb.append(("job",))),
    can_start=lambda: True,
    on_state=lambda s: None,
    on_text=lambda t: texts_cb.append((t, events_cb[-1][1].text if events_cb[-1][0] == "end" else "?")),
    on_capture_start=lambda started: events_cb.append(("start", started)),
    on_capture_end=lambda dictation: events_cb.append(("end", dictation)),
    clock=clk_cb,
)
ctl_cb.key_down(True)  # pressed at t=100.0
check(events_cb == [("start", 99.5)],
      f"capture start reports the first pre-roll sample's time ({events_cb})")
sd_cb.streams[-1].feed(np.full(16000, 0.9))
clk_cb.t += 1.0
ctl_cb.key_up(True)
check([e[0] for e in events_cb] == ["start", "job", "end"],
      f"the dictation job is queued before capture end is reported ({[e[0] for e in events_cb]})")
dict_cb = events_cb[-1][1]
check(isinstance(dict_cb, Dictation) and dict_cb.started == 99.5 and dict_cb.ended == 101.0
      and dict_cb.audio is jobs_cb[0]._audio and dict_cb.text is None,
      f"capture end carries the dictation: its audio, start, release time; no text yet ({dict_cb})")
eng_cb = DictEngine()
eng_cb.responses[id(dict_cb.audio)] = (" Ship it. ", [])
jobs_cb[0].run(eng_cb)
check(dict_cb.text == "Ship it." and texts_cb == [("Ship it.", "Ship it.")],
      f"the job sets the dictation's text before on_text runs ({dict_cb.text!r}, {texts_cb})")

events_cb.clear()
ctl_cb.key_down(True)
clk_cb.t += 0.1
ctl_cb.key_up(True)  # stray tap
ctl_cb.key_down(True)
clk_cb.t += 1.0
ctl_cb.key_down(False)  # Ctrl+C while held
ctl_cb.key_up(True)
check([e[0] for e in events_cb] == ["start", "end", "start", "end"]
      and events_cb[1][1] is None and events_cb[3][1] is None and len(jobs_cb) == 1,
      f"tap and cancel end the capture with no dictation ({events_cb})")
mic_cb.stop()

print("== Device name matching (match_device_by_name) ==")
def _dev(name):
    return AudioDevice(index=0, name=name, channels=1, sample_rate=48000, is_loopback=False)
_devs = [_dev("Microphone (HD Pro Webcam C920)"), _dev("Headset (Poly)"), _dev("Stereo Mix")]
check(match_device_by_name("", _devs) is None, "empty name -> None (fall back to default)")
check(match_device_by_name("Nonexistent Mic", _devs) is None, "no match -> None")
check(match_device_by_name("Headset (Poly)", _devs).name == "Headset (Poly)", "exact match")
check(match_device_by_name("Stereo", _devs).name == "Stereo Mix", "prefix match (stored name shorter)")
check(
    match_device_by_name("Microphone (HD Pro Webcam C920) 2- ", _devs) is not None,
    "tolerant match survives library-to-library name drift",
)

print("== Endpoints: headset vs speakers classification ==")
from hearsay.audio.endpoints import (
    HEADSET,
    SPEAKERS,
    OutputEndpoint,
    classify_output,
    plan_route,
)

# Windows EndpointFormFactor values: Speakers=1, Headphones=3, Headset=5, HDMI display=9
check(classify_output(5, "USB") == (HEADSET, False), "a USB headset is a headset, not Bluetooth")
check(classify_output(3, "HDAUDIO") == (HEADSET, False), "wired headphones count as a headset")
check(classify_output(5, "BTHHFENUM") == (HEADSET, True), "a hands-free Bluetooth headset is Bluetooth")
check(classify_output(3, "BTHENUM") == (HEADSET, True), "Bluetooth headphones are Bluetooth")
check(classify_output(1, "INTELAUDIO") == (SPEAKERS, False), "laptop speakers are speakers")
check(classify_output(9, "HDAUDIO") == (SPEAKERS, False), "a monitor's HDMI audio counts as speakers")
check(classify_output(1, "BTHENUM") == (SPEAKERS, False),
      "a Bluetooth speaker is speakers (Bluetooth only matters for a headset mic)")
check(classify_output(None, None) == (SPEAKERS, False), "unknown form factor falls back to speakers")

print("== Endpoints: route planning (mic, echo guard, badge) ==")
_jabra = OutputEndpoint(kind=HEADSET, name="Headset Earphone (Jabra)",
                        mic_name="Headset Microphone (Jabra)")
_r = plan_route(_jabra, configured_mic="Microphone Array (Realtek)")
check(_r.mic_name == "Headset Microphone (Jabra)", "headset: its own mic overrides the configured mic")
check(_r.echo_guard is False, "headset: echo guard off")
check("🎧" in _r.badge, "headset badge")
_r = plan_route(OutputEndpoint(kind=HEADSET, name="Headphones"), configured_mic="Microphone Array")
check(_r.mic_name == "Microphone Array" and _r.echo_guard is False,
      "headphones without a mic: configured mic, echo guard still off (no speaker bleed)")
_r = plan_route(OutputEndpoint(kind=SPEAKERS, name="Speakers"), configured_mic="Microphone Array")
check(_r.mic_name == "Microphone Array" and _r.echo_guard is True and "🔊" in _r.badge,
      "speakers: configured mic, echo guard on, speakers badge")
_r = plan_route(OutputEndpoint(), configured_mic="")
check(_r.mic_name == "" and _r.echo_guard is True,
      "detection fallback (default endpoint) behaves as speakers with the default mic")

print("== Endpoints: a configured mic that isn't plugged in ==")
_spk = OutputEndpoint(kind=SPEAKERS, name="Speakers (Realtek)",
                      mics=("Microphone Array (Realtek)",), default_mic="Microphone Array (Realtek)")
_r = plan_route(_spk, configured_mic="Headset Microphone (Jabra)")
check(_r.mic_name == "" and _r.mic_label == "Microphone Array (Realtek)",
      f"configured headset mic unplugged -> default mic, shown by its real name ({_r.mic_name!r}, {_r.mic_label!r})")
_r = plan_route(_spk, configured_mic="Microphone Array")
check(_r.mic_name == "Microphone Array" and _r.mic_label == "Microphone Array",
      "a present configured mic is used (tolerant name match)")
_r = plan_route(_spk, configured_mic="")
check(_r.mic_name == "" and _r.mic_label == "Microphone Array (Realtek)",
      "no configured mic: the default mic, shown by its real name")
_r = plan_route(OutputEndpoint(kind=SPEAKERS, name="Speakers"), configured_mic="Headset Microphone (Jabra)")
check(_r.mic_name == "Headset Microphone (Jabra)",
      "mic list unknown (detection failed): trust the configured mic")
_r = plan_route(OutputEndpoint(kind=SPEAKERS, mics=("Microphone Array",)), configured_mic="Gone Mic")
check(_r.mic_name == "" and _r.mic_label == "system default",
      "default mic name unknown: labelled 'system default'")
_r = plan_route(OutputEndpoint(kind=HEADSET, name="Jabra", mic_name="Headset Microphone (Jabra)",
                               mics=("Headset Microphone (Jabra)",)), configured_mic="Gone Mic")
check(_r.mic_name == _r.mic_label == "Headset Microphone (Jabra)", "headset: its own mic, by name")

print("== EndpointWatcher: initial detection, debounced changes, failure fallback ==")
from hearsay.audio.endpoints import EndpointWatcher

_speakers = OutputEndpoint(kind=SPEAKERS, name="Speakers", endpoint_id="spk")
_headset = OutputEndpoint(kind=HEADSET, name="Jabra", mic_name="Jabra Mic", endpoint_id="jab")
_detections = [_headset]
_detect_calls = []


def _fake_detect():
    _detect_calls.append(1)
    current = _detections[-1]
    if isinstance(current, Exception):
        raise current
    return current


_changes = []
_changed = threading.Event()


def _on_change(ep):
    _changes.append(ep)
    _changed.set()


_watcher = EndpointWatcher(_fake_detect, _on_change, debounce_s=0.05, register=None)
check(_watcher.start() == _headset, "start() returns the initial detection")
check(_changes == [], "the initial detection is returned, not reported as a change")

_detections.append(_speakers)
for _ in range(5):  # Windows fires one notification per role: a burst
    _watcher.notify()
check(_changed.wait(2.0) and _changes == [_speakers], f"a change is reported once ({_changes})")
time.sleep(0.2)
check(len(_detect_calls) == 2, f"a burst of notifications re-detects once ({len(_detect_calls)})")

_changed.clear()
_watcher.notify()  # e.g. a communications-role change: same output
time.sleep(0.2)
check(_changes == [_speakers], "a notification without a real change is not reported")

_detections.append(RuntimeError("COM exploded"))
_watcher.notify()
time.sleep(0.2)
check(_changes == [_speakers], "failed detection on an already-speakers output reports nothing")
_detections.append(_headset)
_watcher.notify()
check(_changed.wait(2.0) and _changes[-1] == _headset, "watcher survives a failed detection")
_changed.clear()
_detections.append(RuntimeError("COM exploded again"))
_watcher.notify()
check(_changed.wait(2.0) and _changes[-1] == OutputEndpoint(),
      "failed detection while on a headset falls back to speakers behaviour")
_watcher.stop()
check(not _watcher.is_alive(), "stop() ends the watcher thread")

_bad = EndpointWatcher(lambda: (_ for _ in ()).throw(OSError("no COM")), _on_change,
                       debounce_s=0.05, register=None)
check(_bad.start() == OutputEndpoint(), "initial detection failure -> speakers fallback, no crash")
_bad.stop()


_late = []
_late_evt = threading.Event()


def _slow_detect():
    time.sleep(0.3)
    return _headset


_slow = EndpointWatcher(_slow_detect, lambda ep: (_late.append(ep), _late_evt.set()),
                        debounce_s=0.05, register=None, start_timeout_s=0.05)
check(_slow.start() == OutputEndpoint(), "slow initial detection: start() gives up, assumes speakers")
check(_late_evt.wait(2.0) and _late == [_headset],
      f"the late initial detection is reported as a change, not lost ({_late})")
_slow.stop()


def _broken_register(notify):
    raise OSError("RegisterEndpointNotificationCallback failed")


_nolisten = EndpointWatcher(lambda: _headset, _on_change, debounce_s=0.05, register=_broken_register)
check(_nolisten.start() == _headset, "a failed notification registration still detects at startup")
_nolisten.stop()

print("== Config: beam_size (backward-compatible load) ==")
import json as _json
from hearsay.config import ConfigManager
from hearsay.constants import DEFAULT_BEAM_SIZE
from hearsay.transcription.engine import TranscriptionEngine

_cfg_path = OUT / "config_legacy.json"
_cfg_path.write_text(_json.dumps({"setup_complete": True, "model_name": "small.en"}), encoding="utf-8")
_cm = ConfigManager(path=_cfg_path)
check(_cm.config.setup_complete and _cm.config.model_name == "small.en", "legacy config fields load")
check(_cm.config.beam_size == DEFAULT_BEAM_SIZE, "config without beam_size gets the default")
_cm.config.beam_size = 1
_cm.save()
check(ConfigManager(path=_cfg_path).config.beam_size == 1, "beam_size round-trips through save/load")
for _bad in (0, -3, "5", True, None):
    _cfg_path.write_text(_json.dumps({"beam_size": _bad}), encoding="utf-8")
    check(ConfigManager(path=_cfg_path).config.beam_size == DEFAULT_BEAM_SIZE,
          f"invalid beam_size {_bad!r} falls back to the default")

print("== Config: hotkey bindings ==")
_cfg_path.write_text(_json.dumps({"setup_complete": True}), encoding="utf-8")
_cm = ConfigManager(path=_cfg_path)
check(_cm.bindings() == DEFAULT_BINDINGS, "a config without hotkey fields gets the defaults")
_cm.config.ptt_key, _cm.config.hotkey_toggle_session = "f8", "<ctrl>+<shift>+s"
_cm.save()
_saved = _json.loads(_cfg_path.read_text(encoding="utf-8"))
check((_saved["ptt_key"], _saved["hotkey_toggle_session"], _saved["hotkey_toggle_window"])
      == ("f8", "<ctrl>+<shift>+s", "<ctrl>+<alt>+l"), f"config stores the three fields ({_saved})")
check(ConfigManager(path=_cfg_path).bindings()
      == HotkeyBindings("f8", "<ctrl>+<shift>+s", "<ctrl>+<alt>+l"), "bindings round-trip")
for _bad in ({"ptt_key": "a"}, {"hotkey_toggle_window": "<ctrl>+<alt>+h"}, {"ptt_key": 5}):
    _cfg_path.write_text(_json.dumps(_bad), encoding="utf-8")
    check(ConfigManager(path=_cfg_path).bindings() == DEFAULT_BINDINGS,
          f"invalid hotkeys {_bad} fall back to the defaults")

print("== Engine: beam_size / condition_on_previous_text passthrough ==")
class _FakeWhisperModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        info = type("Info", (), {"language": "en", "language_probability": 1.0})()
        return iter([]), info

_eng = TranscriptionEngine(beam_size=3)
_eng._model = _FakeWhisperModel()
_eng.transcribe(np.zeros(16000, dtype=np.float32))
check(_eng._model.calls[-1]["beam_size"] == 3, "engine passes its beam_size to faster-whisper")
check(_eng._model.calls[-1]["condition_on_previous_text"] is False,
      "engine disables condition_on_previous_text")
_eng.beam_size = 1  # what Settings does to a running engine
_eng.transcribe(np.zeros(16000, dtype=np.float32))
check(_eng._model.calls[-1]["beam_size"] == 1, "changed beam_size applies to the next job without reload")
_eng.beam_size = 5
_eng.transcribe(np.zeros(16000, dtype=np.float32), beam_size=1)
check(_eng._model.calls[-1]["beam_size"] == 1, "a per-call beam_size overrides the engine's")
check(TranscriptionEngine().beam_size == DEFAULT_BEAM_SIZE, "engine default beam_size is DEFAULT_BEAM_SIZE")

print("== Single instance (named mutex + show-window signal) ==")
import os as _os
from hearsay.utils.single_instance import SingleInstance

_si_name = f"HearsayTest-{_os.getpid()}-{time.monotonic_ns()}"
_first = SingleInstance(_si_name)
check(_first.acquire(), "first instance acquires the lock")
_second = SingleInstance(_si_name)
check(not _second.acquire(), "second instance is refused while the first holds the lock")
_shown = threading.Event()
_first.listen(_shown.set)
_second.notify_existing()
check(_shown.wait(2.0), "second instance's signal asks the first to show its window")
_shown.clear()
_SingleInstance_again = SingleInstance(_si_name)
_SingleInstance_again.notify_existing()
check(_shown.wait(2.0), "the signal works more than once")
_second.release()
_SingleInstance_again.release()
_first.release()
_third = SingleInstance(_si_name)
check(_third.acquire(), "lock is free again once the first instance releases it")
_third.release()
# One Hearsay at a time, whatever the build: an installed copy and a run from
# source are refused alike. A test-only name stands in for the real one,
# which a running Hearsay may hold.
import hearsay.utils.single_instance as _si_mod
_real_instance_name = _si_mod.INSTANCE_NAME
_si_mod.INSTANCE_NAME = f"HearsayTestBuilds-{_os.getpid()}-{time.monotonic_ns()}"
_had_frozen = hasattr(sys, "frozen")
try:
    sys.frozen = True
    _installed = SingleInstance()
    check(_installed.acquire(), "the installed app takes the lock")
    del sys.frozen
    _from_source = SingleInstance()
    check(not _from_source.acquire(), "a run from source is refused while the installed app runs")
    _from_source.release()
    _installed.release()
    sys.frozen = True
    _installed_again = SingleInstance()
    del sys.frozen
    _from_source2 = SingleInstance()
    check(_from_source2.acquire(), "a run from source takes the lock when nothing else runs")
    check(not _installed_again.acquire(), "the installed app is refused while a run from source runs")
    _installed_again.release()
    _from_source2.release()
finally:
    if _had_frozen:
        sys.frozen = True
    elif hasattr(sys, "frozen"):
        del sys.frozen
    _si_mod.INSTANCE_NAME = _real_instance_name
_iss = (Path(__file__).resolve().parent.parent / "installer.iss").read_text(encoding="utf-8")
check(f"AppMutex={_si_mod.INSTANCE_NAME}" in _iss,
      "installer.iss AppMutex names the instance lock, so Setup asks to close any running Hearsay")

print("== Tray: notices sent before the icon shows are queued, not dropped ==")
from hearsay.ui.tray import SystemTrayIcon  # noqa: E402


class _FakeTrayIcon:
    visible = False

    def __init__(self):
        self.shown = []

    def notify(self, message, title):
        self.shown.append(message)


_noop = lambda *a: None  # noqa: E731
_tray = SystemTrayIcon(*([_noop] * 8))
_tray._icon = _fake_icon = _FakeTrayIcon()
_tray.notify("model failed")
check(_fake_icon.shown == [], "a notice before the icon shows is held back")
_tray._on_icon_ready(_fake_icon)
check(_fake_icon.visible and _fake_icon.shown == ["model failed"],
      f"the held notice shows once the icon does ({_fake_icon.shown})")
_tray.notify("later")
check(_fake_icon.shown == ["model failed", "later"], "later notices show at once")

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print(" -", f)
    sys.exit(1)
print("ALL CHECKS PASSED")
