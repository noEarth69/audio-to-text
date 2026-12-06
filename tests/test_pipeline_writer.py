"""Fast logic tests for the transcription worker and markdown writer.

Runs against a stub engine — no audio hardware, no Whisper model, finishes
in seconds:

    python tests/test_pipeline_writer.py

Covers: worker sessions (result routing, close/drain, priorities, load
failure, reload), push-to-talk (key state machine, capture with
pre-roll, top-priority dictation jobs, paste format and clipboard restore),
release-mic-when-idle, per-source overlap dedup, fuzzy echo guard, segment merge/sort,
source-label placement (switches, single-source, gap paragraphs),
post-process label preservation, and empty-session output.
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
from hearsay.audio.recorder import (
    AudioChunk,
    _SilenceMonitor,
    _SourceBuffer,
)
from hearsay.constants import AUDIO_SOURCE_MIC, AUDIO_SOURCE_SYSTEM
from hearsay.output.markdown_writer import MarkdownWriter
from hearsay.transcription.engine import TranscriptionResult
from hearsay.dictation.paster import Paster, format_paste_text
from hearsay.dictation.push_to_talk import (
    PTT_IDLE,
    PTT_RECORDING,
    PTT_TRANSCRIBING,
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

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def register(self, arr, text, segments):
        self.responses[id(arr)] = (text, segments)
        return arr

    def transcribe(self, audio, chunk_index=0):
        text, segments = self.responses[id(audio)]
        return TranscriptionResult(
            text=text,
            segments=[dict(s) for s in segments],
            language="en",
            language_probability=0.99,
            chunk_index=chunk_index,
        )


_counter = 0


def new_arr():
    """Distinct dummy audio array (identity is what matters, not content)."""
    global _counter
    _counter += 1
    return np.random.default_rng(_counter).random(16000).astype(np.float32)


def drain(q):
    items = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def run_windows(engine, windows):
    """Feed AudioChunks through a real worker session, return its results."""
    worker = TranscriptionWorker(engine)
    worker.start()
    tq = queue.Queue()
    session = worker.open_session(tq)
    for w in windows:
        session.submit_window(w)
    check(session.close(timeout=10), "session drained on close")
    worker.stop()
    worker.join(timeout=5)
    return drain(tq)


print("== _SourceBuffer overlap/tail behavior ==")
buf = _SourceBuffer("system", overlap_samples=16000)
buf.append(np.ones(32000, dtype=np.float32))
cut1 = buf.cut()
check(len(cut1) == 32000, f"first cut returns all audio ({len(cut1)})")
buf.append(np.ones(16000, dtype=np.float32) * 0.5)
cut2 = buf.cut()
check(len(cut2) == 32000, f"second cut = 1s tail + 1s new ({len(cut2)})")
check(cut2[0] == 1.0 and cut2[-1] == 0.5, "tail precedes new audio")
cut3 = buf.cut()
check(len(cut3) == 0, "cut with no new audio returns empty (no tail re-emit)")

print("== Both-mode conversation ==")
eng = FakeEngine()
w0_sys = eng.register(new_arr(), "Hello this is the remote speaker talking now.",
                      [{"start": 0.5, "end": 3.0, "text": "Hello this is the remote speaker talking now."}])
w0_mic = eng.register(new_arr(), "Hi there this is the local person.",
                      [{"start": 3.5, "end": 6.0, "text": "Hi there this is the local person."}])
w1_sys = eng.register(new_arr(), "talking now. And here is more remote speech.",
                      [{"start": 0.2, "end": 1.0, "text": "talking now."},
                       {"start": 1.2, "end": 4.0, "text": "And here is more remote speech."}])
w1_mic = eng.register(new_arr(), "And here is more remote speech. Yes I agree completely with that.",
                      [{"start": 1.3, "end": 4.1, "text": "And here is more remote speech."},
                       {"start": 5.0, "end": 8.0, "text": "Yes I agree completely with that."}])
w2_mic = eng.register(new_arr(), "Now some more local talk after a pause.",
                      [{"start": 5.0, "end": 8.0, "text": "Now some more local talk after a pause."}])
w3_sys = eng.register(new_arr(), "Remote is back um talking again.",
                      [{"start": 1.0, "end": 3.0, "text": "Remote is back um talking again."}])
w4_sys = eng.register(new_arr(), "The quick brown fox jumps over the lazy dog today.",
                      [{"start": 0.5, "end": 4.0, "text": "The quick brown fox jumps over the lazy dog today."}])
w4_mic = eng.register(new_arr(), "The quick brown box jumps over the lazy dog today. Should I restart it now or wait?",
                      [{"start": 0.9, "end": 4.4, "text": "The quick brown box jumps over the lazy dog today."},
                       {"start": 6.0, "end": 8.0, "text": "Should I restart it now or wait?"}])

windows = [
    AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: w0_sys, AUDIO_SOURCE_MIC: w0_mic}),
    AudioChunk(1, 30.0, {AUDIO_SOURCE_SYSTEM: w1_sys, AUDIO_SOURCE_MIC: w1_mic}),
    AudioChunk(2, 60.0, {AUDIO_SOURCE_MIC: w2_mic}),
    AudioChunk(3, 90.0, {AUDIO_SOURCE_SYSTEM: w3_sys}),
    AudioChunk(4, 120.0, {AUDIO_SOURCE_SYSTEM: w4_sys, AUDIO_SOURCE_MIC: w4_mic}),
]
results = run_windows(eng, windows)
check(len(results) == 5, f"5 results emitted ({len(results)})")

r1 = results[1]
sys_texts = [s["text"] for s in r1.segments if s["source"] == AUDIO_SOURCE_SYSTEM]
mic_texts = [s["text"] for s in r1.segments if s["source"] == AUDIO_SOURCE_MIC]
check(sys_texts == ["And here is more remote speech."],
      f"window1 system deduped overlap ({sys_texts})")
check(mic_texts == ["Yes I agree completely with that."],
      f"window1 mic echo dropped, genuine reply kept ({mic_texts})")
check(r1.window_start == 30.0, "window_start propagated")
starts = [s["start"] for s in r1.segments]
check(starts == sorted(starts), "segments time-sorted")

r4 = results[4]
mic4 = [s["text"] for s in r4.segments if s["source"] == AUDIO_SOURCE_MIC]
check(mic4 == ["Should I restart it now or wait?"],
      f"fuzzy echo (box/fox) dropped, dissimilar reply kept ({mic4})")

print("== Writer: labels, gaps, post-process ==")
writer = MarkdownWriter(OUT, title="Test Both")
for r in results:
    writer.append(r)
writer.finalize(total_duration=125)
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
check("\n\nNow some more local talk" in content,
      "same-source long gap gets paragraph break without new label")
check(" um " not in content, "post-process still strips fillers")
check("Recording duration: 2m 5s" in content, "footer duration present")
check("No speech was captured" not in content, "no empty-session note for real session")

print("== Writer: single source -> one label ==")
eng2 = FakeEngine()
s0 = eng2.register(new_arr(), "Only remote speech here.",
                   [{"start": 0.0, "end": 2.0, "text": "Only remote speech here."}])
s1 = eng2.register(new_arr(), "Continuing without switching.",
                   [{"start": 0.5, "end": 2.5, "text": "Continuing without switching."}])
results2 = run_windows(eng2, [
    AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: s0}),
    AudioChunk(1, 30.0, {AUDIO_SOURCE_SYSTEM: s1}),
])
writer2 = MarkdownWriter(OUT, title="Test Single")
for r in results2:
    writer2.append(r)
writer2.finalize(total_duration=61)
writer2.post_process()
content2 = writer2.file_path.read_text(encoding="utf-8")
check(content2.count("**Remote:**") == 1, f"exactly one label ({content2.count('**Remote:**')})")
check(content2.count("**Local:**") == 0, "no Local label")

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
sess_a.submit_window(AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: a0}))
sess_b.submit_window(AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: b0}))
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

    def transcribe(self, audio, chunk_index=0):
        self.entered.set()
        self.gate.wait(timeout=10)
        return super().transcribe(audio, chunk_index)


eng6 = GatedEngine()
g0 = eng6.register(new_arr(), "Slow window.", [{"start": 0.0, "end": 1.0, "text": "Slow window."}])
g1 = eng6.register(new_arr(), "Next session.", [{"start": 0.0, "end": 1.0, "text": "Next session."}])
worker6 = TranscriptionWorker(eng6)
worker6.start()
q6 = queue.Queue()
sess6 = worker6.open_session(q6)
sess6.submit_window(AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: g0}))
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
check([r.text for r in drain(q6)] == ["Slow window."], "in-flight result delivered before close returned")
check(worker6.is_alive(), "worker keeps running after session close")
sess6.submit_window(AudioChunk(1, 30.0, {AUDIO_SOURCE_SYSTEM: g1}))
check(drain(q6) == [], "closed session no longer accepts windows")
q6b = queue.Queue()
sess6b = worker6.open_session(q6b)
sess6b.submit_window(AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: g1}))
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

    def transcribe(self, audio, chunk_index=0):
        self.order.append(f"final{chunk_index}")
        return super().transcribe(audio, chunk_index)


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
sess7.submit_window(AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: p0}))
sess7.submit_window(AudioChunk(1, 30.0, {AUDIO_SOURCE_SYSTEM: p1}))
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
sess8.submit_window(AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: x0}))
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
sess8b.submit_window(AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: y0}))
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

print("== MicService: recorder subscribes for a mic session ==")
import hearsay.audio.recorder as rec_mod  # noqa: E402

sd_rec = _FakeCallbackSD()
mic5 = _make_mic(sd_rec)
emitted, fatal = [], []
rec = rec_mod.AudioRecorder(
    on_chunk=emitted.append, source=AUDIO_SOURCE_MIC, mic_service=mic5, on_fatal=fatal.append,
)
rec.start()
deadline = time.monotonic() + 5
while not mic5._subscribers and time.monotonic() < deadline:
    time.sleep(0.02)
check(len(mic5._subscribers) == 1, "recorder subscribed to the mic service")
sd_rec.streams[-1].feed(np.full(24000, 0.1))  # 1.5 s of audible audio
t0 = time.perf_counter()
rec.stop()
rec.join(timeout=5)
check(not rec.is_alive() and time.perf_counter() - t0 < 1.0, "recorder stops in under 1 s")
check(not mic5._subscribers, "recorder unsubscribed on stop")
check(len(emitted) == 1 and AUDIO_SOURCE_MIC in emitted[0].parts
      and len(emitted[0].parts[AUDIO_SOURCE_MIC]) == 24000,
      f"final window handed to on_chunk ({[c.parts.keys() for c in emitted]})")
check(not fatal, "no fatal error on a user stop")
check(mic5.is_active(), "mic stream stays open after the session ends")

rec2 = rec_mod.AudioRecorder(
    on_chunk=emitted.append, source=AUDIO_SOURCE_MIC, mic_service=mic5, on_fatal=fatal.append,
)
rec2.start()
deadline = time.monotonic() + 5
while not mic5._subscribers and time.monotonic() < deadline:
    time.sleep(0.02)
sd_rec.streams[-1].active = False  # device vanished under the session
rec2.join(timeout=5)
check(not rec2.is_alive() and len(fatal) == 1, f"dead mic stream -> on_fatal ({fatal})")
mic5.stop()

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

print("== Push-to-talk: key listener event mapping (no hook installed) ==")
from hearsay.dictation.hotkeys import PttKeyListener  # noqa: E402


class _RecordingController:
    def __init__(self):
        self.events = []

    def key_down(self, is_ptt):
        self.events.append(("down", is_ptt))

    def key_up(self, is_ptt):
        self.events.append(("up", is_ptt))


rc = _RecordingController()
lst = PttKeyListener(rc)
lst._ptt_key = "RIGHT_CTRL"  # stands in for pynput's Key.ctrl_r; start() is never called
lst._on_press("RIGHT_CTRL")
lst._on_press("c")
lst._on_press("LEFT_CTRL", True)  # injected (e.g. the paster's own Ctrl+V)
lst._on_release("RIGHT_CTRL")
check(rc.events == [("down", True), ("down", False), ("up", True)],
      f"listener maps the PTT key and ignores injected events ({rc.events})")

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

    def transcribe(self, audio, chunk_index=0, vad_filter=None):
        text, _ = self.responses[id(audio)]
        self.calls.append((text, vad_filter))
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
sess9.submit_window(AudioChunk(0, 0.0, {AUDIO_SOURCE_SYSTEM: f0}))
sess9.submit_window(AudioChunk(1, 30.0, {AUDIO_SOURCE_SYSTEM: f1}))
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
check(eng9.calls[0][1] is True and eng9.calls[1][1] is None,
      f"dictation runs with vad_filter on; finals keep the engine default ({eng9.calls})")
check(dictated == ["Dictated text."], f"dictation result is the stripped text ({dictated})")
worker9.stop()
worker9.join(timeout=5)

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

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print(" -", f)
    sys.exit(1)
print("ALL CHECKS PASSED")
