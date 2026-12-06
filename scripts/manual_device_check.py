"""Manual device check — REQUIRES speakers + microphone and ~2 minutes.

    python scripts/manual_device_check.py [--no-partials]

Plays Windows TTS through the default output device while recording, so
run it only when no real Hearsay session is active (it contends for the
same audio devices) and audible synthesized speech is acceptable.

Covers: WASAPI loopback capture in callback mode, pause-driven utterance
segmentation (Silero VAD) on real audio, sub-second stop, rapid
stop->start cycling (the historical device-busy failure), and a full
record -> segment -> transcribe -> markdown pass with source labels, printing
`Utterance transcribed in X.Xs` (time from the end of each spoken sentence
to its text arriving — the real-time latency to watch). Uses the same
model/device the app would recommend for this machine (downloaded on first
use if not already cached).

Both mode shows greyed partials, which share the worker with finals. Only
final results count towards the latency; run once with and once with
``--no-partials`` to see what partials cost the final text.
"""
import logging
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Running from source: the CUDA DLLs live in the venv's nvidia-*-cu12 wheels,
# which ctranslate2 doesn't find on its own (the frozen build bundles them).
import site  # noqa: E402
import os  # noqa: E402
for _sp in site.getsitepackages():
    for _bin in (Path(_sp) / "nvidia").glob("*/bin"):
        os.environ["PATH"] = str(_bin) + os.pathsep + os.environ.get("PATH", "")

from hearsay.audio.mic_service import MicService
import hearsay.audio.recorder as _recorder_mod
from hearsay.audio.recorder import AudioRecorder
from hearsay.constants import AUDIO_SOURCE_BOTH, AUDIO_SOURCE_SYSTEM

OUT = Path(tempfile.mkdtemp(prefix="hearsay_devcheck_"))

NO_PARTIALS = "--no-partials" in sys.argv[1:]
if NO_PARTIALS:
    _recorder_mod.PARTIAL_INTERVAL_S = None  # Both mode without greyed partials

# Show the worker's per-utterance "Utterance N (...) transcribed in X.Xs" lines.
logging.basicConfig(level=logging.WARNING, format="  [%(name)s] %(message)s")
logging.getLogger("hearsay.transcription.worker").setLevel(logging.INFO)

FAILURES = []


def check(cond, msg):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {msg}", flush=True)
    if not cond:
        FAILURES.append(msg)


def speak(text, rate=1):
    """Speak via SAPI through the default output device (async)."""
    return subprocess.Popen(
        ["powershell", "-NoProfile", "-Command",
         "Add-Type -AssemblyName System.Speech; "
         "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
         f"$s.Rate = {rate}; $s.Speak('{text}')"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


fatal_calls = []


def on_fatal(exc):
    fatal_calls.append(exc)
    print(f"  !! on_fatal: {exc}", flush=True)


# One app-lifetime mic stream, shared by every session below (as in the app).
mic = MicService()
check(mic.start().result(timeout=30), "mic service opened the default microphone")

# ---------------------------------------------------------------
print("== Test 1: Both-mode capture + pause-driven segmentation ==", flush=True)

utterances = []
r1 = AudioRecorder(on_utterance=utterances.append, source=AUDIO_SOURCE_BOTH,
                   mic_service=mic, on_fatal=on_fatal)
r1.start()
time.sleep(1.0)
speak("This is a capture test of the system audio loopback stream.").wait()
time.sleep(2.0)  # pause -> the utterance should be emitted without stopping
emitted_before_stop = [u for u in utterances if u.source == AUDIO_SOURCE_SYSTEM]
speak("A second sentence after a pause.").wait()
time.sleep(0.3)  # still talking-ish: this one is flushed by stop()

t0 = time.perf_counter()
r1.stop()
r1.join(timeout=10)
stop_secs = time.perf_counter() - t0
check(not r1.is_alive(), "recorder thread exited")
check(stop_secs < 1.0, f"stop was sub-second ({stop_secs:.2f}s)")

check(len(emitted_before_stop) >= 1,
      f"system utterance emitted at the pause, before stop ({len(emitted_before_stop)})")
sys_utts = [u for u in utterances if u.source == AUDIO_SOURCE_SYSTEM]
check(len(sys_utts) >= 2, f"each sentence became its own system utterance ({len(sys_utts)})")
for u in utterances:
    print(f"  utterance: {u.source:<10} start={u.wall_start:5.1f}s dur={u.duration:4.1f}s", flush=True)
check(all(u.duration <= 15.0 + 1e-6 for u in utterances), "no utterance longer than 15 s")
check(not fatal_calls, "no fatal errors")
check(mic.is_active(), "mic stream stays open after the session stops")

# ---------------------------------------------------------------
print("== Test 2: rapid stop->start x3 (device-busy scenario) ==", flush=True)
for i in range(3):
    r = AudioRecorder(on_utterance=lambda u: None, source=AUDIO_SOURCE_BOTH,
                      mic_service=mic, on_fatal=on_fatal)
    r.start()
    speak(f"Rapid cycle number {i + 1} is now recording.")
    time.sleep(6.0)
    r.stop()
    # Deliberately do NOT join before starting the next cycle (old bug path);
    # the retry-on-open logic must absorb any device-still-held window, and
    # failures after a user-requested stop must stay silent (no on_fatal).
    if i == 2:
        r.join(timeout=10)
    print(f"  cycle {i + 1} done", flush=True)
time.sleep(3.0)
check(not fatal_calls, f"no fatal errors across rapid cycles ({len(fatal_calls)})")
check(mic.is_active(), "mic stream survived the rapid session cycles")

# ---------------------------------------------------------------
print("== Test 3: end-to-end with real Whisper, per-utterance latency ==", flush=True)

from hearsay.output.markdown_writer import MarkdownWriter
from hearsay.transcription.engine import TranscriptionEngine
from hearsay.transcription.gpu_detect import detect_gpu
from hearsay.transcription.worker import TranscriptionWorker

gpu = detect_gpu()
engine = TranscriptionEngine(model_name=gpu.recommended_model, device=gpu.recommended_device,
                             compute_type=gpu.recommended_compute, language="en")
print(f"  loading model {gpu.recommended_model} on {gpu.recommended_device}...", flush=True)
loaded = queue.Queue()
worker = TranscriptionWorker(engine, on_loaded=lambda: loaded.put(True),
                             on_load_failed=lambda exc: loaded.put(exc))
worker.start()
check(loaded.get(timeout=600) is True, "model loaded")

tq = queue.Queue()
session = worker.open_session(tq)
rec = AudioRecorder(on_utterance=session.submit_utterance, source=AUDIO_SOURCE_BOTH,
                    mic_service=mic, on_fatal=on_fatal)
rec.start()
time.sleep(1.0)

sentences = [
    "Good morning everyone. This is the remote speaker coming through the "
    "system audio channel. The quick brown fox jumps over the lazy dog.",
    "And now a second remote statement arrives after a short pause.",
    "Finally a third sentence closes the end to end check.",
]
results = []
latencies = []
partial_count = 0
arrivals = queue.Queue()  # (perf_counter at arrival, result), stamped as results land


def _stamp_results():
    while True:
        r = tq.get()
        if r is None:
            return
        arrivals.put((time.perf_counter(), r))


stamper = threading.Thread(target=_stamp_results, daemon=True)
stamper.start()
for text in sentences:
    speak(text).wait()
    spoken_at = time.perf_counter()
    # A multi-sentence TTS block yields several utterances; the earlier ones
    # arrive while it is still speaking. The latency that matters is from the
    # end of speech to the text of its *last* utterance, i.e. the first result
    # that arrives after the speaker stops.
    latency = None
    deadline = spoken_at + 20
    while time.perf_counter() < deadline:
        try:
            at, r = arrivals.get(timeout=0.1)
        except queue.Empty:
            if latency is not None:
                break
            continue
        if r.is_partial:
            partial_count += 1  # display-only; latency is measured on finals
            continue
        results.append(r)
        if at >= spoken_at and latency is None:
            latency = at - spoken_at
            latencies.append(latency)
            print(f"  Utterance transcribed in {latency:.1f}s (after the pause): {r.text[:60]}",
                  flush=True)
            deadline = time.perf_counter() + 1.5  # collect stragglers, then move on
        else:
            print(f"  (arrived while speaking): {r.text[:60]}", flush=True)
    if latency is None:
        check(False, f"no text arrived within 20 s after: {text[:40]}...")
    time.sleep(2.0)

rec.stop()
rec.join(timeout=10)
check(not rec.is_alive(), "recorder exited cleanly")
check(session.close(timeout=300), "session's transcription drained")
time.sleep(0.5)
tq.put(None)
stamper.join(timeout=5)
while not arrivals.empty():
    r = arrivals.get_nowait()[1]
    if not r.is_partial:
        results.append(r)
check(worker.is_alive(), "worker keeps running after the session closes")
worker.stop()
worker.join(timeout=30)

print(f"  partials {'off' if NO_PARTIALS else 'on'}: {partial_count} partial result(s) shown",
      flush=True)
if NO_PARTIALS:
    check(partial_count == 0, "no partials with --no-partials")
else:
    check(partial_count > 0, "Both mode produced greyed partials while speaking")
if latencies:
    print(f"  pause->text latency: median {sorted(latencies)[len(latencies) // 2]:.1f}s, "
          f"max {max(latencies):.1f}s (target ~1-1.5 s on GPU)", flush=True)

writer = MarkdownWriter(OUT, title="Device Check E2E")
for r in results:
    writer.append(r)
writer.finalize(total_duration=60)
writer.post_process()
content = writer.file_path.read_text(encoding="utf-8")
print("---- transcript ----", flush=True)
print(content, flush=True)
print("--------------------", flush=True)
check(len(results) >= len(sentences), f"{len(results)} utterance result(s)")
check("**Remote:**" in content, "Remote label present")
check("brown fox" in content.lower(), "first TTS sentence transcribed")
check("second remote statement" in content.lower(), "second sentence transcribed")
check(not fatal_calls, "no fatal errors in E2E")
print(f"  transcript file: {writer.file_path}", flush=True)

mic.stop()

print(flush=True)
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print(" -", f)
    sys.exit(1)
print("ALL CHECKS PASSED")
