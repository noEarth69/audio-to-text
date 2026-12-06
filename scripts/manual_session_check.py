"""Live-session acceptance check — REQUIRES speakers + microphone and ~3 minutes.

    python scripts/manual_session_check.py [--skip-silence | --silence-only] [--mic NAME]

Runs a real session the way the app does (MicService + AudioRecorder +
TranscriptionWorker/WorkerSession + MarkdownWriter, recommended model) and
checks the behaviour a user sees during a session:

1. Non-stop speaker: Windows TTS reads one ~45 s run-on passage with no
   sentence breaks. Text must keep arriving at least every ~15 s while it
   talks (the segmenter's force-cut), and the last text must arrive soon
   after it stops (target ~1-1.5 s on GPU).
2. Echo in Both mode: any mic utterance that heard the speakers must be
   dropped by the echo guard, so no Local paragraph repeats the Remote text.
   With a headset the mic does not hear the speakers; that case is reported
   as SKIP, not PASS.
3. Silent capture (~65 s): a System-only session with nothing playing must
   raise the no-audio warning at ~60 s and keep recording.

Plays audible synthesized speech: run it only when no real Hearsay session is
active (check the log for recent `Utterance ... transcribed` lines) and keep
other audio quiet during test 3.
"""
import difflib
import logging
import queue
import re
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

from hearsay.audio.mic_service import MicService  # noqa: E402
from hearsay.audio.recorder import AudioRecorder  # noqa: E402
from hearsay.constants import (  # noqa: E402
    AUDIO_SOURCE_BOTH, AUDIO_SOURCE_MIC, AUDIO_SOURCE_SYSTEM,
    SILENCE_ALERT_S, VAD_MAX_UTTERANCE_S,
)
from hearsay.output.markdown_writer import MarkdownWriter  # noqa: E402
from hearsay.transcription.engine import TranscriptionEngine  # noqa: E402
from hearsay.transcription.gpu_detect import detect_gpu  # noqa: E402
from hearsay.transcription.worker import TranscriptionWorker  # noqa: E402

OUT = Path(tempfile.mkdtemp(prefix="hearsay_sessioncheck_"))
SKIP_SILENCE = "--skip-silence" in sys.argv
SILENCE_ONLY = "--silence-only" in sys.argv
# Mic for the echo test: one that hears the speakers (default: system default mic).
MIC_NAME = sys.argv[sys.argv.index("--mic") + 1] if "--mic" in sys.argv else ""

logging.basicConfig(level=logging.WARNING, format="  [%(name)s] %(message)s")
logging.getLogger("hearsay.transcription.worker").setLevel(logging.DEBUG)


class _Capture(logging.Handler):
    """Collect the worker's log lines (utterance timings, dropped echo)."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


worker_log = _Capture()
logging.getLogger("hearsay.transcription.worker").addHandler(worker_log)

FAILURES: list[str] = []
SKIPS: list[str] = []


def check(cond, msg):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {msg}", flush=True)
    if not cond:
        FAILURES.append(msg)


def skip(msg):
    print(f"  [SKIP] {msg}", flush=True)
    SKIPS.append(msg)


def speak(text, rate=0):
    """Speak via SAPI through the default output device (async)."""
    return subprocess.Popen(
        ["powershell", "-NoProfile", "-Command",
         "Add-Type -AssemblyName System.Speech; "
         "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
         f"$s.Rate = {rate}; $s.Speak('{text}')"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


fatal_calls: list[Exception] = []


def on_fatal(exc):
    fatal_calls.append(exc)
    print(f"  !! on_fatal: {exc}", flush=True)


mic = MicService(device_name=MIC_NAME)
check(mic.start().result(timeout=30), f"mic service opened {MIC_NAME or 'the default microphone'}")

gpu = detect_gpu()
engine = TranscriptionEngine(model_name=gpu.recommended_model, device=gpu.recommended_device,
                             compute_type=gpu.recommended_compute, language="en")
print(f"  loading model {gpu.recommended_model} on {gpu.recommended_device}...", flush=True)
loaded: queue.Queue = queue.Queue()
worker = TranscriptionWorker(engine, on_loaded=lambda: loaded.put(True),
                             on_load_failed=lambda exc: loaded.put(exc))
worker.start()
check(loaded.get(timeout=600) is True, "model loaded")

# ---------------------------------------------------------------
if SILENCE_ONLY:
    skip("non-stop speaker and echo tests (--silence-only)")
else:
    print("== Test 1+2: Both-mode session, non-stop speaker, echo guard ==", flush=True)

    # One run-on passage: commas only, no sentence ends, so TTS never pauses
    # long enough (600 ms) to end an utterance — only the 15 s force-cut can.
    PASSAGE = (
        "This is a long remote speaker who simply does not stop talking, "
        "going on and on about the quarterly roadmap and the budget and the hiring plan "
        "and the new office in the north building and the parking situation there, "
        "and then moving straight on to the release schedule and the testing backlog "
        "and the customer feedback from the last three workshops in the spring, "
        "and how the support team has been handling the extra tickets with the same headcount, "
        "and the travel policy and the expense reports and the laptop refresh "
        "that everyone has been asking about for months without any clear answer, "
        "and the training sessions for the new tools and the documentation that needs rewriting "
        "and the meeting cadence that has grown far too heavy for a team of this size, "
        "and finally the holiday calendar and the on call rotation for the end of the year"
    )

    tq: queue.Queue = queue.Queue()
    arrivals: list[tuple[float, object]] = []
    session = worker.open_session(tq)


    def _stamp_results():
        while True:
            r = tq.get()
            if r is None:
                return
            arrivals.append((time.perf_counter(), r))


    stamper = threading.Thread(target=_stamp_results, daemon=True)
    stamper.start()

    rec = AudioRecorder(on_utterance=session.submit_utterance, source=AUDIO_SOURCE_BOTH,
                        mic_service=mic, on_fatal=on_fatal)
    rec.start()
    time.sleep(1.0)

    speech_started = time.perf_counter()
    speak(PASSAGE).wait()
    speech_ended = time.perf_counter()
    time.sleep(6.0)  # let the final utterance and any held mic utterances through

    rec.stop()
    rec.join(timeout=10)
    check(not rec.is_alive(), "recorder exited cleanly")
    check(session.close(timeout=300), "session's transcription drained")
    time.sleep(0.5)
    tq.put(None)
    stamper.join(timeout=5)

    talk_s = speech_ended - speech_started
    print(f"  TTS spoke for {talk_s:.1f}s", flush=True)


    def src_of(r) -> str:
        return r.segments[0].get("source", "?") if r.segments else "?"


    sys_arrivals = [(t, r) for t, r in arrivals if src_of(r) == AUDIO_SOURCE_SYSTEM]
    mic_arrivals = [(t, r) for t, r in arrivals if src_of(r) == AUDIO_SOURCE_MIC]
    for t, r in arrivals:
        print(f"  +{t - speech_started:5.1f}s {src_of(r):<10} {r.text[:70]}", flush=True)

    check(talk_s > VAD_MAX_UTTERANCE_S * 2, f"passage was long enough to need force-cuts ({talk_s:.0f}s)")
    # Gaps between text updates while the speaker never pauses: the first text
    # after speech starts, then each next one, up to the speech end.
    marks = [speech_started] + [t for t, _ in sys_arrivals if t <= speech_ended] + [speech_ended]
    gaps = [b - a for a, b in zip(marks, marks[1:])]
    max_gap = max(gaps) if gaps else float("inf")
    # A force-cut lands at the quietest frame in the last 2 s before 15 s, plus
    # ~200 ms post-pad and the transcription itself: allow 17 s.
    check(len(sys_arrivals) >= 3, f"non-stop speech produced several system results ({len(sys_arrivals)})")
    check(max_gap <= VAD_MAX_UTTERANCE_S + 2.0,
          f"text arrived at least every ~15 s while talking (longest gap {max_gap:.1f}s)")
    after = [t for t, _ in sys_arrivals if t > speech_ended]
    if after:
        tail_latency = min(after) - speech_ended
        check(tail_latency <= 2.5, f"last text arrived {tail_latency:.1f}s after the speaker stopped "
                                   "(target ~1-1.5 s on GPU)")
    else:
        check(False, "no text arrived after the speaker stopped")

    all_sys_words = words(" ".join(r.text for _, r in sys_arrivals))
    passage_words = words(PASSAGE)
    coverage = difflib.SequenceMatcher(None, passage_words, all_sys_words).ratio()
    check(coverage >= 0.85, f"system transcript matches the passage ({coverage:.0%} similar)")

    # Echo: the worker logs every mic utterance it transcribed and each segment
    # it dropped as echo. Mic text that survived must not repeat the Remote text.
    mic_transcribed = [ln for ln in worker_log.lines
                       if ln.startswith("Utterance") and f"({AUDIO_SOURCE_MIC}," in ln]
    dropped = [ln for ln in worker_log.lines if ln.startswith("Dropped mic echo")]
    print(f"  mic utterances transcribed: {len(mic_transcribed)}, echo segments dropped: {len(dropped)}",
          flush=True)
    leaked = []
    for _, r in mic_arrivals:
        w = words(r.text)
        if len(w) >= 4:
            m = difflib.SequenceMatcher(None, w, all_sys_words, autojunk=False)
            matched = sum(b.size for b in m.get_matching_blocks())
            if matched / len(w) >= 0.8:
                leaked.append(r.text)
    if not mic_transcribed:
        skip("echo guard not exercised: the mic heard no speech (headset, or speakers too quiet)")
    elif not dropped and not leaked:
        skip("echo guard not exercised: the mic heard sound but no speaker text")
    else:
        check(not leaked, f"no speaker echo leaked into Local text ({len(dropped)} dropped, "
                          f"{len(leaked)} leaked)")

    writer = MarkdownWriter(OUT, title="Session Check")
    for _, r in arrivals:
        writer.append(r)
    writer.finalize(total_duration=int(talk_s) + 10)
    writer.post_process()
    content = writer.file_path.read_text(encoding="utf-8")
    check("**Remote:**" in content, "Remote label present in the transcript")
    print(f"  transcript file: {writer.file_path}", flush=True)
    check(not fatal_calls, "no fatal errors")

# ---------------------------------------------------------------
if SKIP_SILENCE:
    skip("silent-capture warning (--skip-silence)")
else:
    print(f"== Test 3: silent capture warning (~{SILENCE_ALERT_S + 5} s, keep audio quiet) ==",
          flush=True)
    alerts: list[float] = []
    s3 = worker.open_session(queue.Queue())
    t3 = time.perf_counter()
    rec3 = AudioRecorder(on_utterance=s3.submit_utterance, source=AUDIO_SOURCE_SYSTEM,
                         on_fatal=on_fatal,
                         on_no_audio=lambda: alerts.append(time.perf_counter() - t3))
    rec3.start()
    deadline = t3 + SILENCE_ALERT_S + 8
    while time.perf_counter() < deadline and not alerts:
        time.sleep(0.5)
    still_alive = rec3.is_alive()
    t_stop = time.perf_counter()
    rec3.stop()
    rec3.join(timeout=10)
    stop_s = time.perf_counter() - t_stop
    s3.close(timeout=60)
    check(bool(alerts), f"no-audio warning fired ({alerts[0]:.0f}s in)" if alerts
          else "no-audio warning fired")
    if alerts:
        check(SILENCE_ALERT_S - 2 <= alerts[0] <= SILENCE_ALERT_S + 5,
              f"warning came at ~{SILENCE_ALERT_S}s")
    check(still_alive, "recording kept running after the warning")
    check(stop_s < 1.0, f"stop was sub-second ({stop_s:.2f}s)")
    check(not fatal_calls, "no fatal errors")

worker.stop()
worker.join(timeout=30)
mic.stop()

print(flush=True)
if SKIPS:
    print(f"{len(SKIPS)} SKIPPED:")
    for s in SKIPS:
        print(" -", s)
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print(" -", f)
    sys.exit(1)
print("ALL CHECKS PASSED")
