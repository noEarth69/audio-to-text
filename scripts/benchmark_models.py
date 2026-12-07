"""Benchmark Whisper models / beam sizes on short utterances.

Answers "which model and beam size should ship as the GPU default?" with
numbers from this machine. Run from the project venv:

    python scripts/benchmark_models.py                 # TTS reference speech only
    python scripts/benchmark_models.py --record 30     # + 30 s of your own voice
    python scripts/benchmark_models.py --distil        # + distil-large-v3

Reference speech is synthesized with Windows speech synthesis (System.Speech)
straight to WAV files in a temp folder -- it is NEVER played through the
speakers. Sentences are packed into 3 s / 8 s / 15 s clips (the utterance
sizes the pause-driven segmenter sends), so every clip has exact reference
text for WER.

Combinations: small.en / medium.en / turbo (optionally distil-large-v3) on
CUDA float16, plus small.en on CPU int8; each at beam 1 and beam 5. Each model
runs in its own subprocess so load time and peak VRAM are measured cleanly.
Transcription goes through the app's own TranscriptionEngine (VAD filter off,
as for pre-segmented utterances; condition_on_previous_text off).

Reported per combination: model load time, median / p90 latency per clip
length (one warm-up call per beam/length excluded), WER vs the reference
text, and peak VRAM (device-wide nvidia-smi memory.used above the
pre-load baseline -- other GPU apps add noise).

Before doing anything it refuses to run if a live Hearsay session appears to
be recording (recent transcription lines in today's log), because it would
compete with the session for the GPU. Models are cached under
%APPDATA%\\Hearsay\\models like the app; missing ones are downloaded.

Temp audio (TTS and any --record capture) is deleted when the run ends.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SAMPLE_RATE = 16000
CLIP_LENGTHS_S = (3, 8, 15)
LEAD_SILENCE_S = 0.2   # segmenter pre-padding
SENTENCE_GAP_S = 0.25  # pause between packed sentences
LIVE_WINDOW_MIN = 5    # transcription lines this recent => live session

# Mixed short / medium / long sentences: short ones are what fit a 3 s clip,
# longer ones fill 8 s and 15 s clips. No digits (TTS vs Whisper number
# formatting would pollute WER).
SENTENCES = [
    "Can you hear me now?",
    "Let's get started.",
    "I'll share my screen.",
    "That sounds good to me.",
    "Who is taking notes today?",
    "We should ship it on Friday.",
    "Please send me the slides.",
    "I think we're out of time.",
    "The build failed again last night because the test server ran out of disk space.",
    "Our customers keep asking for a simpler way to export their reports.",
    "Before we decide, I would like to hear what the support team thinks about this change.",
    "The new onboarding flow cut the number of abandoned signups almost in half.",
    "Let me summarize what we agreed on so nobody leaves with a different picture.",
    "We need a clear owner for the migration, otherwise it will slip again.",
    "If the latency stays this high, people will stop using the live transcript entirely.",
    "Marketing wants the announcement to go out before the conference, which leaves us very little room for surprises during the final week of testing.",
    "I spoke with the vendor yesterday and they promised a fix by the end of the month, but I would not plan anything important around that date yet.",
    "The quarterly review showed that most of our growth came from existing customers upgrading their plans rather than from new accounts.",
    "Could someone double check the budget spreadsheet, because the totals on the second tab do not match the summary we sent to finance.",
    "When the headset disconnects in the middle of a call, the application should switch back to the laptop microphone without losing anything.",
    "Thanks everyone.",
    "Any questions so far?",
    "Let's take a short break.",
    "I'll follow up by email.",
]

# Passage shown on screen for --record (reference text for its WER).
READ_PASSAGE = (
    "Good morning everyone, thanks for joining. Today I want to walk through "
    "the release plan, the open bugs, and the timeline for the next sprint. "
    "The main risk is the audio capture on older laptops, so we will test "
    "those first. If anything is unclear, please stop me and ask. After that "
    "we can look at the customer feedback from last week and decide which "
    "requests we should tackle before the holidays."
)


# ── Live-session guard ───────────────────────────────────────────────────────

_LOG_LINE = re.compile(r"^(\d\d):(\d\d):(\d\d) ")
_TRANSCRIBED = re.compile(r"(Chunk \d+ transcribed|[Uu]tterance.*transcribed|transcribed in)")
_SESSION_START = re.compile(r"Starting recording")
_SESSION_END = re.compile(r"Stopping recording|Shutting down")


def check_live_session(now: dt.datetime | None = None) -> str | None:
    """Return a reason string if a Hearsay session looks live, else None."""
    now = now or dt.datetime.now()
    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    log_path = appdata / "Hearsay" / "logs" / f"hearsay_{now:%Y-%m-%d}.log"
    if not log_path.exists():
        return None

    last_transcribed = None
    open_session = False
    last_line_time = None
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _LOG_LINE.match(line)
        if not m:
            continue
        t = now.replace(hour=int(m[1]), minute=int(m[2]), second=int(m[3]), microsecond=0)
        last_line_time = t
        if _TRANSCRIBED.search(line):
            last_transcribed = t
        if _SESSION_START.search(line):
            open_session = True
        elif _SESSION_END.search(line):
            open_session = False

    window = dt.timedelta(minutes=LIVE_WINDOW_MIN)
    if last_transcribed and now - last_transcribed < window:
        return (f"transcription logged at {last_transcribed:%H:%M:%S} "
                f"(within the last {LIVE_WINDOW_MIN} min) in {log_path.name}")
    if open_session and last_line_time and now - last_line_time < window:
        return (f"a recording session was started and not stopped, and the log "
                f"was active at {last_line_time:%H:%M:%S}")
    return None


# ── Reference audio ──────────────────────────────────────────────────────────

_TTS_PS1 = r"""
param([string]$JsonPath, [string]$OutDir)
Add-Type -AssemblyName System.Speech
$items = Get-Content -Raw -Encoding UTF8 $JsonPath | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo.Name })
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$i = 0
foreach ($text in $items) {
    if ($voices.Count -gt 0) { $synth.SelectVoice($voices[$i % $voices.Count]) }
    # Output goes to a WAV file only -- never to the default audio device.
    $synth.SetOutputToWaveFile((Join-Path $OutDir ("s{0:D3}.wav" -f $i)), $fmt)
    $synth.Speak([string]$text)
    $synth.SetOutputToNull()
    $i++
}
$synth.Dispose()
"""


def read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1 and w.getsampwidth() == 2
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def trim_silence(audio: np.ndarray, thresh: float = 1e-3) -> np.ndarray:
    idx = np.flatnonzero(np.abs(audio) > thresh)
    return audio[idx[0]: idx[-1] + 1] if idx.size else audio


def synthesize_sentences(work: Path) -> list[np.ndarray]:
    tts_dir = work / "tts"
    tts_dir.mkdir()
    (work / "sentences.json").write_text(json.dumps(SENTENCES), encoding="utf-8")
    (work / "tts.ps1").write_text(_TTS_PS1, encoding="utf-8")
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(work / "tts.ps1"), str(work / "sentences.json"), str(tts_dir)],
        check=True, capture_output=True, timeout=300,
    )
    return [trim_silence(read_wav_16k(tts_dir / f"s{i:03d}.wav")) for i in range(len(SENTENCES))]


def pad_clip(parts: list[np.ndarray], target_s: float, rng: np.random.Generator) -> np.ndarray:
    n = int(target_s * SAMPLE_RATE)
    clip = rng.normal(0, 2e-4, n).astype(np.float32)  # faint noise floor, not digital silence
    pos = int(LEAD_SILENCE_S * SAMPLE_RATE)
    for p in parts:
        clip[pos: pos + len(p)] += p
        pos += len(p) + int(SENTENCE_GAP_S * SAMPLE_RATE)
    return clip


def build_tts_clips(sentences: list[np.ndarray], per_length: int) -> dict[int, list[tuple[np.ndarray, str]]]:
    """Greedily pack consecutive sentences into clips of each target length."""
    rng = np.random.default_rng(0)
    clips: dict[int, list[tuple[np.ndarray, str]]] = {}
    for target in CLIP_LENGTHS_S:
        budget = target - LEAD_SILENCE_S - 0.15
        out: list[tuple[np.ndarray, str]] = []
        cur_audio: list[np.ndarray] = []
        cur_text: list[str] = []
        used = 0.0
        # Walk the sentence list (wrapping, bounded) until enough clips exist.
        for k in range(len(SENTENCES) * 3):
            if len(out) >= per_length:
                break
            i = k % len(SENTENCES)
            dur = len(sentences[i]) / SAMPLE_RATE
            if dur > budget:
                continue
            extra = dur + (SENTENCE_GAP_S if cur_audio else 0.0)
            if used + extra > budget:
                out.append((pad_clip(cur_audio, target, rng), " ".join(cur_text)))
                cur_audio, cur_text, used = [], [], 0.0
                extra = dur
            cur_audio.append(sentences[i])
            cur_text.append(SENTENCES[i])
            used += extra
        if cur_audio and len(out) < per_length:
            out.append((pad_clip(cur_audio, target, rng), " ".join(cur_text)))
        clips[target] = out
    return clips


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Approximate pink (1/f) noise -- closer to room/fan noise than white."""
    spec = np.fft.rfft(rng.normal(0, 1, n))
    f = np.arange(len(spec))
    f[0] = 1
    noise = np.fft.irfft(spec / np.sqrt(f), n)
    return (noise / np.sqrt(np.mean(noise ** 2))).astype(np.float32)


def add_noise(clips: dict[int, list[tuple[np.ndarray, str]]], snr_db: float, seed: int):
    """Mix pink noise into every clip at *snr_db* (speech power vs noise power)."""
    rng = np.random.default_rng(seed)
    out = {}
    for L, items in clips.items():
        noisy = []
        for audio, ref in items:
            speech = audio[np.abs(audio) > 1e-3]
            p_speech = float(np.mean(speech ** 2)) if speech.size else 1e-6
            scale = np.sqrt(p_speech / (10 ** (snr_db / 10)))
            mixed = audio + scale * pink_noise(len(audio), rng)
            noisy.append((np.clip(mixed, -1, 1).astype(np.float32), ref))
        out[L] = noisy
    return out


def record_clips(seconds: int) -> dict[int, list[tuple[np.ndarray, str]]]:
    """Record from the default mic; slice into consecutive clips per length.

    Per-clip reference text is unknown, so each clip carries "" and WER for
    this set is computed on the joined transcript of a length vs the passage.
    """
    import sounddevice as sd

    print("\n--record: read this passage aloud at a normal pace:\n")
    print("   " + READ_PASSAGE + "\n")
    for n in (3, 2, 1):
        print(f"   starting in {n}...", flush=True)
        time.sleep(1)
    print(f"   RECORDING {seconds} s -- speak now", flush=True)
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    print("   done.\n", flush=True)
    audio = audio[:, 0]
    clips = {}
    for target in CLIP_LENGTHS_S:
        n = target * SAMPLE_RATE
        clips[target] = [(audio[i: i + n].copy(), "") for i in range(0, len(audio) - n + 1, n)]
    return clips


# ── WER ──────────────────────────────────────────────────────────────────────

def norm_words(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


# ── VRAM poller ──────────────────────────────────────────────────────────────

class VramPoller:
    """Samples device-wide memory.used (MiB) via `nvidia-smi -lms`."""

    def __init__(self) -> None:
        self.samples: list[float] = []
        self._proc = None
        self._lock = threading.Lock()

    def start(self) -> None:
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                 "-i", "0", "-lms", "100"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self._proc.stdout:
            try:
                v = float(line.strip())
            except ValueError:
                continue
            with self._lock:
                self.samples.append(v)

    def peak_since(self, idx: int) -> float | None:
        with self._lock:
            s = self.samples[idx:]
        return max(s) if s else None

    def stop(self) -> None:
        if self._proc:
            self._proc.terminate()


# ── Worker (one model/device per subprocess) ─────────────────────────────────

def _expose_cuda_dlls() -> None:
    """Put the nvidia-*-cu12 wheel DLL folders on PATH for ctranslate2."""
    import site
    for sp in site.getsitepackages():
        nv = Path(sp) / "nvidia"
        if nv.is_dir():
            for b in nv.glob("*/bin"):
                os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")


def prefetch_models(models: list[str]) -> None:
    """Download any missing model now, so download time never counts as load time."""
    from faster_whisper.utils import download_model
    from hearsay.utils.paths import get_models_dir

    for m in dict.fromkeys(models):
        print(f"  ensuring {m} is cached...", flush=True)
        download_model(m, cache_dir=str(get_models_dir()))


def run_worker(spec_path: Path) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    data = np.load(spec["clips"])
    clips = {int(L): [data[f"c{L}_{i}"] for i in range(spec["counts"][str(L)])] for L in CLIP_LENGTHS_S}

    if spec["device"] == "cuda":
        _expose_cuda_dlls()
    from hearsay.transcription.engine import TranscriptionEngine

    poller = VramPoller() if spec["device"] == "cuda" else None
    baseline = None
    if poller:
        poller.start()
        time.sleep(1.0)
        with poller._lock:
            baseline = statistics.median(poller.samples) if poller.samples else None

    engine = TranscriptionEngine(
        model_name=spec["model"], device=spec["device"], compute_type=spec["compute"],
        language="en", vad_filter=False,
    )
    t0 = time.perf_counter()
    engine.load()
    load_s = time.perf_counter() - t0

    out = {"load_s": load_s, "beams": {}}
    for beam in sorted(spec["beams"]):
        engine.beam_size = beam
        per_len = {}
        for L in CLIP_LENGTHS_S:
            if not clips[L]:
                continue
            engine.transcribe(clips[L][0])  # warm-up, excluded
            lat, texts = [], []
            for _ in range(spec["repeats"]):
                texts = []
                for c in clips[L]:
                    t = time.perf_counter()
                    r = engine.transcribe(c)
                    lat.append(time.perf_counter() - t)
                    texts.append(r.text)
            per_len[str(L)] = {"latencies": lat, "texts": texts}
        # Cumulative since before load: includes model weights, and beams run
        # in ascending order so a larger beam's figure covers the smaller one.
        peak = poller.peak_since(0) if poller else None
        out["beams"][str(beam)] = {
            "lengths": per_len,
            "peak_vram_mib": (peak - baseline) if (peak is not None and baseline is not None) else None,
        }
        print(f"    beam {beam} done", flush=True)
    engine.unload()
    if poller:
        poller.stop()
    Path(spec["out"]).write_text(json.dumps(out), encoding="utf-8")


# ── Orchestration / report ───────────────────────────────────────────────────

def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * p
    lo, hi = int(np.floor(k)), int(np.ceil(k))
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def wer_for(texts: list[str], refs: list[str], passage: str | None) -> float:
    if passage is not None:  # recorded set: joined transcript vs passage
        ref = norm_words(passage)
        return edit_distance(ref, norm_words(" ".join(texts))) / max(1, len(ref))
    errs = words = 0
    for hyp, ref in zip(texts, refs):
        rw = norm_words(ref)
        errs += edit_distance(rw, norm_words(hyp))
        words += len(rw)
    return errs / max(1, words)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", type=int, metavar="N", help="also record N seconds from the default mic")
    ap.add_argument("--distil", action="store_true", help="also benchmark distil-large-v3")
    ap.add_argument("--models", nargs="+", help="override GPU model list")
    ap.add_argument("--beams", nargs="+", type=int, default=[1, 5])
    ap.add_argument("--clips", type=int, default=8, help="clips per length (default 8)")
    ap.add_argument("--repeats", type=int, default=1, help="passes over the clip set per beam")
    ap.add_argument("--snr", nargs="*", type=float, default=[10.0, 0.0],
                    help="also run TTS clips mixed with pink noise at these SNRs in dB "
                         "(default: 10 0; clean TTS alone rarely separates models on WER)")
    ap.add_argument("--no-cpu", action="store_true", help="skip the small.en CPU int8 run")
    ap.add_argument("--no-gpu", action="store_true", help="skip CUDA runs")
    ap.add_argument("--json", type=Path, help="also write raw results to this JSON file")
    ap.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        run_worker(args.worker)
        return 0

    reason = check_live_session()
    if reason:
        print("Refusing to run: a Hearsay session appears to be live -- " + reason + ".")
        print("Stop the session (or wait a few minutes after it ends) and try again.")
        return 2
    print("Live-session check passed (no recent transcription in today's log).")

    work = Path(tempfile.mkdtemp(prefix="hearsay_bench_"))
    try:
        print("Synthesizing reference speech to WAV (not played aloud)...", flush=True)
        sentences = synthesize_sentences(work)
        tts = build_tts_clips(sentences, args.clips)
        sets: dict[str, dict[int, list[tuple[np.ndarray, str]]]] = {"tts": tts}
        for k, snr in enumerate(args.snr):
            sets[f"tts {snr:g}dB"] = add_noise(tts, snr, seed=100 + k)
        if args.record:
            sets["rec"] = record_clips(args.record)
        for name, s in sets.items():
            print(f"  {name}: " + ", ".join(f"{L}s x{len(s[L])}" for L in CLIP_LENGTHS_S))

        combos = []
        if not args.no_gpu:
            models = args.models or ["small.en", "medium.en", "turbo"]
            if args.distil and "distil-large-v3" not in models:
                models.append("distil-large-v3")
            combos += [(m, "cuda", "float16") for m in models]
        if not args.no_cpu:
            combos.append(("small.en", "cpu", "int8"))

        print("Making sure models are downloaded...", flush=True)
        prefetch_models([c[0] for c in combos])

        results = []
        for n_set, (set_name, s) in enumerate(sets.items()):
            arrays = {f"c{L}_{i}": c[0] for L in CLIP_LENGTHS_S for i, c in enumerate(s[L])}
            clip_path = work / f"clips_{n_set}.npz"
            np.savez(clip_path, **arrays)
            for model, device, compute in combos:
                print(f"\n[{set_name}] {model} {device}/{compute}", flush=True)
                spec_path = work / "spec.json"
                out_path = work / "out.json"
                out_path.unlink(missing_ok=True)
                spec_path.write_text(json.dumps({
                    "clips": str(clip_path), "counts": {str(L): len(s[L]) for L in CLIP_LENGTHS_S},
                    "model": model, "device": device, "compute": compute,
                    "beams": args.beams, "repeats": args.repeats, "out": str(out_path),
                }), encoding="utf-8")
                proc = subprocess.run([sys.executable, __file__, "--worker", str(spec_path)])
                if proc.returncode != 0 or not out_path.exists():
                    print(f"    FAILED (exit {proc.returncode})")
                    results.append({"set": set_name, "model": model, "device": device,
                                    "compute": compute, "error": f"exit {proc.returncode}"})
                    continue
                raw = json.loads(out_path.read_text(encoding="utf-8"))
                passage = READ_PASSAGE if set_name == "rec" else None
                for beam, b in raw["beams"].items():
                    row = {"set": set_name, "model": model, "device": device, "compute": compute,
                           "beam": int(beam), "load_s": raw["load_s"],
                           "peak_vram_mib": b["peak_vram_mib"], "lengths": {}}
                    for L in CLIP_LENGTHS_S:
                        d = b["lengths"].get(str(L))
                        if not d:
                            continue
                        refs = [c[1] for c in s[L]]
                        row["lengths"][L] = {
                            "median": statistics.median(d["latencies"]),
                            "p90": pct(d["latencies"], 0.9),
                            "wer": wer_for(d["texts"], refs, passage),
                            "texts": d["texts"],
                        }
                    results.append(row)

        print_table(results)
        if args.json:
            args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"\nRaw results written to {args.json}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


def print_table(results: list[dict]) -> None:
    hdr = ["set", "model", "device", "beam", "load s"]
    for L in CLIP_LENGTHS_S:
        hdr += [f"{L}s med", f"{L}s p90"]
    hdr += ["WER " + "/".join(f"{L}s" for L in CLIP_LENGTHS_S), "WER all", "VRAM MiB"]
    rows = []
    for r in results:
        if "error" in r:
            rows.append([r["set"], r["model"], f"{r['device']}/{r['compute']}", "-", r["error"]]
                        + [""] * (len(hdr) - 5))
            continue
        row = [r["set"], r["model"], f"{r['device']}/{r['compute']}", str(r["beam"]), f"{r['load_s']:.1f}"]
        for L in CLIP_LENGTHS_S:
            d = r["lengths"].get(L)
            row += [f"{d['median']:.2f}", f"{d['p90']:.2f}"] if d else ["-", "-"]
        wers = [r["lengths"][L]["wer"] for L in CLIP_LENGTHS_S if L in r["lengths"]]
        row.append("/".join(f"{w * 100:.1f}" for w in wers) + " %")
        row.append(f"{statistics.mean(wers) * 100:.1f} %" if wers else "-")
        v = r["peak_vram_mib"]
        row.append(f"{v:.0f}" if v is not None else "-")
        rows.append(row)
    print("\n## Results (latency in seconds; warm-up excluded)\n")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "|".join("---" for _ in hdr) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    sys.exit(main())
