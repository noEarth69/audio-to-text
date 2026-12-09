"""Application constants and model configuration."""

APP_NAME = "Hearsay"
APP_VERSION = "1.2.0"
APP_AUTHOR = "Hearsay"

# Audio settings
SAMPLE_RATE = 16000  # Whisper expects 16kHz
CHANNELS = 1  # Whisper expects mono
AUDIO_DTYPE = "float32"

# Pause-driven utterance segmentation (Silero VAD v6, per source)
VAD_FRAME_SAMPLES = 512       # 32 ms at 16 kHz — Silero's frame size
VAD_ON_THRESHOLD = 0.5        # speech probability that starts an utterance
VAD_OFF_THRESHOLD = 0.35      # below this (while speaking) counts as silence
VAD_MIN_SILENCE_S = 0.6       # silence that ends an utterance
VAD_PAD_S = 0.2               # audio kept before/after the speech
VAD_MIN_SPEECH_S = 0.25       # utterances with less speech are dropped (blips)
VAD_MAX_UTTERANCE_S = 15.0    # force-cut a non-stop speaker at this length...
VAD_FORCE_CUT_WINDOW_S = 2.0  # ...at the quietest frame of the last 2 s
PARTIAL_INTERVAL_S = 1.0      # Both mode: greyed in-progress text about this often

# Echo guard: a mic utterance is compared with system text whose wall-time
# span overlaps it, widened by this much on each side.
ECHO_OVERLAP_TOLERANCE_S = 1.0

# Model table: name -> (parameters, vram_gb, english_only)
MODEL_TABLE = {
    "tiny": ("39M", 1, False),
    "tiny.en": ("39M", 1, True),
    "base": ("74M", 1, False),
    "base.en": ("74M", 1, True),
    "small": ("244M", 2, False),
    "small.en": ("244M", 2, True),
    "medium": ("769M", 5, False),
    "medium.en": ("769M", 5, True),
    "large-v3": ("1550M", 10, False),
    "turbo": ("809M", 6, False),
}

# Default model recommendations
DEFAULT_GPU_MODEL = "turbo"
DEFAULT_CPU_MODEL = "small.en"
DEFAULT_GPU_COMPUTE = "float16"
DEFAULT_CPU_COMPUTE = "int8"

# Whisper beam search width (1 = greedy). Provisional until the
# scripts/benchmark_models.py results pick the shipped default.
DEFAULT_BEAM_SIZE = 5
BEAM_SIZE_CHOICES = (1, 2, 3, 5)

# Audio source options
AUDIO_SOURCE_SYSTEM = "system"
AUDIO_SOURCE_MIC = "microphone"
AUDIO_SOURCE_BOTH = "both"

# Labels used in transcripts / the main window for each source
SOURCE_LABELS = {
    AUDIO_SOURCE_SYSTEM: "Remote",
    AUDIO_SOURCE_MIC: "Local",
}

# Capture blocks quieter than this RMS count as "no audio" for the
# silent-capture watchdog below
SILENCE_RMS_FLOOR = 1e-4

# Silent-capture watchdog: if a session captures no audio (device muted,
# unplugged, blocked, or wedged) for this long, warn the user loudly but keep
# recording so it recovers if the device comes back. Re-warn periodically while
# still silent. A live microphone in a quiet room reads well above
# SILENCE_RMS_FLOOR, so these fire on genuinely dead capture, not normal pauses.
SILENCE_ALERT_S = 60      # seconds of no captured audio before the first alert
SILENCE_REALERT_S = 120   # re-alert interval while capture stays silent

# Tray icon colors (RGB)
ICON_COLOR_IDLE = (100, 100, 100)       # Gray
ICON_COLOR_RECORDING = (220, 50, 50)    # Red
ICON_COLOR_PROCESSING = (50, 150, 220)  # Blue

# Transcript formatting
DICTATED_MARKER = "*(dictated)*"  # opens a push-to-talk dictation's paragraph in a transcript
PARAGRAPH_GAP_S = 2.0  # Silence gap (seconds) that triggers a paragraph break

# Push-to-talk dictation
PTT_MIN_HOLD_S = 0.3          # shorter holds (stray taps) are ignored
PTT_MAX_CAPTURE_S = 120       # cap on buffered dictation audio (e.g. a missed key-up)
PASTE_RESTORE_DELAY_S = 0.2   # wait after Ctrl+V before restoring the clipboard

# Global hotkeys (config defaults; format in dictation/hotkeys.py)
DEFAULT_PTT_KEY = "ctrl_r"                         # hold to dictate
DEFAULT_HOTKEY_TOGGLE_SESSION = "<ctrl>+<alt>+h"   # start/stop a session
DEFAULT_HOTKEY_TOGGLE_WINDOW = "<ctrl>+<alt>+l"    # show/hide the main window
DEFAULT_HOTKEY_TOGGLE_LIVE_TYPING = "<ctrl>+<alt>+t"  # live typing on/off

# UI
TRANSCRIPT_POLL_MS = 250  # Poll the session's transcript queue every 250ms
