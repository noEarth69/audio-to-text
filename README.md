# Hearsay

[![Release](https://img.shields.io/github/v/release/noEarth69/audio-to-text?label=release&color=1a73e8)](https://github.com/noEarth69/audio-to-text/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/noEarth69/audio-to-text/total?color=1a73e8)](https://github.com/noEarth69/audio-to-text/releases)
[![License: MIT](https://img.shields.io/github/license/noEarth69/audio-to-text?color=green)](LICENSE)
[![Platform: Windows](https://img.shields.io/badge/platform-Windows-0078D6)](https://github.com/noEarth69/audio-to-text/releases/latest)

**Windows desktop app that records system audio and/or microphone input and transcribes it in real-time using OpenAI's open-source Whisper model running locally.**

No API calls, no cloud services -- everything runs on your machine.

---

## Features

- **System audio capture** -- record what your speakers play (YouTube, Teams, podcasts, etc.) via WASAPI loopback
- **Microphone capture** -- record from your mic, or capture both sources together
- **Speaker-source labels** -- transcripts mark every switch between **Remote** (system audio) and **Local** (microphone) speech with a bold label, so conversations read like a dialogue
- **Main window** -- Start/Stop button, audio source selector, Live typing switch, and a live transcript that fills in as you record
- **Push-to-talk dictation** -- hold **Right Ctrl** in any application, speak, release: the text is pasted at your cursor
- **Live typing** -- types what your speakers play (a video, a call, a lecture) into whichever window has focus, one finished sentence at a time, with or without a recording session
- **Global hotkeys** -- **Ctrl+Alt+H** starts/stops a session, **Ctrl+Alt+L** shows/hides the window, and **Ctrl+Alt+T** turns live typing on/off from any application; all hotkeys can be changed in Settings
- **Local AI** -- uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2), no internet required after model download
- **GPU + CPU** -- auto-detects NVIDIA GPU; works on CPU with INT8 quantization
- **Markdown output** -- date-stamped `.md` transcripts saved to your chosen directory
- **System tray app** -- closing the window hides it to the tray; right-click the icon to start/stop recording or show the window again
- **First-run wizard** -- detects hardware, downloads the right model, configures everything
- **Windows installer** -- appears in Add/Remove Programs, Start Menu shortcut, clean uninstall

## Quick Start

### From source

```bash
# Clone the repo
git clone https://github.com/noEarth69/audio-to-text.git
cd audio-to-text

# Install dependencies
pip install -r requirements.txt

# Run
python -m hearsay
```

To run the automated checks (lint and tests, no audio hardware needed; CI runs the same): `pip install -r requirements-dev.txt`, then `python scripts/check.py`.

On first launch, the setup wizard walks you through:
1. Hardware detection (GPU vs CPU)
2. Audio source selection
3. Output directory
4. Model download

After setup, the Hearsay main window opens. Pick a source and press **Start** to record; closing the window hides it to the system tray.

### Installed version

Download the latest installer from the [Releases](https://github.com/noEarth69/audio-to-text/releases) page and run `HearsaySetup.exe`. The app appears in your Start Menu and Add/Remove Programs.

### Silent install (RMM / SCCM / Intune)

```
HearsaySetup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART
```

Installs to `C:\Program Files\Hearsay` for all users. Hearsay starts automatically at login. To skip auto-start:

```
HearsaySetup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /TASKS=""
```

Uninstall silently:

```
"C:\Program Files\Hearsay\unins000.exe" /VERYSILENT
```

## Usage

1. The main window opens when Hearsay starts (or right-click the tray icon > **Show window**)
2. Choose a source -- **System**, **Mic**, or **Both** -- and press **Start** (or use the tray menu: **Start Recording** > **System Audio**, **Microphone**, or **Both**)
3. Audio is transcribed as you record, one utterance at a time -- text appears shortly after each speaker pauses (at least every ~15 s for a non-stop speaker), as paragraphs in the window's live transcript -- a new `[m:ss]` time and **Remote**/**Local** tag starts a paragraph when the other side speaks or after a pause of 2 s or more; the status line shows the model, compute device, and microphone
4. Press **Stop** (or **Stop Recording** in the tray) when done -- a timestamped `.md` file is saved to your output directory

Closing the window hides it to the tray; recording continues. Start/Stop in the window and the tray control the same session, and the source can't be changed while recording.

In **Both** mode each source is transcribed separately and labeled (**Remote** for system audio, **Local** for your mic). Headphones give the cleanest separation; on speakers, Hearsay automatically filters the microphone's echo of remote speech (see [Headset or speakers](#headset-or-speakers)). While someone is speaking, their words so far appear greyed at the end of their paragraph (updated about once a second) and turn into the final text when they pause. Greyed text is never saved to the transcript.

### Headset or speakers

Hearsay checks whether Windows' default output is a headset (or headphones) or speakers, at startup and whenever the default output changes, and shows a 🎧 **Headset** or 🔊 **Speakers** badge next to the active mic in the main window.

- **Headset:** Hearsay records from the headset's own microphone, overriding the mic chosen in Settings, and turns the echo filter off -- nothing from the speakers can reach your mic, so if you repeat words the remote side just said, they are kept.
- **Speakers:** Hearsay records from the mic chosen in Settings (or the Windows default) and filters the mic's echo of remote speech.
- **Plugging in or unplugging a headset mid-session:** the session keeps recording. The mic switches over (about a one-second gap), system-audio capture follows the new default output, the echo filter follows the new setup, and a tray notification and the window's status line say what changed. (If you chose a specific system-audio device in Settings, it stays on that device.)
- **Bluetooth headsets** work the same way. The first time one is detected, Hearsay explains in a notification that Windows switches a Bluetooth headset to hands-free mode while its mic is in use, which lowers audio quality and transcription accuracy.
- If detection isn't possible, Hearsay behaves as on speakers.

### Push-to-talk dictation

Hold **Right Ctrl** (the default push-to-talk key; see [Hotkeys](#hotkeys)) anywhere in Windows, speak, and release. Hearsay transcribes what you said and pastes it at the cursor of the focused window (Notepad, a browser text field, chat, email...), followed by a single space so consecutive dictations flow together. The half-second before you pressed the key is included, so your first word isn't clipped.

- A tap shorter than 0.3 s is ignored, and pressing any other key while the push-to-talk key is held (e.g. **Ctrl+C** with the default Right Ctrl) cancels the dictation, so normal shortcuts keep working.
- Pasting goes through the clipboard; your previous clipboard text is restored right afterwards (non-text clipboard content such as an image is not preserved). Nothing is pasted when nothing was heard.
- The main window shows a red **Dictating** dot while the key is held, then "transcribing..." until the text arrives; each dictation is also listed in the window's **Dictation** history, in case it pasted into the wrong place.
- Dictation outside a session is never written to disk.
- **During a recording session** push-to-talk still pastes at your cursor, and the dictation is also written to the session transcript as **Local**, marked *(dictated)*, in time order with the rest of the conversation. While the push-to-talk key is held, your microphone isn't transcribed a second time as ordinary Local speech; system audio keeps being transcribed normally.
- **Release mic when idle** (Settings > Microphone, off by default) keeps the microphone closed except during push-to-talk or a session. The mic then opens when you press the push-to-talk key, so the very start of a dictation may be clipped.

### Live typing

Live typing types system audio -- never your microphone -- into whichever window has focus, as ordinary keystrokes. Turn it on with the **Live typing** switch in the main window, **Ctrl+Alt+T** (see [Hotkeys](#hotkeys)), or the **Live typing** item in the tray menu. All three always show the same state, and every change shows a tray notification. Then click into the window you want the text in (Notepad, a chat box, a document...).

- Each utterance is typed once the speaker pauses (at least every ~15 s for a non-stop speaker), into whichever window has focus at that moment, so the text follows you between apps. Text already typed is never rewritten.
- An utterance that has started typing is always typed to the end, so no half-typed fragment is left behind (unless Hearsay quits mid-utterance). Only utterances that haven't started yet can be dropped.
- Live typing never presses Enter, so it can't send a chat message, submit a form, or run a terminal command. Line breaks and tabs become spaces, and each utterance ends with a single space. Any language and characters Whisper produces (accents, CJK, emoji) are typed as-is.
- Text goes out as keystrokes, not through the clipboard, and can't trigger Hearsay's own hotkeys or push-to-talk.
- It works without a recording session. What it hears shows up in the main window's live transcript as **Remote**, but nothing is written to disk.
- **During a System session** it keeps typing from the session, and the transcript holds only speech from after the session started. When the session stops, live typing carries on.
- **Starting a Mic or Both session** switches it off with a notice, and it stays off afterwards. It can't be turned on during such a session, so your own voice is never typed live.
- **Push-to-talk wins:** while you hold the push-to-talk key, only your dictation is pasted. System speech that overlaps the hold, even partly, is dropped unless it had already started typing. An utterance that was mid-typing when you pressed finishes after you release, before the paste. Speech that ended before you pressed the key is still typed, and typing resumes after the paste.
- It is always off when Hearsay starts. If you turn it on while the model is still loading, the status line says *Live typing waits for the model…* and typing starts once it loads. If system-audio capture fails, it switches off with a notice.
- Logs record only how many characters were typed, never the words.

Known limits:

- **Windows running as administrator get nothing, and no error is shown.** Windows blocks typed input from a normal app into an elevated one.
- **Live typing doesn't warn when it hears nothing.** System audio is silent whenever nothing is playing, so outside a session silence isn't treated as a problem. If nothing gets typed, check that the right output device is selected and not muted. (A System session still warns when it captures no audio.)
- **Holding a key delays typing.** Typing waits until no key is held, so it never mixes with your own keystrokes or shortcuts, then catches up in order.
- **Nothing is typed while a Hearsay window has focus.** Speech that arrives then is dropped, not saved for later. An utterance already part-typed pauses instead, and the rest is typed into whichever window has focus next.
- **There's a gap of about 1 s at System session start and stop**, while capture hands over. The utterance in progress at that moment is cut.
- **Push-to-talk drops overlapping system speech.** Anything said on the system side while you hold the key is not typed, unless it had already started typing.
- **Switching live typing off finishes the current utterance first.** Text can keep typing for a few seconds (at most one utterance) after you turn it off.
- **A paste waits at most 10 s for an utterance being typed.** If it is still unfinished then (say, a key is held down), the paste goes ahead and lands inside it.
- **Typing pauses until a dictation is pasted.** On CPU, a long dictation can hold live typing back for a while, because typing waits for the dictation to be transcribed. As a safety net, typing resumes if the transcription takes over 5 minutes, or if the paste hasn't happened 20 s after transcription. The paste could then land inside a system utterance being typed.
- **An older system utterance can land after a dictation.** If it finishes transcribing after the dictation's paste, it is typed after the pasted text.
- **A System session's last utterance can land after newer speech.** Queued utterances are typed in the order they were spoken. But if newer speech has already started typing when the session's last utterance finishes transcribing (likeliest on CPU), that last utterance is typed after it.

### Hotkeys

These work while any other application has focus:

| Hotkey | Action |
|--------|--------|
| **Right Ctrl** (hold) | Push-to-talk dictation |
| **Ctrl+Alt+H** | Start / stop a session (same as the window's Start/Stop; uses the source selected in the window) |
| **Ctrl+Alt+L** | Show / hide the main window (a window hidden behind other apps is brought to the front) |
| **Ctrl+Alt+T** | Live typing on / off (same as the window's Live typing switch and the tray item) |

Upgrading from a version without live typing keeps your hotkeys. If one of them is already Ctrl+Alt+T, live typing gets the first free one of **Ctrl+Alt+Shift+T**, **Ctrl+Alt+Y** or **Ctrl+Alt+Shift+Y** instead, and a one-time notification tells you which.

To change one, open **Settings > Hotkeys**, click its field, and press the new key or combination (**Esc** cancels). The change takes effect when you press **Save** -- no restart needed. Push-to-talk needs a key that types nothing while held: Right/Left Ctrl, Alt or Shift, an F-key, Pause, Scroll Lock, Insert or Menu. Combinations need two modifiers (e.g. Ctrl+Alt, Ctrl+Shift) so they don't double as an app shortcut like Ctrl+C or Alt+F4; Windows-key combinations, Ctrl+Alt+Del and Ctrl+Shift+Esc are refused, as is a binding another hotkey already uses. Hotkeys are observed, not swallowed, so the focused app sees the keys too. **Left Ctrl + Right Alt** counts as AltGr (it is on many keyboard layouts), not as Ctrl+Alt -- use Left Alt or Right Ctrl for Ctrl+Alt combinations.

## Hardware Requirements

| Setup | Recommended Model | Speed |
|-------|-------------------|-------|
| NVIDIA GPU (6+ GB VRAM) | `turbo` (float16) | ~8x real-time |
| NVIDIA GPU (4 GB VRAM) | `small.en` (float16) | ~4x real-time |
| CPU only | `small.en` (int8) | ~1x real-time |

On CPU (~1x real-time) the live transcript can fall behind during long stretches of speech.

**Beam size** (Settings): `1` is greedy decoding (fastest), larger values search more candidates for slightly better accuracy at some extra latency. The default is 5. A change applies to the next transcription job -- no restart needed.

To compare models and beam sizes on your own hardware, run the benchmark from the project venv:

```bash
python scripts/benchmark_models.py              # add --record 30 to include your own voice, --distil for distil-large-v3
```

It synthesizes reference speech to WAV with Windows speech synthesis (never played aloud), cuts it into 3 s / 8 s / 15 s utterances (clean and with pink noise mixed in at 10 dB / 0 dB SNR), and prints load time, median/p90 latency, WER, and peak VRAM for `small.en`, `medium.en`, and `turbo` (CUDA float16, beam 1 and 5) plus `small.en` on CPU int8. It refuses to run while a Hearsay session is recording.

## Project Structure

```
src/hearsay/
├── __init__.py              # Version string
├── __main__.py              # Entry point
├── app.py                   # Application orchestrator
├── config.py                # AppConfig + ConfigManager (JSON in %APPDATA%)
├── constants.py             # App name, model table, defaults
├── dictation/
│   ├── push_to_talk.py      # PttStateMachine, DictationController, Dictation, DictationJob
│   ├── hotkeys.py           # Hotkey bindings, KeyRouter (PTT / combos / capture), pynput listener
│   ├── paster.py            # Clipboard save / Ctrl+V / restore paste
│   ├── live_typer.py        # LiveTyper: types finished system-audio utterances into the focused window
│   └── keyboard_output.py   # Win32 Unicode SendInput, key-held sweep, foreground-process check
├── audio/
│   ├── devices.py           # Enumerate loopback + mic devices
│   ├── endpoints.py         # Headset vs speakers detection, device-change watcher (pycaw)
│   ├── mic_service.py       # App-lifetime mic stream, fanned out to subscribers
│   ├── recorder.py          # AudioRecorder thread (per session, and live typing's standalone capture)
│   ├── segmenter.py         # UtteranceSegmenter: Silero VAD, cuts speech at pauses
│   └── resampler.py         # Resample to 16kHz mono float32
├── transcription/
│   ├── gpu_detect.py        # Detect CUDA, recommend model
│   ├── model_manager.py     # Download and cache Whisper models
│   ├── engine.py            # TranscriptionEngine (faster-whisper)
│   └── worker.py            # App-lifetime TranscriptionWorker (model loaded once)
├── output/
│   ├── formatter.py         # Timestamps, shared paragraph breaks
│   ├── live_layout.py       # Live view: paragraphs + greyed in-progress text
│   └── markdown_writer.py   # Write .md transcripts
├── ui/
│   ├── tray.py              # System tray icon (pystray)
│   ├── wizard.py            # First-run setup wizard
│   ├── main_window.py       # Main window (Start/Stop, source, Live typing, status, live transcript, dictation)
│   ├── about_window.py      # About dialog
│   ├── settings_window.py   # Settings editor (incl. press-a-key hotkey fields)
│   ├── foreground.py        # Win32 foreground check / bring-to-front
│   ├── window_icon.py       # Title-bar icon helper (Hearsay logo)
│   ├── icons.py             # Programmatic icon generation
│   └── theme.py             # customtkinter theme
└── utils/
    ├── paths.py             # %APPDATA%\Hearsay directories
    ├── logging_setup.py     # File + console logging
    ├── single_instance.py   # One running copy; a relaunch shows its window
    └── threading_utils.py   # StoppableThread, safe_after
```

## Building

### Prerequisites

1. **Python 3.11+ (64-bit)** -- the installer packages x64-only builds
2. **Project dependencies:** `pip install -r requirements.txt`
3. **PyInstaller:** `pip install pyinstaller`
   - **Optional, for a GPU-capable build:** `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` before building. The spec bundles their DLLs (the installer grows to ~1.5 GB); without them the build is CPU-only.
4. **Inno Setup 6+:** `winget install JRSoftware.InnoSetup`

### Build steps

```bash
# 1. Bundle the app with PyInstaller (output in dist\Hearsay\)
build.bat

# 2. Compile the Windows installer (winget does not add ISCC to PATH)
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer.iss
```

The installer is written to `installer_output\HearsaySetup.exe`.

The PyInstaller bundle is defined by `Hearsay.spec`; `build.bat` is a thin wrapper around it. Edit the spec to change bundled data, hidden imports, or the icon.

### Releasing

See [RELEASING.md](RELEASING.md) for instructions on creating GitHub releases with the installer attached. This is a reference for the author and LLM when updating the application.

## Tech Stack

- **Python 3.11+**
- **faster-whisper** -- CTranslate2-based Whisper inference
- **PyAudioWPatch** -- WASAPI loopback recording
- **sounddevice** -- Microphone capture
- **customtkinter** -- Modern UI
- **pystray + Pillow** -- System tray
- **pynput** -- Global push-to-talk key and Ctrl+V
- **pycaw + comtypes** -- Headset/speakers detection (Windows Core Audio)
- **PyInstaller + Inno Setup** -- Build and install

## Contact

Robert Parks<br>
[raparks.com](https://raparks.com/)

## License

MIT -- free to use, modify, and distribute for any purpose (personal or commercial). See [LICENSE](LICENSE) for full text.
