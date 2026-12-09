"""Fast logic tests for the setup wizard's GPU detection (issue #34).

No Tk display, no GPU: the wizard's methods run on a stub object with fake
widgets, a fake detect_gpu, and a fake thread, and Tk's `after` queue is a
list the test drains to play the Tk thread:

    python tests/test_wizard_gpu.py

Covers: the detection thread only computes the result and hands it to one
Tk-thread callback, which stores it and applies model, compute type and
device together; label updates are skipped once the welcome widgets are
gone; Next stays disabled on the welcome screen until detection finishes,
and returning to the welcome screen reuses the result instead of detecting
again; a detection that raises keeps the default model and still enables Next.
"""
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hearsay.transcription.gpu_detect import GPUInfo  # noqa: E402
from hearsay.ui import wizard  # noqa: E402
from hearsay.ui.wizard import SetupWizard  # noqa: E402

FAILURES = []


def check(cond, msg):
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {msg}")
    if not cond:
        FAILURES.append(msg)


GPU = GPUInfo(
    cuda_available=True,
    gpu_name="Test GPU",
    vram_gb=8.0,
    recommended_model="large-v3-turbo",
    recommended_compute="float16",
    recommended_device="cuda",
)


class FakeWidget:
    """Records configure() calls; `alive` controls winfo_exists()."""

    def __init__(self, *args, **kwargs):
        self.options = dict(kwargs)
        self.alive = True

    def configure(self, **kwargs):
        if not self.alive:
            raise RuntimeError("invalid command name (widget destroyed)")
        self.options.update(kwargs)

    def pack(self, *args, **kwargs):
        pass

    def winfo_exists(self):
        return self.alive


class FakeThread:
    started = []

    def __init__(self, target, daemon=None, name=None):
        self.target = target

    def start(self):
        FakeThread.started.append(self.target)


class StubWizard:
    """Stands in for SetupWizard: its methods, fake Tk underneath."""

    def __init__(self):
        self._config = SimpleNamespace(
            model_name="default-model", compute_type="int8", device="cpu"
        )
        self._gpu_info = None
        self._current_screen = 0
        self._container = FakeWidget()
        self._next_btn = FakeWidget()
        self.scheduled = []  # Tk's after() queue
        self.alive = True

    def __getattr__(self, name):
        attr = getattr(SetupWizard, name)
        return attr.__get__(self) if inspect.isfunction(attr) else attr

    def after(self, ms, func, *args):
        self.scheduled.append((func, args))

    def winfo_exists(self):
        return self.alive

    def run_tk(self):
        while self.scheduled:
            func, args = self.scheduled.pop(0)
            func(*args)


def config_tuple(w):
    return (w._config.model_name, w._config.compute_type, w._config.device)


def wizard_with_labels():
    w = StubWizard()
    w._gpu_label = FakeWidget()
    w._rec_label = FakeWidget()
    return w


def run_tk_cleanly(w):
    """Drain the Tk queue; True if no callback raised."""
    try:
        w.run_tk()
        return True
    except Exception as exc:  # a real destroyed widget raises TclError
        print(f"    callback raised {exc!r}")
        return False


wizard.detect_gpu = lambda: GPU
wizard.ctk.CTkLabel = FakeWidget
wizard.threading = SimpleNamespace(Thread=FakeThread)


print("Detection thread hands its result to the Tk thread")
w = wizard_with_labels()
w._detect_gpu_bg()  # as the WizardGpuDetect thread
check(w._gpu_info is None, "worker thread does not store _gpu_info")
check(
    config_tuple(w) == ("default-model", "int8", "cpu"),
    "worker thread does not write config",
)
check(len(w.scheduled) == 1, "worker schedules exactly one Tk callback")
w.run_tk()
check(w._gpu_info is GPU, "Tk callback stores _gpu_info")
check(
    config_tuple(w) == ("large-v3-turbo", "float16", "cuda"),
    "Tk callback applies model, compute type and device",
)
check(
    "Test GPU" in w._gpu_label.options.get("text", ""),
    "hardware label shows the detected GPU",
)
check(
    "large-v3-turbo" in w._rec_label.options.get("text", ""),
    "recommendation label shows the recommended model",
)


print("Result arriving after the welcome widgets are gone")
w = wizard_with_labels()
w._detect_gpu_bg()
w._gpu_label.alive = False
w._rec_label.alive = False
check(run_tk_cleanly(w), "callback runs without error")
check("text" not in w._gpu_label.options, "destroyed hardware label untouched")
check("text" not in w._rec_label.options, "destroyed recommendation label untouched")
check(
    config_tuple(w) == ("large-v3-turbo", "float16", "cuda"),
    "config is still applied",
)


print("Next waits for detection on the welcome screen")
FakeThread.started.clear()
w = StubWizard()
w._screen_welcome()
check(len(FakeThread.started) == 1, "welcome screen starts detection")
check(w._next_btn.options.get("state") == "disabled", "Next disabled while detecting")
FakeThread.started[0]()  # the detection thread runs
check(w._next_btn.options.get("state") == "disabled", "Next still disabled before Tk callback")
w.run_tk()
check(w._next_btn.options.get("state") == "normal", "Next enabled once the result is applied")

print("Returning to the welcome screen reuses the result")
w._screen_welcome()
check(len(FakeThread.started) == 1, "no second detection")
check(w._next_btn.options.get("state") == "normal", "Next enabled immediately")
check("Test GPU" in w._gpu_label.options.get("text", ""), "hardware label shows the stored result")
check(
    "large-v3-turbo" in w._rec_label.options.get("text", ""),
    "recommendation label shows the stored result",
)

print("Result arriving after the wizard was closed")
FakeThread.started.clear()
w = StubWizard()
w._screen_welcome()
FakeThread.started[0]()
for widget in (w._next_btn, w._gpu_label, w._rec_label):
    widget.alive = False
check(run_tk_cleanly(w), "callback skips the destroyed Next button")

print("Detection that raises still lets the user continue")


def broken_detect():
    raise RuntimeError("detection blew up")


wizard.detect_gpu = broken_detect
FakeThread.started.clear()
w = StubWizard()
w._screen_welcome()
FakeThread.started[0]()
check(run_tk_cleanly(w), "failure callback runs without error")
check(w._next_btn.options.get("state") == "normal", "Next enabled after a failed detection")
check(config_tuple(w) == ("default-model", "int8", "cpu"), "config keeps its defaults")
check(
    "failed" in w._gpu_label.options.get("text", "").lower(),
    "hardware label reports the failure",
)
wizard.detect_gpu = lambda: GPU

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURE(S):")
    for f in FAILURES:
        print(" -", f)
    sys.exit(1)
print("ALL CHECKS PASSED")
