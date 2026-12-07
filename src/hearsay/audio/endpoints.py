"""Output endpoint detection: is the user on a headset or on speakers?

The default render endpoint's form factor decides it (Headphones/Headset ->
headset, anything else -> speakers). A headset's own microphone is the
capture endpoint sharing its container ID (the same physical device).

The route that follows from it:
- headset: use the headset's mic (overriding the configured mic), echo guard
  off — nothing from the speakers can bleed into the mic;
- speakers: use the configured mic (or the default), echo guard on.
"""

from __future__ import annotations

import ctypes
import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable

from hearsay.audio.devices import match_name
from hearsay.utils.threading_utils import StoppableThread

log = logging.getLogger(__name__)

HEADSET = "headset"
SPEAKERS = "speakers"

# Windows EndpointFormFactor values that put audio in the user's ears.
_FORM_FACTOR_HEADPHONES = 3
_FORM_FACTOR_HEADSET = 5
_HEADSET_FORM_FACTORS = {_FORM_FACTOR_HEADPHONES, _FORM_FACTOR_HEADSET}


@dataclass(frozen=True)
class OutputEndpoint:
    """What the default output device is. The default instance is the
    fallback used when detection fails: speakers, default mic."""

    kind: str = SPEAKERS
    name: str = ""          # render endpoint friendly name ("" = unknown)
    mic_name: str = ""      # the headset's own capture endpoint ("" = none found)
    bluetooth: bool = False
    endpoint_id: str = ""   # render endpoint ID; identifies the device across detections
    mics: tuple[str, ...] = ()  # active capture endpoints (empty = unknown)
    default_mic: str = ""   # the default capture endpoint ("" = unknown)

    @property
    def is_headset(self) -> bool:
        return self.kind == HEADSET


@dataclass(frozen=True)
class AudioRoute:
    """How capture should be set up for an output endpoint."""

    mic_name: str      # the mic to open ("" = system default)
    mic_label: str     # the mic as shown to the user (the default mic's real name)
    echo_guard: bool   # drop mic text that repeats overlapping system text
    badge: str         # main-window badge


def classify_output(form_factor: int | None, enumerator: str | None) -> tuple[str, bool]:
    """(kind, bluetooth) for a render endpoint's form factor and bus enumerator
    (e.g. "USB", "HDAUDIO", "BTHENUM"). Bluetooth only matters for a headset:
    its mic runs in low-quality hands-free mode."""
    if form_factor not in _HEADSET_FORM_FACTORS:
        return SPEAKERS, False
    return HEADSET, (enumerator or "").upper().startswith("BTH")


def plan_route(endpoint: OutputEndpoint, configured_mic: str) -> AudioRoute:
    """The mic, echo-guard setting and badge for *endpoint*.

    A configured mic that isn't plugged in (e.g. the headset's mic, chosen in
    Settings, after unplugging the headset) gives way to the default mic, so
    the window names the mic actually recording. With no mic list (detection
    failed) the configured mic is trusted.
    """
    if endpoint.is_headset:
        mic, echo_guard, badge = endpoint.mic_name or configured_mic, False, "🎧 Headset"
    else:
        mic, echo_guard, badge = configured_mic, True, "🔊 Speakers"
    if mic and endpoint.mics and match_name(mic, endpoint.mics) is None:
        mic = ""
    label = mic or endpoint.default_mic or "system default"
    return AudioRoute(mic_name=mic, mic_label=label, echo_guard=echo_guard, badge=badge)


# ── Watcher ────────────────────────────────────────────────────────────────

Detect = Callable[[], OutputEndpoint]
# Registers for device-change notifications, calling notify() on each;
# returns a function that unregisters.
Register = Callable[[Callable[[], None]], Callable[[], None]]


class EndpointWatcher(StoppableThread):
    """Detects the output endpoint at start, then again whenever Windows
    reports a device change, and reports real changes.

    Notifications come in bursts (one per device role, plus device
    added/state events), so they are debounced and re-detected once; a
    detection identical to the current one is not reported. A failed
    detection never raises: it falls back to speakers behaviour, which on an
    output that is already speakers means nothing to report.

    Args:
        detect: Reads the current default output (default: via pycaw/COM).
        on_change: Called on the watcher thread with each new endpoint.
        debounce_s: Quiet time after a notification before re-detecting.
        register: Hooks up device-change notifications (None = no
            notifications, e.g. tests that call notify() themselves).
        start_timeout_s: How long start() waits for the first detection; a
            later result is then reported through on_change.
    """

    def __init__(
        self,
        detect: Detect | None = None,
        on_change: Callable[[OutputEndpoint], None] | None = None,
        debounce_s: float = 0.5,
        register: Register | None = None,
        start_timeout_s: float = 5.0,
    ) -> None:
        super().__init__(name="EndpointWatcher")
        self._detect = detect or detect_output
        self._on_change = on_change
        self._debounce_s = debounce_s
        self._register = register
        self._start_timeout_s = start_timeout_s
        self._pending = threading.Event()
        self._current = OutputEndpoint()
        # Guards the hand-over of the first detection: returned by start(),
        # or — if start() stopped waiting — reported through on_change.
        self._first_lock = threading.Lock()
        self._first_done = False
        self._start_gave_up = False
        self._first_ready = threading.Event()

    def start(self) -> OutputEndpoint:  # type: ignore[override]
        """Start watching; returns the initial detection (speakers on failure,
        or if detection takes longer than start_timeout_s — its result then
        arrives through on_change)."""
        super().start()
        self._first_ready.wait(timeout=self._start_timeout_s)
        with self._first_lock:
            if not self._first_done:
                self._start_gave_up = True
                log.warning("Output endpoint detection is slow; assuming speakers for now")
                return OutputEndpoint()
            return self._current

    def stop(self) -> None:
        super().stop()
        self._pending.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=2.0)

    def notify(self) -> None:
        """A device changed (any thread, including COM callback threads)."""
        self._pending.set()

    def run(self) -> None:
        com = _com_initialize()
        unregister: Callable[[], None] | None = None
        try:
            first = self._safe_detect(fallback=OutputEndpoint())
            with self._first_lock:
                self._first_done = True
                late = self._start_gave_up
                self._current = OutputEndpoint() if late else first
            self._first_ready.set()
            if late:
                self._report(first)
            if self._register is not None:
                try:
                    unregister = self._register(self.notify)
                except Exception:
                    log.warning("Can't listen for audio device changes; output is "
                                "detected at startup only", exc_info=True)
            while not self.stopped():
                self._pending.wait()
                if self.stopped():
                    break
                # Let the burst settle, then detect once.
                while self._pending.is_set() and not self.stopped():
                    self._pending.clear()
                    if self.wait(timeout=self._debounce_s):
                        break
                if self.stopped():
                    break
                self._redetect()
        finally:
            self._first_ready.set()
            if unregister is not None:
                try:
                    unregister()
                except Exception:
                    log.debug("Unregistering device notifications failed", exc_info=True)
            if com:
                _com_uninitialize()

    def _redetect(self) -> None:
        previous = self._current
        # A failed detection on speakers changes nothing; on a headset it
        # falls back to speakers behaviour.
        fallback = previous if not previous.is_headset else OutputEndpoint()
        self._report(self._safe_detect(fallback=fallback))

    def _report(self, endpoint: OutputEndpoint) -> None:
        """Make *endpoint* current and call on_change, unless nothing changed."""
        if endpoint == self._current:
            return
        self._current = endpoint
        log.info("Default output changed: %s", describe(endpoint))
        if self._on_change is not None:
            try:
                self._on_change(endpoint)
            except Exception:
                log.error("Output-change handler failed", exc_info=True)

    def _safe_detect(self, fallback: OutputEndpoint) -> OutputEndpoint:
        try:
            return self._detect()
        except Exception:
            log.warning("Output endpoint detection failed; using speakers behaviour",
                        exc_info=True)
            return fallback


def describe(endpoint: OutputEndpoint) -> str:
    """One log-friendly line for an endpoint."""
    if not endpoint.is_headset:
        return f"speakers ({endpoint.name or 'unknown'})"
    return (f"{'Bluetooth ' if endpoint.bluetooth else ''}headset ({endpoint.name}), "
            f"mic: {endpoint.mic_name or 'none found'}")


# ── Windows Core Audio (pycaw / comtypes) ───────────────────────────────────

_E_RENDER, _E_CAPTURE = 0, 1
_E_MULTIMEDIA, _E_COMMUNICATIONS = 1, 2
_DEVICE_STATE_ACTIVE = 1
_STGM_READ = 0
_VT_CLSID = 72
# Integrated devices (onboard speakers, mic array, combo jack) share this
# "no container" ID, so it can't tie a headset to its mic on its own.
_NULL_CONTAINER = "{00000000-0000-0000-FFFF-FFFFFFFFFFFF}"

_PKEY_FRIENDLY_NAME = ("{A45C254E-DF1C-4EFD-8020-67D146A850E0}", 14)
_PKEY_ENUMERATOR_NAME = ("{A45C254E-DF1C-4EFD-8020-67D146A850E0}", 24)
_PKEY_CONTAINER_ID = ("{8C7ED206-3F8A-4827-B3AB-AE9E1FAEFC6C}", 2)
_PKEY_FORM_FACTOR = ("{1DA5D803-D492-4EDD-8C23-E0C0FFEE7F0E}", 0)


def _com_initialize() -> bool:
    """Join this thread to the multithreaded COM apartment. True if it must
    be balanced with _com_uninitialize()."""
    try:
        import comtypes
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        return True
    except Exception:
        log.debug("COM initialisation failed (already initialised differently?)", exc_info=True)
        return False


def _com_uninitialize() -> None:
    try:
        import comtypes
        comtypes.CoUninitialize()
    except Exception:
        log.debug("COM uninitialisation failed", exc_info=True)


def _read_property(store: Any, key: tuple[str, int]) -> Any:
    """One value from an endpoint's property store (str, int, GUID string or None)."""
    from comtypes import GUID
    from pycaw.api.mmdeviceapi.depend.structures import PROPERTYKEY

    pkey = PROPERTYKEY()
    pkey.fmtid = GUID(key[0])
    pkey.pid = key[1]
    value = store.GetValue(pkey)
    try:
        if value.vt == _VT_CLSID:
            # pycaw leaves VT_CLSID undecoded: the union holds a CLSID pointer.
            ptr = ctypes.cast(ctypes.addressof(value.union), ctypes.POINTER(ctypes.c_void_p))[0]
            return str(GUID.from_address(ptr)).upper() if ptr else None
        return value.GetValue()
    finally:
        value.clear()


def _endpoint_props(device: Any) -> dict[str, Any]:
    store = device.OpenPropertyStore(_STGM_READ)
    props: dict[str, Any] = {}
    for name, key in (("name", _PKEY_FRIENDLY_NAME), ("enumerator", _PKEY_ENUMERATOR_NAME),
                      ("container", _PKEY_CONTAINER_ID), ("form_factor", _PKEY_FORM_FACTOR)):
        try:
            props[name] = _read_property(store, key)
        except Exception:
            props[name] = None
    return props


def _active_mics(enumerator: Any) -> list[dict[str, Any]]:
    """Properties of every active capture endpoint that has a name."""
    collection = enumerator.EnumAudioEndpoints(_E_CAPTURE, _DEVICE_STATE_ACTIVE)
    mics = [_endpoint_props(collection.Item(i)) for i in range(collection.GetCount())]
    return [props for props in mics if props["name"]]


def _default_mic(enumerator: Any) -> str:
    try:
        device = enumerator.GetDefaultAudioEndpoint(_E_CAPTURE, _E_MULTIMEDIA)
        return _endpoint_props(device)["name"] or ""
    except Exception:
        return ""  # no capture device at all


def _headset_mic(mics: list[dict[str, Any]], container: str | None) -> str:
    """Friendly name of the active capture endpoint in the headset's container."""
    if not container:
        return ""
    matches = [props for props in mics if props["container"] == container]
    # Prefer a capture endpoint that is itself a headset mic; on the shared
    # integrated-device container nothing else is trustworthy.
    for props in matches:
        if props["form_factor"] == _FORM_FACTOR_HEADSET:
            return props["name"]
    if container == _NULL_CONTAINER or not matches:
        return ""
    return matches[0]["name"]


def detect_output() -> OutputEndpoint:
    """Read the default output endpoint via Core Audio. COM must be
    initialised on the calling thread. Raises on failure."""
    from pycaw.pycaw import AudioUtilities

    enumerator = AudioUtilities.GetDeviceEnumerator()
    device = enumerator.GetDefaultAudioEndpoint(_E_RENDER, _E_MULTIMEDIA)
    props = _endpoint_props(device)
    kind, bluetooth = classify_output(props["form_factor"], props["enumerator"])
    mics = _active_mics(enumerator)
    mic = _headset_mic(mics, props["container"]) if kind == HEADSET else ""
    return OutputEndpoint(
        kind=kind,
        name=props["name"] or "",
        mic_name=mic,
        bluetooth=bluetooth,
        endpoint_id=device.GetId() or "",
        mics=tuple(sorted(m["name"] for m in mics)),
        default_mic=_default_mic(enumerator),
    )


def register_device_changes(notify: Callable[[], None]) -> Callable[[], None]:
    """Call *notify* on default-output changes and device arrivals/removals
    (a headset's mic can appear a moment after its output). COM must be
    initialised on the calling thread. Returns an unregister function."""
    from pycaw.callbacks import MMNotificationClient
    from pycaw.pycaw import AudioUtilities

    def safe_notify() -> None:
        try:
            notify()
        except Exception:
            log.debug("Device-change notify failed", exc_info=True)

    class _Client(MMNotificationClient):
        def on_default_device_changed(self, flow, flow_id, role, role_id, default_device_id):
            if flow_id == _E_RENDER and role_id != _E_COMMUNICATIONS:
                safe_notify()

        def on_device_added(self, added_device_id):
            safe_notify()

        def on_device_removed(self, removed_device_id):
            safe_notify()

        def on_device_state_changed(self, device_id, new_state, new_state_id):
            safe_notify()

    enumerator = AudioUtilities.GetDeviceEnumerator()
    client = _Client()
    enumerator.RegisterEndpointNotificationCallback(client)

    def unregister() -> None:
        enumerator.UnregisterEndpointNotificationCallback(client)

    return unregister
