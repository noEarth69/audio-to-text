# Coding standards

Rules a reviewer checks a change against. Each is a judgement call that tooling can't make; `python scripts/check.py` covers lint and tests.

## Threads

Long-lived background loops subclass `StoppableThread`; one-off workers may use a named `threading.Thread`. UI updates from any non-Tk thread go through `safe_after` (both in `utils/threading_utils.py`).

## Docs stay consistent

A change that alters behaviour, setup, or the build fixes the drift in the same pass across `README.md` (including its `src/` file tree), `RELEASING.md`, and `CLAUDE.md`.

## Known limits reach the README

A known limit recorded anywhere (an issue's closing comment, a commit message, a docstring) also appears in the README section for that feature, so users learn of it without reading the tracker.
