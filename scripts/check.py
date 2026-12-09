"""Run every automated check: ruff, then each tests/test_*.py script.

Usage: python scripts/check.py   (needs requirements-dev.txt installed)

The same command runs in CI (.github/workflows/check.yml). Exits non-zero if
any check fails; every check runs even after a failure, so one run reports all
of them. Needs no GPU, audio device, or model: the manual_*_check.py scripts
are deliberately not included.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(name: str, args: list[str]) -> bool:
    print(f"=== {name}", flush=True)
    passed = subprocess.run(args, cwd=ROOT).returncode == 0
    print(f"=== {name}: {'PASS' if passed else 'FAIL'}\n", flush=True)
    return passed


def main() -> int:
    checks = [("ruff", [sys.executable, "-m", "ruff", "check", "."])]
    checks += [
        (test.name, [sys.executable, str(test)])
        for test in sorted((ROOT / "tests").glob("test_*.py"))
    ]
    failed = [name for name, args in checks if not _run(name, args)]
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print(f"All {len(checks)} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
