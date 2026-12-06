"""Entry point for Hearsay: python -m hearsay"""

import os
import sys


def _expose_bundled_dlls() -> None:
    """Make bundled CUDA DLLs (cuBLAS/cuDNN) findable in a frozen build.

    ctranslate2 loads them lazily with a plain LoadLibrary, which searches
    PATH but not Python's add_dll_directory() entries.
    """
    base = getattr(sys, "_MEIPASS", None)
    if base:
        os.environ["PATH"] = base + os.pathsep + os.environ.get("PATH", "")


def main() -> None:
    _expose_bundled_dlls()
    from hearsay.utils.logging_setup import setup_logging

    setup_logging()

    from hearsay.app import HearsayApp

    app = HearsayApp()
    app.run()


if __name__ == "__main__":
    main()
