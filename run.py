"""Convenience launcher: `uv run python run.py`.

Handles `--probe-ocr` before importing Qt so PyInstaller frozen builds can run
isolated GPU health checks in a subprocess without launching the GUI.
"""

from __future__ import annotations

import json
import sys


def _main() -> None:
    if "--probe-ocr" in sys.argv[1:]:
        from hardsub_extractor.ocr_engine import _probe_ocr_in_process

        print("__PROBE_JSON__" + json.dumps(_probe_ocr_in_process()), flush=True)
        return

    from hardsub_extractor.gui.app import main

    main()


if __name__ == "__main__":
    _main()
