#!/usr/bin/env python3
"""Entry script for Gemma Station (also the PyInstaller and Linux AppImage entry point)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gemma_station.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
