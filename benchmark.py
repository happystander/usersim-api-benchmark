#!/usr/bin/env python3
"""Run directly from a checkout without installing dependencies."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from usersim_eval.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
