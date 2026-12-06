#!/usr/bin/env python3
"""One-command entry point: `python run.py` runs the end-to-end demo.

Extra arguments are forwarded, e.g. `python run.py --serve` also starts the
dashboard. Equivalent to `python -m voxwarden demo` with `src/` on the path.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from voxwarden.cli import main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0].startswith("-"):
        args = ["demo", *args]
    sys.exit(main(args))
