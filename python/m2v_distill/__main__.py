"""CLI entry point for `python -m m2v_distill`."""

from __future__ import annotations

import sys

from m2v_distill.cli import main

if __name__ == "__main__":
    sys.exit(main())
