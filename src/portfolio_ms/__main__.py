"""Module entrypoint enabling ``python -m portfolio_ms``."""

from __future__ import annotations

import sys

from portfolio_ms.app.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
