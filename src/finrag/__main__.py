"""Allow running FinRAG via `python -m finrag`."""

from __future__ import annotations

from finrag.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
