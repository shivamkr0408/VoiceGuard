"""Module entrypoint enabling `python -m src.cli` execution.

Invariant: Delegates directly to `src.cli.main.main` and propagates its exit code.
"""

import sys

from src.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
