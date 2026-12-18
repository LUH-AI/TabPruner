"""Entry point for the source checkout (editable installation)."""

from pathlib import Path
import sys


def main() -> None:
    # The experiment modules use the original script-style imports.
    source_dir = str(Path(__file__).resolve().parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    from .main import main as run

    run()


if __name__ == "__main__":
    main()
