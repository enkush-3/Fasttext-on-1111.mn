"""Thin root entrypoint forwarding to src.main."""

from src.main import _run, main
from src.utils.io import MODELS, ROOT

if __name__ == "__main__":
    raise SystemExit(main())
