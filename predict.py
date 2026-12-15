"""Thin root prediction entrypoint forwarding to src.predict.predictor."""

from src.predict.predictor import main

if __name__ == "__main__":
    raise SystemExit(main())
