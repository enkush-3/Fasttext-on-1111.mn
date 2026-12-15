"""Run-scoped UTF-8 logging writing run.log and error.log in Mongolian local time."""

from contextlib import contextmanager
from datetime import datetime
import logging
from pathlib import Path
import sys

from src.utils.io import job_lock
from src.utils.run_context import LOCAL_TIMEZONE


def _build_formatter() -> logging.Formatter:
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    formatter.converter = lambda ts: datetime.fromtimestamp(ts, LOCAL_TIMEZONE).timetuple()
    return formatter


@contextmanager
def run_logging(log_dir: Path, *, logger_name: str = "research"):
    """Attach stderr + run.log (INFO+) + error.log (ERROR+) to a numbered run log folder."""
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    run_log = directory / "run.log"
    error_log = directory / "error.log"
    run_log.touch(exist_ok=True)
    error_log.touch(exist_ok=True)

    names = (logger_name, "src") if logger_name == "research" else (logger_name,)
    loggers = [logging.getLogger(name) for name in names]
    previous = [(lg.level, lg.propagate) for lg in loggers]
    formatter = _build_formatter()

    handlers: list[logging.Handler] = []
    try:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setLevel(logging.INFO)
        handlers.append(stream_handler)

        run_handler = logging.FileHandler(run_log, mode="a", encoding="utf-8")
        run_handler.setLevel(logging.INFO)
        handlers.append(run_handler)

        error_handler = logging.FileHandler(error_log, mode="a", encoding="utf-8")
        error_handler.setLevel(logging.ERROR)
        handlers.append(error_handler)

        for handler in handlers:
            handler.setFormatter(formatter)
        for lg in loggers:
            for handler in handlers:
                lg.addHandler(handler)
            lg.setLevel(logging.INFO)
            lg.propagate = False
        yield run_log
    finally:
        for lg, (level, propagate) in zip(loggers, previous):
            for handler in handlers:
                lg.removeHandler(handler)
            lg.setLevel(level)
            lg.propagate = propagate
        for handler in handlers:
            handler.close()


@contextmanager
def command_logging(directory: Path, command: str, protocol: str = "none"):
    """Stage/day/count-numbered logging helper for direct module CLIs and tests.

    Atomically allocates <directory>/<stage>/<YYYY-MM>/<DD>/<NNN>/{run.log, error.log}.
    """
    _ = protocol
    stage_map = {
        "preprocess": "prepare",
        "prepare": "prepare",
        "train": "train",
        "evaluate": "evaluate",
        "predict": "predict",
        "report": "analysis",
        "analyze": "analysis",
        "analysis": "analysis",
        "dry-run": "analysis",
        "all": "analysis",
    }
    stage = stage_map.get(command, "analysis")
    now = datetime.now(LOCAL_TIMEZONE)
    year_month, day = now.strftime("%Y-%m"), now.strftime("%d")
    day_dir = Path(directory) / stage / year_month / day
    day_dir.mkdir(parents=True, exist_ok=True)
    lock_path = Path(directory) / f".allocate_log_{stage}_{year_month}_{day}.lock"
    with job_lock(lock_path, wait_seconds=30):
        number = 1
        while True:
            run_dir = day_dir / f"{number:03d}"
            try:
                run_dir.mkdir()
                break
            except FileExistsError:
                number += 1
    with run_logging(run_dir) as run_log:
        yield run_log
