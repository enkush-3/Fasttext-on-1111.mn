"""Synchronized daily numbered run directories across logs/, outputs/, and artifacts/."""

import csv as csv_lib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.utils.io import job_lock, read_json, write_json

try:
    LOCAL_TIMEZONE = ZoneInfo("Asia/Ulaanbaatar")
except ZoneInfoNotFoundError:
    LOCAL_TIMEZONE = timezone(timedelta(hours=8))

VALID_STAGES = ("prepare", "train", "evaluate", "predict", "analysis")
VALID_RUN_TYPES = ("holdout", "cv", "repeated_holdout", "longtext", "smoke")

RUNS_INDEX_COLUMNS = (
    "run_id",
    "stage",
    "run_type",
    "task",
    "status",
    "started_at",
    "finished_at",
    "log_dir",
    "output_dir",
    "artifact_dir",
)


def normalize_run_type(protocol: str | None, *, smoke: bool = False, longtext: bool = False) -> str:
    if smoke:
        return "smoke"
    if longtext:
        return "longtext"
    mapping = {
        "holdout": "holdout",
        "cv": "cv",
        "repeated-holdout": "repeated_holdout",
        "repeated_holdout": "repeated_holdout",
        "longtext": "longtext",
        "smoke": "smoke",
    }
    if protocol is None:
        return "holdout"
    if protocol not in mapping:
        raise ValueError(f"Unsupported run_type/protocol: {protocol}")
    return mapping[protocol]


@dataclass(frozen=True)
class RunContext:
    stage: str
    run_type: str | None
    year_month: str
    day: str
    run_number: int
    run_id: str
    log_dir: Path
    output_dir: Path
    artifact_dir: Path | None
    started_at: str

    def to_metadata(self, *, task: str = "", status: str = "running", extra: dict | None = None) -> dict:
        payload = {
            "run_id": self.run_id,
            "stage": self.stage,
            "run_type": self.run_type,
            "task": task,
            "run_number": self.run_number,
            "date": f"{self.year_month}-{self.day}",
            "started_at": self.started_at,
            "status": status,
            "log_dir": str(self.log_dir),
            "output_dir": str(self.output_dir),
            "artifact_dir": str(self.artifact_dir) if self.artifact_dir is not None else None,
        }
        if extra:
            payload.update(extra)
        return payload


def allocate_run(
    stage: str,
    *,
    logs_root: Path,
    outputs_root: Path,
    artifacts_root: Path | None = None,
    run_type: str | None = None,
    existing_artifact_dir: Path | None = None,
    now: datetime | None = None,
) -> RunContext:
    """Atomically allocate matching <YYYY-MM>/<DD>/<NNN> directories for one execution.

    Layouts:
    - logs/<stage>/<YYYY-MM>/<DD>/<NNN>/
    - outputs/<stage>/<YYYY-MM>/<DD>/<NNN>/
    - artifacts/<run_type>/<YYYY-MM>/<DD>/<NNN>/  (when artifacts_root & run_type provided)
    """
    if stage not in VALID_STAGES:
        raise ValueError(f"Stage must be one of {VALID_STAGES}, got {stage!r}")
    if run_type is not None and run_type not in VALID_RUN_TYPES:
        raise ValueError(f"run_type must be one of {VALID_RUN_TYPES}, got {run_type!r}")

    if now is None:
        timestamp = datetime.now(LOCAL_TIMEZONE)
    elif now.tzinfo is None:
        timestamp = now.replace(tzinfo=LOCAL_TIMEZONE)
    else:
        timestamp = now.astimezone(LOCAL_TIMEZONE)
    year_month = timestamp.strftime("%Y-%m")
    day = timestamp.strftime("%d")

    log_day = Path(logs_root) / stage / year_month / day
    out_day = Path(outputs_root) / stage / year_month / day
    log_day.mkdir(parents=True, exist_ok=True)
    out_day.mkdir(parents=True, exist_ok=True)

    art_day: Path | None = None
    if existing_artifact_dir is None and artifacts_root is not None and run_type is not None:
        art_day = Path(artifacts_root) / run_type / year_month / day
        art_day.mkdir(parents=True, exist_ok=True)

    lock_path = Path(outputs_root) / f".allocate_{stage}_{year_month}_{day}.lock"
    with job_lock(lock_path, wait_seconds=30):
        number = 1
        while True:
            tag = f"{number:03d}"
            log_dir = log_day / tag
            out_dir = out_day / tag
            art_dir = (art_day / tag) if art_day is not None else existing_artifact_dir
            if log_dir.exists() or out_dir.exists() or (art_day is not None and art_dir.exists()):
                number += 1
                continue
            created = []
            try:
                log_dir.mkdir()
                created.append(log_dir)
                out_dir.mkdir()
                created.append(out_dir)
                if art_day is not None and art_dir is not None:
                    art_dir.mkdir()
                    created.append(art_dir)
                break
            except FileExistsError:
                for path in reversed(created):
                    try:
                        path.rmdir()
                    except OSError:
                        pass
                number += 1

    run_id = f"{stage}/{year_month}/{day}/{number:03d}"
    return RunContext(
        stage=stage,
        run_type=run_type,
        year_month=year_month,
        day=day,
        run_number=number,
        run_id=run_id,
        log_dir=log_dir,
        output_dir=out_dir,
        artifact_dir=art_dir,
        started_at=timestamp.isoformat(),
    )


def update_latest_artifact(artifacts_root: Path, run_type: str, run_dir: Path, *, extra: dict | None = None) -> Path:
    """Record the latest numbered artifact directory for a given run_type."""
    pointer_dir = Path(artifacts_root) / run_type
    pointer_dir.mkdir(parents=True, exist_ok=True)
    pointer = pointer_dir / "latest.json"
    payload = {
        "run_type": run_type,
        "artifact_dir": str(run_dir),
        "updated_at": datetime.now(LOCAL_TIMEZONE).isoformat(),
    }
    if extra:
        payload.update(extra)
    write_json(pointer, payload)
    return pointer


def resolve_artifact_dir(artifacts_root: Path, run_type: str, explicit_dir: Path | str | None = None) -> Path:
    """Resolve an artifact run directory from an explicit path or latest.json."""
    if explicit_dir is not None:
        resolved = Path(explicit_dir)
        if not resolved.exists():
            raise FileNotFoundError(f"Artifact run directory not found: {resolved}")
        return resolved
    pointer = Path(artifacts_root) / run_type / "latest.json"
    if not pointer.is_file():
        raise FileNotFoundError(
            f"No latest artifact record found for run_type={run_type!r} at {pointer}. "
            "Run training first or pass --run-dir."
        )
    data = read_json(pointer)
    target = Path(data["artifact_dir"])
    if not target.exists():
        raise FileNotFoundError(f"Recorded latest artifact directory does not exist: {target}")
    return target


def append_run_index(outputs_root: Path, meta: dict) -> Path:
    """Safely append one completed/failed execution record to outputs/runs_index.csv."""
    index_path = Path(outputs_root) / "runs_index.csv"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with job_lock(Path(outputs_root) / ".runs_index.lock", wait_seconds=30):
        write_header = not index_path.is_file() or index_path.stat().st_size == 0
        with index_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv_lib.DictWriter(handle, fieldnames=RUNS_INDEX_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow({column: meta.get(column, "") or "" for column in RUNS_INDEX_COLUMNS})
    return index_path
