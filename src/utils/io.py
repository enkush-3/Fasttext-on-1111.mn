"""Shared pipeline constants, atomic output, and immutable fingerprints."""

from contextlib import contextmanager
from hashlib import file_digest, sha256
from io import BytesIO
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

import numpy as np
import pandas as pd

TASKS = ("binary", "agency12")
MODELS = ("e1", "e2", "e3", "e4")
PROTOCOLS = ("holdout", "cv", "repeated-holdout")
IDENTITY = ["row_id", "text_hash"]
TEXT = [*IDENTITY, "clean_content"]
COLUMNS = [*TEXT, "year", "label_name", "label"]
ROOT = Path(__file__).resolve().parents[2]


def source_sha256() -> str:
    """Hash core source files and configs that define training/evaluation semantics."""
    src_root = ROOT / "src"
    code_dirs = ("preprocessing", "models", "train", "utils")
    paths = [
        ROOT / "main.py",
        ROOT / "config/preprocessing.toml",
        ROOT / "config/train.toml",
        ROOT / "requirements.txt",
        src_root / "main.py",
    ]
    for subdir in code_dirs:
        folder = src_root / subdir
        if folder.is_dir():
            paths.extend(
                p for p in sorted(folder.rglob("*.py"))
                if "__pycache__" not in p.parts and "longtext" not in p.parts
            )
    entries = {
        path.relative_to(ROOT).as_posix(): sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in sorted(set(p for p in paths if p.is_file()))
    }
    return fingerprint(entries)


def csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes(path, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def save_checkpoint(path: Path, payload: dict) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def artifact_path(path: Path) -> Path:
    """Resolve artifact roots so nested files work with Windows long-path support disabled."""
    absolute = path.resolve()
    if os.name != "nt" or str(absolute).startswith("\\\\?\\"):
        return absolute
    name = str(absolute)
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    write_bytes(path, payload.replace("\n", os.linesep).encode("utf-8"))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def job_lock(path: Path, *, wait_seconds: float = 0):
    """Take an OS lock that is released if the process exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            acquire = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        deadline = monotonic() + wait_seconds
        while True:
            try:
                acquire()
                break
            except OSError as error:
                if monotonic() >= deadline:
                    raise RuntimeError(f"Job lock is busy or unavailable: {path}") from error
                sleep(0.2)
        try:
            yield
        finally:
            release()


def read_split(path: Path, expected: str | None = None) -> tuple[pd.DataFrame, str]:
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Split or corpus fingerprint mismatch: {path}. Use the matching prepared dataset.")
    return pd.read_csv(BytesIO(content), dtype=str, keep_default_na=False), digest


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device(cfg: dict):
    import torch

    choice = cfg.get("training", {}).get("device", "auto")
    if choice not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is unavailable; install a CUDA build or use --device cpu")
    return torch.device("cuda" if (choice == "cuda" or choice == "auto" and torch.cuda.is_available()) else "cpu")
