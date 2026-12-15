"""Load and merge split TOML configuration files (preprocessing, train, predict)."""

from copy import deepcopy
from pathlib import Path
import tomllib

from src.utils.io import ROOT

DEFAULT_PREPROCESSING_CONFIG = ROOT / "config" / "preprocessing.toml"
DEFAULT_TRAIN_CONFIG = ROOT / "config" / "train.toml"
DEFAULT_PREDICT_CONFIG = ROOT / "config" / "predict.toml"


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge two dicts without mutating inputs."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_toml(path: str | Path) -> dict:
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


def load_config(path: str | Path | None = None, *, stage: str | None = None) -> dict:
    """Load merged project configuration.

    - ``path is None``: merges ``config/preprocessing.toml`` + ``config/train.toml``
      (plus ``config/predict.toml`` when ``stage == 'predict'``).
    - ``path`` provided: loads the TOML file on top of stage defaults from
      ``config/preprocessing.toml``, ``config/train.toml``, and ``config/predict.toml``
      so partial override configs always yield complete settings.
    """
    if path is not None:
        resolved = Path(path)
        if not resolved.is_absolute() and not resolved.exists():
            candidate = ROOT / resolved
            if candidate.exists():
                resolved = candidate
        resolved_abs = resolved.resolve()
        explicit = load_toml(resolved)
        base: dict = {}
        if DEFAULT_PREPROCESSING_CONFIG.is_file() and resolved_abs != DEFAULT_PREPROCESSING_CONFIG.resolve():
            base = deep_merge(base, load_toml(DEFAULT_PREPROCESSING_CONFIG))
        if stage != "prepare" and DEFAULT_TRAIN_CONFIG.is_file() and resolved_abs != DEFAULT_TRAIN_CONFIG.resolve():
            base = deep_merge(base, load_toml(DEFAULT_TRAIN_CONFIG))
        if stage == "predict" and DEFAULT_PREDICT_CONFIG.is_file() and resolved_abs != DEFAULT_PREDICT_CONFIG.resolve():
            base = deep_merge(base, load_toml(DEFAULT_PREDICT_CONFIG))
        return deep_merge(base, explicit) if base else explicit

    cfg: dict = {}
    if DEFAULT_PREPROCESSING_CONFIG.is_file():
        cfg = deep_merge(cfg, load_toml(DEFAULT_PREPROCESSING_CONFIG))
    if stage != "prepare" and DEFAULT_TRAIN_CONFIG.is_file():
        cfg = deep_merge(cfg, load_toml(DEFAULT_TRAIN_CONFIG))
    if stage == "predict" and DEFAULT_PREDICT_CONFIG.is_file():
        cfg = deep_merge(cfg, load_toml(DEFAULT_PREDICT_CONFIG))
    if not cfg:
        raise FileNotFoundError("No configuration files found under config/.")
    return cfg


def approved_model_settings(cfg: dict) -> dict:
    """Extract the canonical {fasttext, bilstm, attention} block used for config_sha256."""
    return {key: deepcopy(cfg[key]) for key in ("fasttext", "bilstm", "attention")}


def resolve_project_path(raw: str | Path, root: Path = ROOT) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else root / path
