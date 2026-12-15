"""Separate fixed final evaluation from development-only CV and repeated holdout."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations

import numpy as np
import pandas as pd

from src.utils.io import COLUMNS, IDENTITY, TEXT, fingerprint, read_json, read_split


APPROVED_RAW = "42fa59aa3d6e4ebb21ec0959cb6e5948345ea2056dbbf412ec5cb27fb54abf80"
APPROVED_SNAPSHOTS = {
    "binary": "36505603be6c69aeb0ed998465c4d2b765bc939ec2f53bad260b40ab6d91e3af",
    "agency12": "f4814f3d20b36e1ef4b117778d21a4d03ffbd93455d2c9625ef49da8c1cde3b5",
}


def _proportional_quotas(counts: pd.Series, total: int) -> pd.Series:
    """Allocate whole rows by largest remainder, breaking ties by index order."""
    capacity = int(counts.sum())
    if not 0 <= total <= capacity:
        raise ValueError(f"Cannot allocate {total} rows from {capacity}")
    if total == 0:
        return counts * 0

    scaled = counts * total
    quotas = scaled // capacity
    remaining = total - int(quotas.sum())
    remainders = (scaled % capacity).sort_values(ascending=False, kind="stable")
    quotas.loc[remainders.index[:remaining]] += 1
    return quotas

def sample_class_year(
    data: pd.DataFrame, label_col: str, samples_per_class: int, seed: int
) -> pd.DataFrame:
    if samples_per_class <= 0:
        raise ValueError("samples_per_class must be positive")
    rng = np.random.default_rng(seed)
    parts = []
    for label, group in data.groupby(label_col, sort=True):
        years = group.groupby("year", sort=True)
        if len(group) < samples_per_class:
            raise ValueError(
                f"Class {label!r} has only {len(group)} clean unique rows (need {samples_per_class})"
            )
        quotas = _proportional_quotas(years.size(), samples_per_class)
        for year, rows in years:
            selected = rng.choice(len(rows), size=int(quotas[year]), replace=False)
            parts.append(rows.iloc[selected])

    sampled = pd.concat(parts)
    return sampled.iloc[rng.permutation(len(sampled))]

def split_class_year(
    data: pd.DataFrame, label_col: str, val_fraction: float, test_fraction: float, seed: int
) -> dict[str, pd.DataFrame]:
    if not (val_fraction > 0 and test_fraction >= 0 and val_fraction + test_fraction < 1):
        raise ValueError("Validation fraction must be positive, test fraction nonnegative, and their sum below one")

    groups = data.groupby(label_col, sort=True)
    class_sizes = groups.size()
    test_by_class = _proportional_quotas(class_sizes, round(len(data) * test_fraction))
    val_by_class = _proportional_quotas(class_sizes - test_by_class, round(len(data) * val_fraction))
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for label, group in groups:
        years = group.groupby("year", sort=True)
        year_sizes = years.size()
        test_by_year = _proportional_quotas(year_sizes, int(test_by_class[label]))
        val_by_year = _proportional_quotas(year_sizes - test_by_year, int(val_by_class[label]))
        # Small strata can have zero rows in a split. Allocate within capacity and
        # send every remaining row to train so exact totals are always retained.
        for year, rows in years:
            shuffled = rows.iloc[rng.permutation(len(rows))]
            test_end = int(test_by_year[year])
            val_end = test_end + int(val_by_year[year])
            parts["test"].append(shuffled.iloc[:test_end])
            parts["val"].append(shuffled.iloc[test_end:val_end])
            parts["train"].append(shuffled.iloc[val_end:])

    splits = {name: pd.concat(frames) for name, frames in parts.items()}
    return {name: split.iloc[rng.permutation(len(split))] for name, split in splits.items()}

def text_hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()

def checked_text_hashes(frame: pd.DataFrame, name: str) -> set[str]:
    texts = frame["clean_content"]
    if texts.empty or texts.isna().any() or texts.str.strip().eq("").any():
        raise ValueError(f"{name} must contain non-empty clean_content")
    hashes = texts.map(text_hash)
    if "text_hash" in frame and not hashes.eq(frame["text_hash"]).all():
        raise ValueError(f"{name} has a text_hash that does not match clean_content")
    if hashes.duplicated().any():
        raise ValueError(f"{name} contains duplicate normalized texts")
    return set(hashes)

def check_split_integrity(splits: dict[str, pd.DataFrame]) -> dict[str, set[str]]:
    hashes = {name: checked_text_hashes(frame, name) for name, frame in splits.items()}
    row_ids = {}
    for name, frame in splits.items():
        if "row_id" in frame:
            ids = frame["row_id"]
            if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
                raise ValueError(f"{name} contains missing or duplicate row IDs")
            row_ids[name] = set(ids)

    for first, second in combinations(splits, 2):
        if not hashes[first].isdisjoint(hashes[second]):
            raise ValueError(f"Data leakage: {first} and {second} share normalized text hashes")
        if first in row_ids and second in row_ids and not row_ids[first].isdisjoint(row_ids[second]):
            raise ValueError(f"Data leakage: {first} and {second} share row IDs")
    return hashes

def _identity_sets(frame: pd.DataFrame, name: str) -> dict[str, set[str]]:
    result = {}
    for column in IDENTITY:
        values = frame[column]
        if values.eq("").any() or values.isna().any() or values.duplicated().any():
            raise ValueError(f"{name} contains empty or duplicate {column}")
        result[column] = set(values)
    return result

def _overlap(left: dict, right: dict) -> dict:
    return {column: len(left[column] & right[column]) for column in IDENTITY}

def _matches(frame: pd.DataFrame, identities: dict) -> pd.Series:
    return frame["row_id"].isin(identities["row_id"]) | frame["text_hash"].isin(identities["text_hash"])

def _corpus_audit(corpus: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame, final: dict) -> dict:
    checked_text_hashes(corpus, "FastText corpus")
    corpus_ids = _identity_sets(corpus, "FastText corpus")
    val_overlap = _overlap(corpus_ids, _identity_sets(val, "validation"))
    final_overlap = _overlap(corpus_ids, final)
    if any(val_overlap.values()) or any(final_overlap.values()):
        raise ValueError(f"FastText held-out leakage: validation {val_overlap}, final {final_overlap}")
    train_ids = set(zip(train["row_id"], train["text_hash"]))
    covered = len(train_ids & set(zip(corpus["row_id"], corpus["text_hash"])))
    if covered != len(train):
        raise ValueError(f"FastText missing {len(train) - covered} train identity pairs")
    return {"corpus_rows": len(corpus), "train_rows": len(train), "validation_rows": len(val),
            "final_rows": len(final["row_id"]), "train_covered": covered, "validation_overlap": val_overlap,
            "final_overlap": final_overlap, "normalized_duplicates": int(corpus["text_hash"].duplicated().sum())}

def build_corpus(base: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame, final: dict) -> tuple[pd.DataFrame, dict]:
    held_out = {column: set(val[column]) | final[column] for column in IDENTITY}
    if _matches(train, held_out).any():
        raise ValueError("Train contains held-out identities")
    excluded = _matches(base, held_out)
    available = base.loc[~excluded, TEXT]
    missing = int((~train["text_hash"].isin(available["text_hash"])).sum())
    # Use the A12 train representative for its text even if the B2 representative has a different ID.
    train_identity = _identity_sets(train, "train")
    full = pd.concat([available.loc[~_matches(available, train_identity)], train[TEXT]], ignore_index=True)
    audit = _corpus_audit(full, train, val, final)
    audit.update(b2_base_rows=len(base), b2_held_out_rows_removed=int(excluded.sum()), a12_train_hashes_added=missing)
    return full, audit

def load_manifest(folder):
    manifest = read_json(folder / "manifest.json")
    if manifest["dataset_sha256"] != fingerprint({k: v for k, v in manifest.items() if k != "dataset_sha256"}):
        raise ValueError(f"Dataset manifest fingerprint mismatch: {folder}")
    check_approved_snapshot(manifest)
    return manifest


def check_approved_snapshot(manifest):
    if (manifest["raw_sha256"] == APPROVED_RAW
            and manifest["dataset_sha256"] != APPROVED_SNAPSHOTS.get(manifest["task"])):
        raise ValueError(f"Dataset differs from the approved Research fingerprint: {manifest['task']}")


@dataclass(frozen=True)
class Dataset:
    manifest: dict
    development: pd.DataFrame
    fixed_ids: pd.DataFrame
    corpus: pd.DataFrame
    fixed_test: pd.DataFrame | None = None


@dataclass(frozen=True)
class Split:
    identity: dict
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame | None
    corpus: pd.DataFrame
    labels: list[str]


def load(base, task, cfg, *, read_test=False):
    folder = base / task
    manifest = load_manifest(folder)
    source = load_manifest(base / "binary")
    expected = cfg["dataset"]
    audit = manifest["preprocessing"]
    if (manifest["protocol"] != "research_dataset_v1" or manifest["task"] != task
            or manifest["raw_sha256"] != expected["raw_sha256"] or source["raw_sha256"] != expected["raw_sha256"]
            or source["preprocessing"]["sample_sha256"] != expected["binary_sample_sha256"]
            or (task == "agency12" and audit["reference_sha256"] != expected["agency12_dataset_sha256"])):
        raise ValueError(f"Prepared {task} dataset does not match the approved cohort")
    parts = {name: read_split(folder / f"{name}.csv", manifest["files"][name])[0] for name in ("development", "test_ids")}
    corpus = read_split(base / "binary/corpus.csv", source["files"]["corpus"])[0]
    test = read_split(folder / "test.csv", manifest["files"]["test"])[0] if read_test else None
    if test is not None and not test[IDENTITY].equals(parts["test_ids"]):
        raise ValueError("Fixed test does not match sealed test identities")
    return Dataset(manifest, parts["development"], parts["test_ids"], corpus, test)


def _seed(*values):
    return int(fingerprint(values)[:8], 16)


def cv_folds(development, seed, folds):
    """Allocate nearly equal class/year-stratified, disjoint test folds."""
    rest = development
    result = []
    for number in range(1, folds):
        parts = split_class_year(rest, "label", 1 / (folds - number + 1), 0.0, _seed("test", seed, number))
        result.append(parts["val"])
        rest = parts["train"]
    return [*result, rest]


def _distribution(frames):
    return {key: (frame.groupby(["label_name", "year"]).size().rename("rows").reset_index().to_dict("records")
                  if "label_name" in frame else None) for key, frame in frames.items()}


def make_split(data, protocol, seed, *, fold=None, folds=5, tests=None, include_test=False):
    development, fixed = data.development, data.fixed_ids
    if protocol == "holdout":
        parts = split_class_year(development, "label", 0.125, 0.0, seed)
        test = data.fixed_test if include_test else fixed
        if test is None:
            raise ValueError("Open the fixed test only for explicit evaluation")
    elif protocol == "cv":
        if fold is None or not 1 <= fold <= folds:
            raise ValueError(f"CV requires a fold between 1 and {folds}")
        test = (tests if tests is not None else cv_folds(development, seed, folds))[fold - 1]
        remaining = development.loc[~development["row_id"].isin(test["row_id"])]
        validation_fraction = round(len(development) * 0.1) / len(remaining)
        parts = split_class_year(remaining, "label", validation_fraction, 0.0, _seed("validation", seed, fold))
    elif protocol == "repeated-holdout":
        parts = split_class_year(development, "label", 0.10, 0.20, seed)
        test = parts["test"]
    else:
        raise ValueError(f"Unknown protocol: {protocol}")
    train, validation = parts["train"], parts["val"]
    labels = data.manifest["labels"]
    class_ids = set(map(str, range(len(labels))))
    for name, frame in (("train", train), ("val", validation), ("test", test)):
        if "label" in frame:
            if set(frame["label"].astype(str)) != class_ids:
                raise ValueError(f"Missing classes in {name} for {protocol}, seed {seed}, fold {fold}")
            if not frame["label_name"].eq(frame["label"].astype(int).map(dict(enumerate(labels)))).all():
                raise ValueError(f"Invalid class mapping in {name}")
    check_split_integrity({"train": train, "val": validation})
    for column in IDENTITY:
        used = set(train[column]) | set(validation[column])
        if used & set(test[column]) or used & set(fixed[column]):
            raise ValueError(f"Held-out supervised overlap on {column}")
        if protocol != "holdout" and set(test[column]) & set(fixed[column]):
            raise ValueError(f"Development test overlaps fixed test on {column}")

    excluded = {column: set(test[column]) | set(fixed[column]) for column in IDENTITY}
    corpus, audit = build_corpus(data.corpus, train, validation, excluded)
    frames = {"train": train, "val": validation, "test": test}
    partition = {"train": fingerprint(train[COLUMNS].to_dict("records")),
                 "val": fingerprint(validation[COLUMNS].to_dict("records")),
                 "test": fingerprint(test[IDENTITY].to_dict("records"))}
    if protocol == "holdout":
        partition["fixed_test_file"] = data.manifest["files"]["test"]
    else:
        partition["test_labels"] = fingerprint(test[COLUMNS].to_dict("records"))
    identity = {"dataset_sha256": data.manifest["dataset_sha256"], "task": data.manifest["task"],
                "protocol": protocol, "seed": seed, "fold": fold,
                "split_sha256": fingerprint(partition), "corpus_sha256": fingerprint(corpus[IDENTITY].to_dict("records")),
                "partition_sha256": partition, "rows": {name: len(frame) for name, frame in frames.items()},
                "class_year": {**_distribution(frames), **({"test": data.manifest["test_class_year"]} if protocol == "holdout" else {})},
                "corpus_audit": {**audit, "split_test_rows": len(test), "reserved_test_rows": len(fixed)}}
    return Split(identity, train, validation, test if include_test else None, corpus, labels)
