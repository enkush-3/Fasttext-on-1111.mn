"""Freeze one outer holdout, development cutoffs and shared CV fold assignments."""

from dataclasses import dataclass
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.analysis.long_text_feasibility import _approved_population
from src.analysis.long_text_history import history
from src.analysis.percentile_feasibility import PERCENTILES, percentile_thresholds
from src.preprocessing import dataset
from src.preprocessing.cleaner import BINARY_LABELS
from src.utils.io import IDENTITY, TEXT, csv, file_sha256, fingerprint, job_lock, read_json, read_split, write_json

LOGGER = logging.getLogger("research.longtext.data")
META = [*IDENTITY, "label", "label_name", "year", "type_text", "words"]
SEED, FOLDS = 42, 5
FORMAT = "longtext_binary_v1"
PROTOCOLS = ("cv", "holdout")


@dataclass(frozen=True)
class Plan:
    audit: dict
    tables: dict
    splits: dict


def _counts(frame):
    return {name: int(frame["label_name"].eq(name).sum()) for name in BINARY_LABELS}


def _distribution(frame):
    return frame.groupby(["label_name", "year", "type_text"]).size().rename("rows").reset_index().to_dict("records")


def _balanced(frame, per_class, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for label in BINARY_LABELS:
        rows = frame.loc[frame["label_name"].eq(label)]
        strata = rows.groupby(["year", "type_text"], sort=True)
        quotas = dataset._proportional_quotas(strata.size(), per_class)
        for key, stratum in strata:
            selection = rng.choice(len(stratum), int(quotas[key]), replace=False)
            parts.append(stratum.iloc[selection])
    return pd.concat(parts, ignore_index=True) if parts else frame.iloc[:0].copy()


def _fold_assignment(development):
    # For each class, shuffle ties and assign descending lengths round-robin.
    # Every cumulative threshold then gives floor/ceil support per class per fold.
    assignment = pd.Series(index=development.index, dtype=int)
    rng = np.random.default_rng(SEED)
    for _, rows in development.groupby("label_name", sort=True):
        shuffled = rows.iloc[rng.permutation(len(rows))].sort_values("words", ascending=False, kind="stable")
        assignment.loc[shuffled.index] = np.arange(len(shuffled)) % FOLDS + 1
    return assignment.astype(int)


def _train_validation(frame, per_class, seed):
    train, val = [], []
    for _, group in frame.groupby("label_name", sort=True):
        parts = dataset.split_class_year(group, "label", per_class / len(group), 0.0, seed)
        train.append(parts["train"])
        val.append(parts["val"])
    return pd.concat(train), pd.concat(val)


def _split_table(train, val, test):
    dataset.check_split_integrity({"train": train, "val": val, "test": test})
    return pd.concat([frame[META].assign(role=role)
                      for role, frame in (("train", train), ("val", val), ("test", test))], ignore_index=True)


def _cohort(development, outer, assignment, cutoff):
    dev = development.loc[development["words"].ge(cutoff)]
    test = outer.loc[outer["words"].ge(cutoff)]
    parts = []
    # Matching round-robin class capacities guarantee that these per-fold
    # quotas reproduce the full development minority count when pooled.
    for fold in range(1, FOLDS + 1):
        rows = dev.loc[assignment.loc[dev.index].eq(fold)]
        parts.append(_balanced(rows, min(_counts(rows).values()), SEED).assign(common_fold=fold))
    balanced_dev = pd.concat(parts, ignore_index=True)
    balanced_test = _balanced(test, min(_counts(test).values()), SEED)
    per_class = min(_counts(balanced_dev).values())
    cv_val_count = (per_class + 5) // 10
    holdout_val_count = (per_class + 4) // 8
    summary = {scope: {"rows": len(frame), "classes": _counts(frame), "class_year_type": _distribution(frame)}
               for scope, frame in (("development_before", dev), ("outer_before", test),
                                    ("development_after", balanced_dev), ("outer_after", balanced_test))}
    warnings = []
    if min(_counts(balanced_test).values()) < 5:
        warnings.append("Fewer than 5 final test rows per class.")
    if per_class // FOLDS < 5:
        warnings.append("Fewer than 5 test rows per class in at least one CV fold.")
    if min(cv_val_count, holdout_val_count) < 5:
        warnings.append("Fewer than 5 validation rows per class.")
    blocked = []
    if len(balanced_test) == 0:
        blocked.append("Outer holdout requires both classes.")
    if per_class < FOLDS or min(cv_val_count, holdout_val_count) < 1:
        blocked.append("Both classes must have support in all five CV tests and in validation.")
    if blocked:
        return {}, summary, warnings, blocked
    splits = {}
    for fold in range(1, FOLDS + 1):
        is_test = balanced_dev["common_fold"].eq(fold)
        train, val = _train_validation(balanced_dev.loc[~is_test], cv_val_count, dataset._seed("longtext-val", SEED, fold))
        splits["cv", fold] = _split_table(train, val, balanced_dev.loc[is_test])
    train, val = _train_validation(balanced_dev, holdout_val_count, SEED)
    splits["holdout", None] = _split_table(train, val, balanced_test)
    return splits, summary, warnings, blocked


def build_plan(binary, full_corpus, *, provenance=None, references=None, coverage=None):
    """Pure planning on clean data. Output test manifests contain identities only."""
    binary = binary.assign(row_id=binary["row_id"].astype(str), year=binary["year"].astype(str))
    binary = binary.sort_values("row_id", kind="stable").reset_index(drop=True)
    if not binary["label_name"].isin(BINARY_LABELS).all():
        raise ValueError("Unrecognized LongText class")
    binary["label"] = binary["label_name"].map(dict(zip(BINARY_LABELS, ("0", "1"))))
    if len(binary):
        dataset.check_split_integrity({"binary": binary})
        actual_words = binary["clean_content"].str.split().str.len()
        if not actual_words.eq(binary["words"]).all() or not actual_words.between(2, 500).all():
            raise ValueError("LongText lengths differ from approved preprocessing")
        outer_split = dataset.split_class_year(binary, "label", 0.20, 0.0, SEED)
        development, outer = outer_split["train"], outer_split["val"]
    else:
        development = outer = binary
    full_corpus = full_corpus[TEXT].assign(row_id=full_corpus["row_id"].astype(str))
    dataset.check_split_integrity({"full corpus": full_corpus})
    available = full_corpus.loc[~dataset._matches(full_corpus, {k: set(outer[k]) for k in IDENTITY})]
    if not set(binary[IDENTITY].itertuples(index=False, name=None)).issubset(
            set(full_corpus[IDENTITY].itertuples(index=False, name=None))):
        raise ValueError("Binary identities are missing from the approved full corpus")
    cutoffs = percentile_thresholds(development["words"])
    assignment = _fold_assignment(development)
    population = pd.concat([development[META].assign(outer_role="development", common_fold=assignment),
                            outer[META].assign(outer_role="holdout", common_fold=0)], ignore_index=True)
    split_frames, summaries = {}, {}
    for key, (value, cutoff) in cutoffs.items():
        splits, distributions, warnings, blocked = (
            _cohort(development, outer, assignment, cutoff) if cutoff is not None
            else ({}, {}, [], ["No development lengths available."]))
        historical = {}
        if cutoff is not None:
            for name, reference in (references or {}).items():
                historical[name] = {scope: int(reference.matches(part.loc[part["words"].ge(cutoff)]).sum())
                                    for scope, part in (("development", development), ("outer", outer))}
        summaries[key] = {"quantile": value, "cutoff": cutoff, "distributions": distributions,
                          "warnings": warnings, "blocked": blocked, "prior_overlap": historical}
        for (protocol, fold), frame in splits.items():
            split_frames[split_key(key, protocol, fold)] = frame.assign(
                percentile=key, protocol=protocol, fold=str(fold) if fold is not None else "", seed=str(SEED))
    totals = {"binary": len(binary), "development": len(development), "outer_holdout": len(outer),
              "base_corpus": len(full_corpus), "corpus_without_outer": len(available)}
    cv_targets = []
    for key, frame in split_frames.items():
        if "/cv-" in key:
            fold = int(key.rsplit("-", 1)[1])
            cv_targets.append(frame.loc[frame["role"].eq("test"), IDENTITY].assign(fold=fold))
    common_tests = (pd.concat(cv_targets, ignore_index=True).drop_duplicates()
                    if cv_targets else population[IDENTITY].iloc[:0].assign(fold=pd.Series(dtype=int)))
    return Plan({"format": FORMAT, "seed": SEED, "folds": FOLDS, "labels": list(BINARY_LABELS),
                 "rows": totals, "classes": {"binary": _counts(binary), "development": _counts(development),
                                             "outer_holdout": _counts(outer)},
                 "percentiles": summaries, "provenance": provenance, "historical_coverage": coverage or {},
                 "prior_overlap": {name: int(ref.matches(binary).sum()) for name, ref in (references or {}).items()},
                 "historically_independent": False},
                {"population.csv": population, "development_corpus.csv": available, "outer_text.csv": outer[TEXT], "cv_test_ids.csv": common_tests},
                split_frames)


def real_plan(archive, cfg, raw_path, legacy_root):
    LOGGER.info("LongText өгөгдлийн аудит эхэллээ. Баталгаажсан эх CSV-г шалгаж байна.")
    binary, _, provenance = _approved_population(archive, cfg, raw_path)
    folder = archive / "data/binary"
    manifest = dataset.load_manifest(folder)
    corpus, _ = read_split(folder / "corpus.csv", manifest["files"]["corpus"])
    refs, coverage = history(archive, cfg, legacy_root)
    plan = build_plan(binary, corpus, provenance=provenance, references=refs, coverage=coverage)
    LOGGER.info("LongText өгөгдлийн аудит дууслаа. Binary=%d, development=%d, outer holdout=%d.",
                plan.audit["rows"]["binary"], plan.audit["rows"]["development"], plan.audit["rows"]["outer_holdout"])
    return plan


def split_key(percentile, protocol, fold):
    return f"{percentile}/{protocol}-{fold}" if fold is not None else f"{percentile}/{protocol}"


def held_identities(population, common_tests, key, test):
    """Reserve all outer identities plus all cohorts' CV targets for this fold."""
    outer = population.loc[population["outer_role"].eq("holdout")]
    frames = [outer, test]
    if "/cv-" in key:
        fold = key.rsplit("-", 1)[1]
        frames.append(common_tests.loc[common_tests["fold"].astype(str).eq(fold)])
    return {column: set().union(*(set(frame[column]) for frame in frames)) for column in IDENTITY}


def corpus_fingerprint(frame):
    return fingerprint(frame.sort_values("row_id", kind="stable")[IDENTITY].to_dict("records"))


def describe(plan, *, split_hashes=None):
    positions = {}
    base = plan.tables["development_corpus.csv"]
    for key, frame in plan.splits.items():
        parts = {role: frame.loc[frame["role"].eq(role)] for role in ("train", "val", "test")}
        held = held_identities(plan.tables["population.csv"], plan.tables["cv_test_ids.csv"], key, parts["test"])
        for column in IDENTITY:
            held[column].update(parts["val"][column])
        masked = dataset._matches(base, held)
        positions[key] = {"rows": {role: len(part) for role, part in parts.items()},
                          "support": {role: _counts(part) for role, part in parts.items()},
                          "class_year_type": {role: _distribution(part) for role, part in parts.items()},
                          "corpus_rows": len(base) - int(masked.sum()),
                          "corpus_sha256": corpus_fingerprint(base.loc[~masked]),
                          **({"sha256": split_hashes[key]} if split_hashes is not None else {})}
    return positions


def publish(output, plan, settings, source):
    folder = output / "data"
    with job_lock(output / ".prepare.lock"):
        if folder.exists():
            raise FileExistsError(f"LongText data is already frozen: {folder}")
        with TemporaryDirectory(dir=output) as temp:
            stage = Path(temp) / "data"
            stage.mkdir()
            for name, table in plan.tables.items():
                csv(stage / name, table)
            hashes = {}
            for key, table in plan.splits.items():
                path = stage / "splits" / f"{key}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                csv(path, table)
                hashes[key] = file_sha256(path)
            manifest = {**plan.audit, "positions": describe(plan, split_hashes=hashes),
                        "files": {name: file_sha256(stage / name) for name in plan.tables},
                        "config_sha256": fingerprint(settings), "source_sha256": source}
            manifest["dataset_sha256"] = fingerprint(manifest)
            write_json(stage / "manifest.json", manifest)
            stage.rename(folder)
    return manifest


def open_manifest(folder, settings, source):
    manifest = read_json(folder / "manifest.json")
    if (manifest["format"] != FORMAT or manifest["seed"] != SEED or manifest["folds"] != FOLDS
            or manifest["labels"] != list(BINARY_LABELS) or manifest["source_sha256"] != source
            or manifest["config_sha256"] != fingerprint(settings)
            or manifest["dataset_sha256"] != fingerprint({k: v for k, v in manifest.items() if k != "dataset_sha256"})):
        raise ValueError("LongText dataset, config or source fingerprint mismatch")
    return manifest


def read_roles(folder, manifest, key):
    return read_split(folder / "splits" / f"{key}.csv", manifest["positions"][key]["sha256"])[0]


def read_table(folder, manifest, name):
    return read_split(folder / name, manifest["files"][name])[0]


def check_plan(folder, manifest, keys):
    """Check sealed planning files and exclusions without opening outer test text."""
    tables = {name: read_table(folder, manifest, name)
              for name in ("population.csv", "development_corpus.csv", "cv_test_ids.csv")}
    plan = Plan({}, tables, {key: read_roles(folder, manifest, key) for key in keys})
    hashes = {key: manifest["positions"][key]["sha256"] for key in keys}
    if describe(plan, split_hashes=hashes) != {key: manifest["positions"][key] for key in keys}:
        raise ValueError("LongText split capacity or allowed corpus differs from the frozen plan")
