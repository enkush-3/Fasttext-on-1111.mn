"""Read the sealed 128-run cohort without modifying any Research artifact."""

from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.fixed_length import _enrich, _load_cohort, _normalized_hash
from src.analysis.length import _inventory, _scores
from src.preprocessing.dataset import cv_folds, load_manifest
from src.train.experiment import TEST_FILES, TRAIN_FILES
from src.preprocessing.text import clean_label, read_csv_safely
from src.utils.io import COLUMNS, IDENTITY, MODELS, file_sha256, fingerprint, read_json, read_split, source_sha256

ARCHIVED_SOURCE = "3c18aa4c7f6f57e646f7abfd685ce7649b7e26aea9c286da1e53c2c42255f712"  # 50a8d7c
EXECUTION_SOURCE = "8eb8acbfbc7ab3762469a1c48ed929dda753c2faf22e934a08b38fbdb65b197d"  # refactored src/ pipeline
SEEDS = (42, 123, 2026)
LENGTH_GROUPS = ("short", "medium", "long")
CACHE_FILES = ("vocab.json", "matrix.npy", "ngrams.npy")


@dataclass(frozen=True)
class Run:
    path: Path
    identity: dict
    settings: dict
    partition: dict
    sizes: dict
    files: dict
    metrics: dict

    def cache_path(self, root):
        keys = self.identity
        return root / "embeddings" / keys["task"] / keys["protocol"] / keys["cache_sha256"][:16]


@dataclass(frozen=True)
class Block:
    task: str
    protocol: str
    seed: int
    fold: int | None
    labels: list
    frame: pd.DataFrame
    runs: dict
    probabilities: dict

    def scope(self):
        return {"task": self.task, "protocol": self.protocol, "seed": self.seed, "fold": self.fold}


def verify_source():
    actual = source_sha256()
    if actual != EXECUTION_SOURCE:
        raise ValueError("Research execution source changed; revalidate against the archived implementation")
    return actual


def cache_spec(root, run):
    directory = run.cache_path(root)
    seal = read_json(directory / "manifest.json")
    spec = seal["spec"]
    identity = run.identity
    if (seal["spec_sha256"] != fingerprint(spec) or seal["spec_sha256"] != identity["cache_sha256"]
            or seal["embedding_sha256"] != identity["embedding_sha256"]
            or spec["parameters"] != {**run.settings["fasttext"], "seed": identity["seed"]}
            or any(spec[k] != identity[k] for k in ("task", "protocol", "split_sha256", "corpus_sha256", "source_sha256"))
            or spec["format"] != "research_fasttext_v1" or set(seal["files"]) != set(CACHE_FILES)
            or not all((directory / name).is_file() for name in CACHE_FILES)):
        raise ValueError(f"FastText artifact mismatch: {directory}")
    return directory, spec


def inventory(root, task):
    manifest = load_manifest(root / "data" / task)
    indexed, cv_seeds, final_seed, source, _, _ = _inventory(root, task, manifest)
    if tuple(cv_seeds) != SEEDS or final_seed != 42 or source != ARCHIVED_SOURCE:
        raise ValueError(f"{task}: unexpected archived source or protocol")
    result = {}
    for (protocol, seed, fold, model), (directory, identity, partition) in indexed.items():
        record = read_json(directory / "config.json")
        metrics = read_json(directory / "metrics.json")
        if (metrics["test_sha256"] != fingerprint(metrics["test"])
                or set(metrics["test_files"]) != set(TEST_FILES)
                or set(record["files"]) != set(TRAIN_FILES)
                or not all((directory / f).is_file() for f in (*TEST_FILES, *TRAIN_FILES))):
            raise ValueError(f"Missing artifact or invalid metric seal: {directory}")
        result.setdefault((protocol, seed, fold), {})[model] = Run(
            directory, identity, record["settings"], partition, record["split"]["rows"], record["files"], metrics)
    for models in result.values():
        paired = ("split_sha256", "corpus_sha256", "embedding_sha256", "cache_sha256", "vocab_size")
        if len({tuple(run.identity[k] for k in paired) for run in models.values()}) != 1:
            raise ValueError("Paired models disagree on split or embedding identity")
        if any(run.sizes != models["e1"].sizes for run in models.values()):
            raise ValueError("Paired models disagree on partition sizes")
        cache_spec(root, models["e1"])
    return manifest, result


def dry_plan(root, tasks, *, batch_size):
    execution = verify_source()
    jobs, planned = [], []
    for task in tasks:
        manifest, splits = inventory(root, task)
        for (protocol, seed, fold), models in splits.items():
            run = models["e1"]
            directory = run.cache_path(root)
            planned.append({"task": task, "protocol": protocol, "seed": seed, "fold": fold,
                            "test_rows": run.sizes["test"], "split_sha256": run.identity["split_sha256"],
                            "dataset_sha256": manifest["dataset_sha256"],
                            "fasttext_array_bytes": sum((directory / f).stat().st_size for f in ("matrix.npy", "ngrams.npy"))})
            jobs.extend({"identity": m.identity, "checkpoint": m.files["best_model.pt"],
                         "predictions": m.metrics["test_files"]["predictions.csv"], "test": m.metrics["test_sha256"]}
                        for m in models.values())
    return {"prediction_files": len(jobs), "paired_cv_folds": sum(p["protocol"] == "cv" for p in planned),
            "fixed_holdouts": sum(p["protocol"] == "holdout" for p in planned),
            "attention_checkpoint_loads": 3 * len(planned), "embedding_caches": len(planned), "batch_size": batch_size,
            "attention_document_passes": 3 * sum(p["test_rows"] for p in planned),
            "attention_batches": 3 * sum(ceil(p["test_rows"] / batch_size) for p in planned),
            "fasttext_fits": 0, "neural_training_jobs": 0, "archive_source_sha256": ARCHIVED_SOURCE,
            "execution_source_sha256": execution,
            "archive_sha256": fingerprint(sorted(jobs, key=lambda x: x["identity"]["job_sha256"])), "splits": planned,
            "verification": "Metadata and file presence only. No prediction rows, model tensors or text opened."}


def _prediction(run, expected, labels):
    path = run.path / "predictions.csv"
    frame, _ = read_split(path, run.metrics["test_files"]["predictions.csv"])
    frame = frame.set_index("row_id", verify_integrity=True)
    if len(frame) != len(expected) or set(frame.index) != set(expected.index):
        raise ValueError(f"Prediction row IDs differ from the sealed cohort: {path}")
    frame = frame.reindex(expected.index)
    keys = ["text_hash", "year", "true_label"]
    if not frame[keys].equals(expected[keys]) or not frame["predicted_label"].isin(labels).all():
        raise ValueError(f"Prediction hash, year or labels disagree with the sealed cohort: {path}")
    probabilities = frame[[f"probability_{label}" for label in labels]].to_numpy(dtype=float)
    if (not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all()
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=2e-6)
            or not np.array_equal(np.asarray(labels)[probabilities.argmax(axis=1)], frame["predicted_label"])
            or not frame["is_correct"].eq((frame["true_label"] == frame["predicted_label"]).map(str)).all()):
        raise ValueError(f"Invalid archived probabilities or correctness: {path}")
    metrics = _scores(frame["true_label"], frame["predicted_label"], labels)
    if any(not np.isclose(old, run.metrics["test"][k], rtol=0, atol=1e-12) for k, old in metrics.items()):
        raise ValueError(f"Prediction scores disagree with the archived metrics: {path}")
    return frame["predicted_label"], probabilities


def _raw_metadata(raw_path, raw_sha, cohort):
    if file_sha256(raw_path) != raw_sha:
        raise ValueError("Raw CSV fingerprint mismatch")
    raw, _ = read_csv_safely(raw_path)
    raw.index = (raw.index + 1).astype(str)
    ids = pd.Index(cohort["row_id"].unique())
    if not ids.isin(raw.index).all():
        raise ValueError("A sealed row ID is absent from the raw source")
    raw = raw.loc[ids, ["content", "type_text", "agency"]]
    return pd.DataFrame({"feedback_type": raw["type_text"].map(clean_label).replace("", "(missing)"),
                         "raw_agency": raw["agency"].map(clean_label),
                         "normalized_hash": raw["content"].map(_normalized_hash)})


def blocks(root, task, raw_sha, *, raw_path=None):
    manifest, runs = inventory(root, task)
    _, dev, holdout = _load_cohort(root, task, raw_sha)
    lengths = dev["clean_content"].str.split().str.len()
    cuts = lengths.quantile([1 / 3, 2 / 3], interpolation="linear").tolist()
    labels = manifest["labels"]
    if raw_path is not None:
        metadata = _raw_metadata(raw_path, raw_sha, pd.concat([dev, holdout]))
        dev, holdout = (_enrich(f, metadata, task, 255) for f in (dev, holdout))
    folds = [(("cv", seed, fold), frame) for seed in SEEDS
             for fold, frame in enumerate(cv_folds(dev, seed, 5), 1)]
    result = []
    for slot, sealed in [*folds, (("holdout", 42, None), holdout)]:
        protocol, seed, fold = slot
        models = runs[slot]
        partition = {"test": fingerprint(sealed[IDENTITY].to_dict("records"))}
        if protocol == "holdout":
            partition["fixed_test_file"] = manifest["files"]["test"]
        else:
            partition["test_labels"] = fingerprint(sealed[COLUMNS].to_dict("records"))
        expected = sealed.rename(columns={"label_name": "true_label"}).set_index("row_id", verify_integrity=True)
        tokens = expected["clean_content"].str.split().str.len()
        expected = expected.assign(clean_tokens=tokens, model_tokens=tokens.clip(upper=255),
                                   length_group=np.asarray(LENGTH_GROUPS)[np.searchsorted(cuts, tokens, side="left")])
        probabilities = {}
        for model, run in models.items():
            if (any(run.partition.get(k) != v for k, v in partition.items()) or run.sizes["test"] != len(sealed)
                    or run.sizes["train"] <= 0
                    or sum(run.sizes.values()) != len(dev) + (len(holdout) if protocol == "holdout" else 0)):
                raise ValueError(f"Sealed evaluation partition mismatch: {run.path}")
            expected[model], probabilities[model] = _prediction(run, expected, labels)
        result.append(Block(task, protocol, seed, fold, labels, expected, models, probabilities))
    return result, cuts
