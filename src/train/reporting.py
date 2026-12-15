"""Report independent cohorts, paired scores, and verified 5-fold OOF metrics."""

from itertools import combinations, product
import logging
from statistics import mean, stdev

import pandas as pd

from src.preprocessing.dataset import cv_folds, load_manifest
from src.train.evaluation import report_scores
from src.utils.io import IDENTITY, MODELS, csv, read_split

LOGGER = logging.getLogger(__name__)

COHORT = ("task", "protocol", "dataset_sha256", "config_sha256", "source_sha256")
METRICS = ("macro_f1", "accuracy", "micro_f1", "weighted_f1")


def _metrics(row):
    return {name: row[name] for name in METRICS}


def _oof(base, scope, seed, jobs, folds):
    task = scope["task"]
    folder = base / task
    manifest = load_manifest(folder)
    if manifest["dataset_sha256"] != scope["dataset_sha256"]:
        raise ValueError("OOF predictions belong to a different development cohort")
    development = read_split(folder / "development.csv", manifest["files"]["development"])[0]
    expected_folds = cv_folds(development, seed, folds)
    columns = [*IDENTITY, "true_label", "predicted_label"]
    labels = manifest["labels"]
    predictions = []
    for fold, path in jobs:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=columns)
        expected = expected_folds[fold - 1][[*IDENTITY, "label_name"]].rename(columns={"label_name": "true_label"})
        keys = [*IDENTITY, "true_label"]
        if (len(frame) != len(expected) or frame.duplicated(IDENTITY).any()
                or set(frame[keys].itertuples(index=False, name=None)) != set(expected[keys].itertuples(index=False, name=None))
                or not frame["predicted_label"].isin(labels).all()):
            raise ValueError(f"OOF predictions do not match their sealed fold: {path}")
        predictions.append(frame)
    pooled = pd.concat(predictions, ignore_index=True)
    if pooled["row_id"].duplicated().any() or pooled["text_hash"].duplicated().any() or len(pooled) != len(development):
        raise ValueError("OOF predictions must cover every development row exactly once per seed")
    mapping = {label: i for i, label in enumerate(labels)}
    true = pooled["true_label"].map(mapping).to_numpy(dtype=int)
    predicted = pooled["predicted_label"].map(mapping).to_numpy(dtype=int)
    return _metrics(report_scores(true, predicted, labels)[0]), len(pooled)


def _summarize(base, scope, jobs, repeat_seeds, folds):
    protocol = scope["protocol"]
    positions = {(row["seed"], row["fold"]) for row in jobs}
    seen = sorted({seed for seed, _ in positions})
    seeds = sorted(set(seen) | set(repeat_seeds)) if protocol == "repeated-holdout" else seen
    if protocol == "cv":
        positions = set(product(seeds, range(1, folds + 1)))
    else:
        positions = {(seed, None) for seed in seeds}
    indexed, split_keys = {}, {}
    for row in jobs:
        key = (row["seed"], row["fold"])
        identity = row["split"]
        if key not in positions or (key, row["model"]) in indexed:
            raise ValueError(f"Unexpected or duplicate {protocol} run for {key}, {row['model']}")
        if split_keys.setdefault(key, identity) != identity:
            raise ValueError(f"Runs disagree on split or embedding for {key}")
        indexed[key, row["model"]] = row

    rows = []
    for seed, fold in sorted(positions):
        for model in MODELS:
            job = indexed.get(((seed, fold), model), {})
            status = "complete" if "test" in job else "trained" if job else "missing"
            for phase in ("validation", "test"):
                result = job.get(phase)
                rows.append({**scope, "level": "job", "seed": seed, "fold": fold, "model": model, "phase": phase,
                             "evaluation_status": status, "complete": result is not None,
                             **(_metrics(result) if result else {}),
                             **({"epoch": result["epoch"], "job_sha256": job["job_sha256"]} if result else {})})
        for first, second in combinations(MODELS, 2):
            for phase in ("validation", "test"):
                left = indexed.get(((seed, fold), first), {}).get(phase)
                right = indexed.get(((seed, fold), second), {}).get(phase)
                if left is not None and right is not None:
                    rows.append({**scope, "level": "paired", "seed": seed, "fold": fold, "model": second,
                                 "baseline_model": first, "phase": phase, "complete": True,
                                 "macro_f1_difference": right["macro_f1"] - left["macro_f1"]})

    for model, phase in product(MODELS, ("validation", "test")):
        completed = [r[phase] for r in jobs if r["model"] == model and phase in r]
        stats = {metric: mean(r[metric] for r in completed) if completed else None for metric in METRICS}
        stats.update({metric + "_std": stdev(r[metric] for r in completed) if len(completed) > 1 else None for metric in METRICS})
        rows.append({**scope, "level": "mean", "model": model, "phase": phase,
                     "completed_jobs": len(completed), "expected_jobs": len(positions),
                     "complete": len(completed) == len(positions), **stats})

    if protocol == "cv":
        for seed, model in product(seeds, MODELS):
            evaluated = [(fold, indexed[(seed, fold), model]["predictions"]) for fold in range(1, folds + 1)
                         if "test" in indexed.get(((seed, fold), model), {})]
            complete = len(evaluated) == folds
            scores, count = _oof(base, scope, seed, evaluated, folds) if complete else ({}, None)
            rows.append({**scope, "level": "oof", "model": model, "seed": seed, "phase": "test", "complete": complete,
                         "completed_jobs": len(evaluated), "expected_jobs": folds, "pooled_rows": count, **scores})
    return rows


def report(
    output,
    tasks,
    protocols,
    *,
    dry_run=False,
    repeat_seeds=(42, 123, 2024, 2026, 777),
    folds=5,
    data_root=None,
    runs_root=None,
    summary_output_dir=None,
):
    from src.train.experiment import _completed

    resolved_data = data_root if data_root is not None else (output / "data")
    resolved_runs = runs_root if runs_root is not None else (output / "runs")
    summaries = []
    for task, protocol in product(tasks, protocols):
        LOGGER.info("Тайланд оруулах үр дүнг шалгаж байна. Task=%s, protocol=%s", task, protocol)
        root = resolved_runs / task / protocol
        cohorts = {}
        for path in sorted(root.glob("s*/f*/*/e*/config.json")):
            record, metrics = _completed(path.parent)
            job = record["identity"]
            if (job["task"] != task or job["protocol"] != protocol or job["model"] != path.parent.name
                    or job["model"] not in MODELS or path.parent.parent.parent.name != f"f{job['fold'] or 0}"
                    or path.parent.parent.parent.parent.name != f"s{job['seed']}"):
                raise ValueError(f"Run stored in the wrong Research scope: {path}")
            key = tuple(job[field] for field in COHORT)
            cohorts.setdefault(key, []).append({**metrics, "seed": job["seed"], "fold": job["fold"], "model": job["model"],
                                                "job_sha256": job["job_sha256"], "predictions": path.with_name("predictions.csv"),
                                                "split": tuple(job[k] for k in ("split_sha256", "corpus_sha256", "embedding_sha256"))})
        if not cohorts:
            LOGGER.info("Тайлагнах үр дүн олдсонгүй. Task=%s, protocol=%s", task, protocol)
            continue
        rows = [row for key, jobs in sorted(cohorts.items()) for row in
                _summarize(resolved_data, dict(zip(COHORT, key)), jobs, repeat_seeds, folds)]
        path = (summary_output_dir / f"summary_{task}_{protocol}.csv") if summary_output_dir is not None else (root / "summary.csv")
        if not dry_run:
            csv(path, pd.DataFrame(rows))
        evaluations = [row for row in rows if row["level"] == "job" and row["phase"] == "test"]
        count = sum(row["complete"] for row in evaluations)
        LOGGER.info("Тайланг %s. Task=%s, protocol=%s, дууссан үнэлгээ=%d/%d, байрлал=%s",
                    "төлөвлөлтийн горимд шалгалаа" if dry_run else "хадгаллаа",
                    task, protocol, count, len(evaluations), path)
        summaries.append({"task": task, "protocol": protocol, "completed_evaluations": count,
                          "expected_evaluations": len(evaluations), "complete": count == len(evaluations),
                          "oof_models": sum(row["level"] == "oof" and row["complete"] for row in rows),
                          "summary": str(path)})
    return {"action": "report", "summaries": summaries}
