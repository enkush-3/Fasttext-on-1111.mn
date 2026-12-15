"""Prediction-only paired reporting and disjoint length interval analysis."""

import logging
from statistics import mean, stdev

import pandas as pd

from src.train.longtext import data, jobs
from src.analysis.length import _align
from src.train.evaluation import report_scores
from src.utils.io import IDENTITY, MODELS, csv, job_lock, write_json

LOGGER = logging.getLogger("research.longtext.report")
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "micro_f1", "weighted_f1")


def _scores(frame, model, labels):
    if frame.empty:
        return dict.fromkeys(METRICS)
    mapping = dict(zip(labels, range(len(labels))))
    scores, _ = report_scores(frame["true_label"].map(mapping).to_numpy(dtype=int),
                              frame[model].map(mapping).to_numpy(dtype=int), labels)
    return {metric: scores[metric] for metric in METRICS}


def prediction_blocks(output, settings, manifest, keys):
    """Align every available model against the same sealed identity/label rows."""
    for key in keys:
        runs = jobs.inspect_runs(output, settings, manifest, key)
        roles = data.read_roles(output / "data", manifest, key)
        expected = roles.loc[roles["role"].eq("test")].rename(columns={"label_name": "true_label"})
        block = expected[[*IDENTITY, "year", "true_label", "words"]].set_index("row_id", verify_integrity=True)
        block["words"] = block["words"].astype(int)
        for model, (_, metrics) in runs.items():
            if "test" in metrics:
                block[model] = _align(jobs.run_path(output, key, model) / "predictions.csv",
                                      metrics["test_files"]["predictions.csv"], block, manifest["labels"])
        yield key, block, runs


def _pool(blocks, model, labels, expected):
    parts = [block[["text_hash", "true_label", "words", model]] for block in blocks if model in block]
    if len(parts) != data.FOLDS:
        return None
    pooled = pd.concat(parts, verify_integrity=True)
    if pooled["text_hash"].duplicated().any() or set(zip(pooled.index, pooled["text_hash"])) != expected:
        raise ValueError("OOF predictions must cover the sealed development cohort exactly once")
    if not pooled["true_label"].isin(labels).all():
        raise ValueError("Invalid LongText OOF class labels")
    return pooled


def _gain(scores, baseline):
    if scores is None or baseline is None:
        return None
    return 100 * (scores - baseline)


def _direction(delta):
    return "win" if delta > 0 else "loss" if delta < 0 else "tie"


def _save_table(directory, name, rows, columns):
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
    csv(directory / name, frame)


def _expected_development(output, manifest, percentile):
    roles = data.read_roles(output / "data", manifest, data.split_key(percentile, "holdout", None))
    return set(roles.loc[~roles["role"].eq("test"), IDENTITY].itertuples(index=False, name=None))


def summarize(output, settings, manifest, keys):
    records, pairs, aggregates, gains = [], [], [], []
    labels = manifest["labels"]
    complete_jobs = 0
    for percentile in data.PERCENTILES:
        selected = [key for key in keys if key.startswith(f"{percentile}/")]
        if not selected:
            continue
        cv = []
        for key, block, runs in prediction_blocks(output, settings, manifest, selected):
            identity = jobs.identity_for(manifest, key)
            protocol, fold = identity["protocol"], identity["fold"]
            scores = {model: _scores(block, model, labels) for model in MODELS if model in block}
            complete_jobs += len(scores)
            if protocol == "cv":
                cv.append(block)
            scope = {"percentile": percentile, "cutoff": identity["cutoff"], "protocol": protocol,
                     "seed": identity["seed"], "fold": fold}
            for model in MODELS:
                validation = runs[model][1]["validation"] if model in runs else {}
                result = scores.get(model, {})
                records.append({**scope, "model": model.upper(), "rows": len(block),
                                "status": "evaluated" if result else "trained" if validation else "missing",
                                "best_epoch": validation.get("epoch"), "split_sha256": identity["split_sha256"],
                                "config_sha256": manifest["config_sha256"],
                                **{metric: result.get(metric) for metric in METRICS}})
                if model != "e1" and result and "e1" in scores:
                    delta = _gain(result["macro_f1"], scores["e1"]["macro_f1"])
                    pairs.append({**scope, "model": model.upper(), "delta_macro_f1_pp": delta,
                                  "direction": _direction(delta), "rows": len(block)})
        if not cv:
            continue
        expected = _expected_development(output, manifest, percentile)
        for model in MODELS:
            fold_scores = [_scores(block, model, labels) for block in cv if model in block]
            results = {f"{metric}_mean": mean(r[metric] for r in fold_scores) if fold_scores else None for metric in METRICS}
            results.update({f"{metric}_sample_sd": stdev(r[metric] for r in fold_scores) if len(fold_scores) > 1 else None
                            for metric in METRICS})
            pooled = _pool(cv, model, labels, expected)
            pooled_values = _scores(pooled, model, labels) if pooled is not None else dict.fromkeys(METRICS)
            aggregates.append({"percentile": percentile, "protocol": "cv", "model": model.upper(),
                               "completed_folds": len(fold_scores), "complete": pooled is not None,
                               "oof_rows": len(pooled) if pooled is not None else None, **results,
                               **{f"pooled_oof_{metric}": value for metric, value in pooled_values.items()}})
        for model in MODELS[1:]:
            paired = [row for row in pairs if row["protocol"] == "cv" and row["percentile"] == percentile
                      and row["model"] == model.upper()]
            deltas = [row["delta_macro_f1_pp"] for row in paired]
            gains.append({"percentile": percentile, "model": model.upper(), "paired_folds": len(paired),
                          "complete": len(paired) == data.FOLDS,
                          "mean_delta_macro_f1_pp": mean(deltas) if deltas else None,
                          "sample_sd_delta_macro_f1_pp": stdev(deltas) if len(deltas) > 1 else None,
                          **{direction: sum(row["direction"] == direction for row in paired)
                             for direction in ("win", "tie", "loss")}})
    result = {"dataset_sha256": manifest["dataset_sha256"], "config_sha256": manifest["config_sha256"],
              "evaluated_jobs": complete_jobs, "expected_jobs": len(keys) * len(MODELS),
              "complete": bool(keys) and complete_jobs == len(keys) * len(MODELS),
              "blocked_percentiles": {key: value["blocked"] for key, value in manifest["percentiles"].items()
                                      if value["blocked"]}}
    directory = output / "report"
    with job_lock(directory / ".write.lock"):
        _save_table(directory, "cv_folds.csv", [r for r in records if r["protocol"] == "cv"],
                    ("percentile", "fold", "model", "status", *METRICS))
        _save_table(directory, "cv_summary.csv", aggregates, ("percentile", "model", "completed_folds"))
        _save_table(directory, "cv_paired_gains.csv", gains, ("percentile", "model", "paired_folds"))
        _save_table(directory, "paired_differences.csv", pairs, ("percentile", "protocol", "fold", "model"))
        _save_table(directory, "final_holdout.csv", [r for r in records if r["protocol"] == "holdout"],
                    ("percentile", "model", "status", *METRICS))
        write_json(directory / "summary.json", result)
    LOGGER.info("LongText тайлан хадгаллаа. Үнэлэгдсэн job=%d/%d.", complete_jobs, result["expected_jobs"])
    return result


def intervals(percentiles):
    names = list(data.PERCENTILES)
    return [(name, percentiles[name]["cutoff"], percentiles[names[index + 1]]["cutoff"] if index + 1 < len(names) else None)
            for index, name in enumerate(names)]


def _interval_rows(frame, labels, cuts, percentile, protocol):
    records = []
    for name, lower, upper in cuts[list(data.PERCENTILES).index(percentile):]:
        mask = frame["words"].ge(lower)
        if upper is not None:
            mask &= frame["words"].lt(upper)
        part = frame.loc[mask]
        counts = {label: int(part["true_label"].eq(label).sum()) for label in labels}
        warning = "Low support: fewer than 30 rows or 5 per class. Descriptive only." if (
            len(part) < 30 or min(counts.values()) < 5) else ""
        baseline = _scores(part, "e1", labels)["macro_f1"] if "e1" in part else None
        for model in MODELS:
            if model not in part:
                continue
            scores = _scores(part, model, labels)
            records.append({"training_percentile": percentile, "length_interval": name,
                            "lower_inclusive": lower, "upper_exclusive": upper, "protocol": protocol, "model": model.upper(),
                            "rows": len(part), **{f"support_{name.lower()}": count for name, count in counts.items()},
                            "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"],
                            "delta_macro_f1_pp": _gain(scores["macro_f1"], baseline),
                            "truncation_rate": float(part["words"].gt(500).mean()) if len(part) else None,
                            "warning": warning})
    return records


def posthoc(output, settings, manifest, keys):
    rows, incomplete = [], []
    labels = manifest["labels"]
    cuts = intervals(manifest["percentiles"])
    for percentile in data.PERCENTILES:
        selected = [key for key in keys if key.startswith(f"{percentile}/")]
        if not selected:
            continue
        cv = []
        for key, block, _ in prediction_blocks(output, settings, manifest, selected):
            if "/cv-" in key:
                cv.append(block)
            elif not all(model in block for model in MODELS):
                incomplete.append(key)
            else:
                rows.extend(_interval_rows(block, labels, cuts, percentile, "holdout"))
        if cv:
            if len(cv) != data.FOLDS or not all(all(model in block for model in MODELS) for block in cv):
                incomplete.append(f"{percentile}/cv")
                continue
            expected = _expected_development(output, manifest, percentile)
            # Verify baseline coverage and pool the already aligned model columns.
            _pool(cv, "e1", labels, expected)
            pooled = pd.concat(cv, verify_integrity=True)
            rows.extend(_interval_rows(pooled, labels, cuts, percentile, "cv_oof"))
    result = {"dataset_sha256": manifest["dataset_sha256"], "config_sha256": manifest["config_sha256"],
              "scope": "Exploratory post-hoc. Paired comparisons are within the same training cohort and protocol.",
              "rows": len(rows), "incomplete": incomplete, "intervals": cuts}
    directory = output / "analysis"
    with job_lock(directory / ".write.lock"):
        _save_table(directory, "disjoint_intervals.csv", rows,
                    ("training_percentile", "protocol", "length_interval", "model", "rows"))
        write_json(directory / "summary.json", result)
    LOGGER.info("Давхцалгүй уртын интервалын тайлан хадгаллаа. Мөр=%d.", len(rows))
    return result
