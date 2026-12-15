"""Exploratory post-hoc analysis of sealed E1–E4 predictions."""

import argparse
import json
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from src.analysis.fixed_length_stats import TOLERANCE, confusion_metrics, corrected_paired, holm, paired_bootstrap
from src.analysis.length import _inventory, _predictions, _statistics
from src.preprocessing.dataset import check_split_integrity, cv_folds, load_manifest, text_hash
from src.preprocessing.cleaner import TYPE_SETTINGS, _text
from src.preprocessing.text import clean_label, read_csv_safely
from src.utils.config import load_config
from src.utils.io import IDENTITY, MODELS, ROOT, TASKS, artifact_path, csv, file_sha256, read_json, read_split, write_json

BINS = ("1-20", "21-30", "31-44", "45-60", "61-100", "101+")
OVERLAP = "45+"
ALL_TYPES = "ALL"
BASE_TYPES = ("Өргөдөл", "Санал хүсэлт", "Гомдол", "Шүүмжлэл")
STAGES = ("raw_tokens", "clean_tokens", "model_tokens")
METRICS = ("accuracy", "macro_f1", "macro_precision", "macro_recall")
MIN_FOLD_N, MIN_FOLD_CLASS = 30, 5
MIN_BOOTSTRAP_N, MIN_BOOTSTRAP_CLASS = 100, 10
BOOTSTRAPS, BOOTSTRAP_SEED = 2000, 20261213


def fixed_bins(tokens):
    if (tokens < 1).any():
        raise ValueError("Evaluated text lengths must be positive")
    return np.asarray(BINS)[np.searchsorted([20, 30, 44, 60, 100], tokens, side="left")]


def _family(group):
    return "overlapping_45_plus" if group == OVERLAP else "fixed_disjoint_bins"


def _strata(frame, types, basis="clean_tokens"):
    bins = fixed_bins(frame[basis])
    for feedback in types:
        selected = np.ones(len(frame), dtype=bool) if feedback == ALL_TYPES else frame["feedback_type"].eq(feedback).to_numpy()
        for group in (*BINS, OVERLAP):
            length_mask = frame[basis].ge(45).to_numpy() if group == OVERLAP else bins == group
            yield feedback, group, frame.loc[selected & length_mask], int(selected.sum())


def _load_cohort(root, task, raw_sha):
    folder = root / "data" / task
    manifest = load_manifest(folder)
    if manifest["task"] != task or manifest["raw_sha256"] != raw_sha:
        raise ValueError(f"Raw CSV and {task} manifest disagree")
    files = manifest["files"]
    development, _ = read_split(folder / "development.csv", files["development"])
    fixed, _ = read_split(folder / "test.csv", files["test"])
    ids, _ = read_split(folder / "test_ids.csv", files["test_ids"])
    check_split_integrity({"development": development, "fixed_test": fixed})
    labels = dict(enumerate(manifest["labels"]))
    for subset, frame in (("development", development), ("test", fixed)):
        if len(frame) != manifest["rows"][subset] or not frame["label_name"].eq(frame["label"].astype(int).map(labels)).all():
            raise ValueError(f"Invalid labels or sizes for {task}/{subset}")
    if not fixed[IDENTITY].equals(ids):
        raise ValueError(f"Fixed IDs do not match {task} holdout")
    return manifest, development, fixed


def _normalized_hash(value):
    normalized = _text(value)
    return text_hash(normalized) if normalized is not None else ""


def _enrich(frame, raw_rows, task, max_len):
    joined = frame.join(raw_rows, on="row_id", validate="one_to_one")
    if not joined["text_hash"].eq(joined["normalized_hash"]).all():
        raise ValueError(f"{task}: sealed row ID or reconstructed raw text hash mismatch")
    expected = (joined["feedback_type"].map(TYPE_SETTINGS["label_map"]) if task == "binary" else joined["raw_agency"])
    if not joined["label_name"].eq(expected).all():
        raise ValueError(f"{task}: raw feedback category or agency does not agree with the sealed class")
    clean = joined["clean_content"].map(lambda text: len(text.split()))
    return (joined.drop(columns=["normalized_hash", "raw_agency"])
            .assign(clean_tokens=clean, model_tokens=clean.clip(upper=max_len), truncated=clean.gt(max_len)))


def _describe(frame, task, split, types):
    statistics, counts = [], []
    for feedback in types:
        selected = frame if feedback == ALL_TYPES else frame.loc[frame["feedback_type"].eq(feedback)]
        truncated = int(selected["truncated"].sum())
        for basis in STAGES:
            statistics.append({"task": task, "cohort_split": split, "feedback_type": feedback, "length_basis": basis,
                               "support": len(selected), "truncated_rows": truncated,
                               "truncation_rate": truncated / len(selected) if len(selected) else np.nan,
                               **_statistics(selected[basis])})
    for basis in STAGES:
        for feedback, group, part, total in _strata(frame, types, basis):
            truncated = int(part["truncated"].sum())
            counts.append({"task": task, "cohort_split": split, "feedback_type": feedback, "length_basis": basis,
                           "length_group": group, "comparison_family": _family(group), "support": len(part),
                           "share_within_type": len(part) / total if total else np.nan, "truncated_rows": truncated,
                           "truncation_rate": truncated / len(part) if len(part) else np.nan})
    return statistics, counts


def _evaluation_blocks(root, task, manifest, development, fixed):
    runs, seeds, holdout, source, config, max_len = _inventory(root, task, manifest)
    if seeds != [42, 123, 2026] or holdout != 42:
        raise ValueError(f"{task}: expected the approved CV and holdout seeds")
    labels = manifest["labels"]
    mapping = {name: i for i, name in enumerate(labels)}

    def predictions(protocol, seed, fold, sealed):
        enriched = ["feedback_type", *STAGES, "truncated"]
        aligned = _predictions(runs, protocol, seed, fold, sealed.assign(length_group=""), labels, manifest["files"]["test"])
        aligned = aligned.join(sealed.set_index("row_id")[enriched], validate="one_to_one")
        return aligned[["true_label", *MODELS]].apply(lambda col: col.map(mapping)).join(aligned[enriched])

    folds, pooled = {}, {}
    for seed in seeds:
        for fold, sealed in enumerate(cv_folds(development, seed, 5), start=1):
            path = runs["cv", seed, fold, "e1"][0]
            sizes = read_json(path / "config.json")["split"]["rows"]
            if sizes["test"] != len(sealed) or sum(sizes.values()) != len(development) or sizes["train"] <= 0:
                raise ValueError(f"Invalid CV split sizes: {path}")
            folds[seed, fold] = predictions("cv", seed, fold, sealed), sizes["test"] / sizes["train"]
        oof = pd.concat([folds[seed, fold][0] for fold in range(1, 6)], verify_integrity=True)
        if set(oof.index) != set(development["row_id"]):
            raise ValueError(f"{task} seed {seed}: pooled OOF does not cover development exactly once")
        pooled[seed] = oof.reindex(development["row_id"])
        if not pooled[seed]["true_label"].equals(pooled[seeds[0]]["true_label"]):
            raise ValueError(f"{task}: pooled OOF true class changed between seeds")

    fixed_predictions = predictions("holdout", holdout, None, fixed)
    return folds, pooled, fixed_predictions, {"dataset_sha256": manifest["dataset_sha256"], "source_sha256": source,
                                             "config_sha256": config, "max_len": max_len, "prediction_files": len(runs),
                                             "cv_seeds": seeds, "holdout_seed": holdout}


def _class_support(part, classes):
    return np.bincount(part["true_label"].to_numpy(dtype=int), minlength=classes)


def _direction(delta):
    if pd.isna(delta):
        return "empty"
    return "increase" if delta > TOLERANCE else "decrease" if delta < -TOLERANCE else "tie"


def _metrics(frame, labels, types, scope):
    classes = len(labels)
    rows, supports = [], []
    for feedback, group, part, _ in _strata(frame, types):
        support = _class_support(part, classes)
        keys = {**scope, "feedback_type": feedback, "length_group": group, "comparison_family": _family(group)}
        supports.extend({**keys, "target_class": label, "support": int(n)} for label, n in zip(labels, support))
        scores = {}
        for model in MODELS:
            if part.empty:
                scores[model] = dict.fromkeys(METRICS, np.nan)
            else:
                keys_cm = classes * part["true_label"].to_numpy(dtype=int) + part[model].to_numpy(dtype=int)
                cm = np.bincount(keys_cm, minlength=classes**2).reshape(classes, classes)
                scores[model] = confusion_metrics(cm)
        for model, values in scores.items():
            delta = values["macro_f1"] - scores["e1"]["macro_f1"]
            rows.append({**keys, "model": model.upper(), "support": len(part),
                         "supported_classes": int(np.count_nonzero(support)), "min_class_support": int(support.min()),
                         **values, "macro_f1_delta": delta, "direction": _direction(delta)})
    return rows, supports


def _inference(metrics, pooled, fixed, labels, types, *, rng):
    classes = len(labels)
    results = []
    fold_scores = metrics.loc[metrics["evaluation"].eq("cv_fold")].groupby(["feedback_type", "length_group", "model"])
    seed_scores = metrics.loc[metrics["evaluation"].eq("pooled_oof")].groupby(["feedback_type", "length_group", "model"])
    holdout_scores = metrics.loc[metrics["evaluation"].eq("final_holdout")].set_index(["feedback_type", "length_group", "model"])
    for scope, saved in (("cv", list(pooled.values())), ("final_holdout", [fixed])):
        for feedback, group, part, _ in _strata(saved[0], types):
            y = part["true_label"].to_numpy(dtype=int)
            support = _class_support(part, classes)
            bootstrap_ok = len(part) >= MIN_BOOTSTRAP_N and support.min() >= MIN_BOOTSTRAP_CLASS
            for model in MODELS[1:]:
                key = (feedback, group, model.upper())
                row = {"task": metrics["task"].iat[0], "evaluation": scope, "feedback_type": feedback,
                       "length_group": group, "comparison_family": _family(group), "model": key[-1],
                       "distinct_support": len(part), "supported_classes": int(np.count_nonzero(support)),
                       "min_class_support": int(support.min()), "bootstrap_status": "low_support",
                       "bootstrap_target": "mean_seed_pooled_oof" if scope == "cv" else "final_holdout",
                       "test_status": "not_run_for_holdout", "p_raw": np.nan}
                if scope == "cv":
                    folds = fold_scores.get_group(key)
                    delta = folds["macro_f1_delta"]
                    qualifies = (len(folds) == 15 and delta.notna().all() and folds["support"].min() >= MIN_FOLD_N
                                 and folds["min_class_support"].min() >= MIN_FOLD_CLASS)
                    row.update(cv_fold_delta_mean=delta.mean(), cv_scored_folds=int(delta.count()),
                               cv_min_fold_support=int(folds["support"].min()),
                               cv_min_fold_class_support=int(folds["min_class_support"].min()), test_status="low_support")
                    if qualifies:
                        row.update(corrected_paired(delta, folds["test_train_ratio"]))
                    row["bootstrap_delta_estimate"] = seed_scores.get_group(key)["macro_f1_delta"].mean()
                else:
                    row["bootstrap_delta_estimate"] = holdout_scores.loc[key, "macro_f1_delta"]
                if bootstrap_ok:
                    values = np.stack([f.loc[part.index, ["e1", model]].to_numpy(dtype=int) for f in saved], axis=1)
                    low, high = paired_bootstrap(y, values, classes, repeats=BOOTSTRAPS, rng=rng)
                    row.update(bootstrap_ci_low=low, bootstrap_ci_high=high, bootstrap_status="computed")
                results.append(row)
    return results


def _analyze_task(root, task, cohort, raw_rows, rng):
    manifest, development, fixed = cohort
    development, fixed = (_enrich(frame, raw_rows, task, 255) for frame in (development, fixed))
    full = pd.concat([development, fixed], ignore_index=True)
    types = (ALL_TYPES, *BASE_TYPES, *sorted(set(full["feedback_type"]) - set(BASE_TYPES)))
    statistics, distribution, rows, supports = [], [], [], []
    for split, frame in (("full_cohort", full), ("development", development), ("final_holdout", fixed)):
        description, counts = _describe(frame, task, split, types)
        statistics.extend(description)
        distribution.extend(counts)

    folds, pooled, final, provenance = _evaluation_blocks(root, task, manifest, development, fixed)
    blocks = [("cv_fold", seed, fold, frame, ratio) for (seed, fold), (frame, ratio) in folds.items()]
    blocks += [("pooled_oof", seed, None, frame, None) for seed, frame in pooled.items()]
    blocks.append(("final_holdout", provenance["holdout_seed"], None, final, None))
    for edition, seed, fold, frame, ratio in blocks:
        scope = {"task": task, "evaluation": edition, "seed": seed, "fold": fold, "test_train_ratio": ratio}
        metrics, classes = _metrics(frame, manifest["labels"], types, scope)
        rows.extend(metrics)
        supports.extend(classes)
    metrics = pd.DataFrame(rows)
    return {"type_length_statistics": statistics, "length_distribution": distribution, "metrics": rows,
            "class_support": supports, "paired_inference": _inference(metrics, pooled, final, manifest["labels"], types, rng=rng)}, provenance


def _cv_summary(metrics):
    folds = metrics.loc[metrics["evaluation"].eq("cv_fold")]
    keys = ["task", "feedback_type", "length_group", "comparison_family", "model"]
    summary = folds.groupby(keys, sort=False).agg(
        folds=("support", "size"), scored_folds=("macro_f1", "count"), support_mean=("support", "mean"),
        support_min=("support", "min"), support_max=("support", "max"),
        **{metric: (metric, "mean") for metric in (*METRICS, "macro_f1_delta")},
        **{metric + "_std": (metric, "std") for metric in (*METRICS, "macro_f1_delta")},
        **{name: ("direction", lambda value, name=name: int(value.eq(name).sum())) for name in ("increase", "decrease", "tie")},
    ).reset_index()
    return summary.assign(evaluation="cv_fold_mean", direction=summary["macro_f1_delta"].map(_direction))


def analyze(root, raw_path, approved_raw_sha, *, output_dir=None):
    from src.analysis.fixed_length_figures import save_figures

    output = Path(output_dir) if output_dir is not None else (root / "analysis/fixed_length")
    if output.exists():
        raise FileExistsError(f"Analysis output already exists: {output}")
    raw_sha = file_sha256(raw_path)
    if raw_sha != approved_raw_sha:
        raise ValueError("Raw CSV fingerprint differs from the approved research source")
    raw, encoding = read_csv_safely(raw_path)
    raw.index = (raw.index + 1).astype(str)
    raw["feedback_type"] = raw["type_text"].map(clean_label).replace("", "(missing)")
    if raw["feedback_type"].eq(ALL_TYPES).any():
        raise ValueError("Raw feedback category collides with aggregate label")
    raw["raw_tokens"] = raw["content"].map(lambda text: len(text.split()))
    cohorts = {task: _load_cohort(root, task, raw_sha) for task in TASKS}
    row_ids = set.union(*(set(part["row_id"]) for _, dev, fixed in cohorts.values() for part in (dev, fixed)))
    if not row_ids.issubset(raw.index):
        raise ValueError("The approved cohort contains row IDs absent from the raw CSV")
    raw_rows = raw.loc[sorted(row_ids), ["content", "agency", "feedback_type", "raw_tokens"]].copy()
    raw_rows["normalized_hash"] = raw_rows.pop("content").map(_normalized_hash)
    raw_rows["raw_agency"] = raw_rows.pop("agency").map(clean_label)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows, provenance = {}, {}
    for task in TASKS:
        tables, provenance[task] = _analyze_task(root, task, cohorts[task], raw_rows, rng)
        for key, records in tables.items():
            rows.setdefault(key, []).extend(records)
    frames = {name: pd.DataFrame(data) for name, data in rows.items()}
    raw_counts = raw.groupby("feedback_type", sort=True)["raw_tokens"]
    frames["raw_source_type_counts"] = pd.DataFrame(
        [{"feedback_type": feedback, "support": len(series), **_statistics(series)} for feedback, series in raw_counts])
    frames["cv_summary"] = _cv_summary(frames["metrics"])
    inference = frames["paired_inference"]
    inference["p_holm"] = inference.groupby("comparison_family", sort=False)["p_raw"].transform(holm)
    inference["holm_family_size"] = inference.groupby("comparison_family", sort=False)["p_raw"].transform("count")
    inference["reject_at_0_05"] = inference["p_holm"].lt(0.05).where(inference["p_holm"].notna(), None)
    focus = pd.concat([frames["cv_summary"], frames["metrics"]], ignore_index=True)
    frames["binary_focus"] = focus.loc[focus["task"].eq("binary") & focus["length_group"].isin(("31-44", OVERLAP))]

    summary = {
        "analysis": "Exploratory post-hoc analysis after inspection of the final holdout",
        "prediction_files": sum(item["prediction_files"] for item in provenance.values()),
        "raw_csv_sha256": raw_sha, "raw_csv_encoding": encoding, "raw_snapshot_rows": len(raw),
        "verified_unique_raw_row_ids_across_tasks": len(raw_rows),
        "raw_join": "One-based parsed CSV row number. Archived cleaning replay rebuilt each selected text hash.",
        "configuration": provenance, "bins": list(BINS), "overlapping_exploratory_group": OVERLAP,
        "method": {
            "length_basis": "Model comparisons use clean pre-truncation whitespace count. Raw counts use whitespace before cleaning. Model input counts are min(clean, 255), excluding padding.",
            "metrics": "Macro metrics average over all task labels, zero for undefined classes. Single-label cells are descriptive. Empty cells have no metrics.",
            "corrected_test": "Two-sided corrected repeated-CV paired t-test on 15 paired fold Macro-F1 deltas. SE = sample_SD * sqrt(1/15 + mean(full test rows / optimization train rows)). Validation rows excluded from train sizes. Uses the full split ratio for subgroup scores as an approximation.",
            "test_quality": {"minimum_rows_per_fold": MIN_FOLD_N, "minimum_per_task_class_per_fold": MIN_FOLD_CLASS},
            "bootstrap": "Nominal 95% percentile paired CI, stratified by true class and clustered by unique row_id. Uses the same sampled rows for both models and all OOF seeds. CV bootstrap targets the mean of three seed-pooled Macro-F1 differences. Holdout CI is descriptive. Intervals condition on the saved predictions.",
            "bootstrap_quality": {"minimum_unique_rows": MIN_BOOTSTRAP_N, "minimum_per_task_class": MIN_BOOTSTRAP_CLASS,
                                  "replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED},
            "holm": "Two-sided corrected CV p-values adjusted over eligible comparisons across tasks, types, bins and candidate models. 45+ has a separate exploratory family. Bootstrap intervals are nominal.",
            "references": {"corrected_cv": "https://ml.cms.waikato.ac.nz/publications/2004/bouckaert-frank.pdf#page=4",
                           "holm": "https://www.jstor.org/stable/4615733"},
        },
        "cohort_type_counts": json.loads(
            frames["type_length_statistics"].query("cohort_split == 'full_cohort' and length_basis == 'clean_tokens'")
            [["task", "feedback_type", "support", "truncated_rows", "truncation_rate"]].to_json(orient="records")
        ),
        "binary_focus_deltas": json.loads(
            frames["binary_focus"].query("feedback_type == 'ALL' and evaluation != 'cv_fold'")
            [["evaluation", "seed", "length_group", "model", "support", "support_mean", "macro_f1", "macro_f1_delta"]]
            .to_json(orient="records")
        ),
        "binary_focus_inference": json.loads(
            inference.query("task == 'binary' and feedback_type == 'ALL' and length_group in ['31-44', '45+']")
            .reindex(columns=["evaluation", "length_group", "model", "distinct_support", "cv_fold_delta_mean",
                              "p_raw", "p_holm", "test_status", "bootstrap_delta_estimate", "bootstrap_ci_low",
                              "bootstrap_ci_high", "bootstrap_status"]).to_json(orient="records")
        ),
        "figures": ["binary_fixed_length.png", "agency12_fixed_length.png", "binary_focus.png"],
        "artifact_rows": {name + ".csv": len(frame) for name, frame in frames.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # A sibling directory inherits the report parent's permissions on Windows.
    stage = output.with_name(f".fixed_length_{uuid4().hex}")
    stage.mkdir()
    try:
        for key, frame in frames.items():
            csv(stage / f"{key}.csv", frame)
        save_figures(stage, frames, BINS, OVERLAP)
        write_json(stage / "analysis_summary.json", summary)
        stage.rename(output)
    finally:
        if stage.is_dir():
            for file in stage.iterdir():
                file.unlink()
            stage.rmdir()
    return summary


def main(argv=None):
    from pathlib import Path
    from src.utils.logger import run_logging
    from src.utils.run_context import allocate_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, help="Runs/data root to analyze")
    args = parser.parse_args(argv)
    cfg = load_config()
    root = artifact_path(args.input_root) if args.input_root else artifact_path(
        ROOT / cfg["paths"].get("archive_dir", "outputs/archive") / "research_results" / "artifacts" / "research"
    )
    ctx = allocate_run(
        "analysis",
        logs_root=artifact_path(ROOT / cfg["paths"].get("logs_dir", "logs")),
        outputs_root=artifact_path(ROOT / cfg["paths"].get("outputs_dir", "outputs")),
    )
    with run_logging(ctx.log_dir):
        target = ctx.output_dir / "fixed_length"
        result = analyze(root, ROOT / cfg["paths"]["raw_csv"], cfg["dataset"]["raw_sha256"], output_dir=target)
    print(f"{result['prediction_files']} verified prediction files: {target}")


if __name__ == "__main__":
    main()
