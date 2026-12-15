"""Exploratory Binary sensitivity to excluding original petitions at evaluation."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from src.analysis.fixed_length import (
    METRICS, MIN_FOLD_N, MIN_FOLD_CLASS, MIN_BOOTSTRAP_N, MIN_BOOTSTRAP_CLASS,
    _direction, _enrich, _evaluation_blocks, _load_cohort, _normalized_hash,
)
from src.analysis.fixed_length_stats import confusion_metrics, corrected_paired, holm, paired_bootstrap
from src.preprocessing.text import clean_label, read_csv_safely
from src.utils.config import load_config
from src.utils.io import MODELS, ROOT, artifact_path, csv, file_sha256, write_json

PETITION = "Өргөдөл"
CONTRASTS = (("P1", "P2", 1), ("P3", "P4", 45), ("P5", "P6", 101))
MODEL_NAMES = tuple(m.upper() for m in MODELS)
MIN_BOOT_REMOVED, MIN_TEST_REMOVED, MIN_FOLDS_WITH_REMOVALS = 10, 20, 12
REPLICATES, SEED = 2000, 20261213


def _conditions(frame):
    for parent, child, minimum in CONTRASTS:
        all_rows = frame.loc[frame["clean_tokens"].ge(minimum)]
        yield parent, all_rows
        yield child, all_rows.loc[all_rows["feedback_type"].ne(PETITION)]


def _support(frame):
    negative, neutral = np.bincount(frame["true_label"].to_numpy(dtype=int), minlength=2)
    n, petitions = len(frame), int(frame["feedback_type"].eq(PETITION).sum())
    return {"rows": n, "neutral_rows": int(neutral), "negative_rows": int(negative), "petition_rows": petitions,
            "neutral_rate": neutral / n if n else np.nan, "negative_rate": negative / n if n else np.nan,
            "petition_rate": petitions / n if n else np.nan, "min_class_support": int(min(negative, neutral))}


def _evaluate(frame, scope):
    subsets = dict(_conditions(frame))
    support, metrics, effects = [], [], []
    gains = {}
    for condition, part in subsets.items():
        counts = _support(part)
        support.append({**scope, "condition": condition, **counts})
        y = part["true_label"].to_numpy(dtype=int)
        for model in MODELS:
            cm = np.bincount(2 * y + part[model].to_numpy(dtype=int), minlength=4).reshape(2, 2)
            values = confusion_metrics(cm) if len(y) else dict.fromkeys(METRICS, np.nan)
            if model == "e1":
                baseline = values
            deltas = {name: values[name] - baseline[name] for name in METRICS}
            gains[condition, model] = deltas
            metrics.append({**scope, "condition": condition, "model": model.upper(), **counts, **values,
                            **{f"delta_{m}": value for m, value in deltas.items()},
                            "direction": _direction(deltas["macro_f1"])})

    for parent, child, _ in CONTRASTS:
        before, after = _support(subsets[parent]), _support(subsets[child])
        removed = before["rows"] - after["rows"]
        if removed != before["petition_rows"] or after["petition_rows"] or before["negative_rows"] != after["negative_rows"]:
            raise ValueError("Exclusion does not remove precisely the petition rows")
        for model in MODELS:
            start, end = gains[parent, model], gains[child, model]
            delta = {f"change_{m}": end[m] - start[m] for m in METRICS}
            effects.append({**scope, "comparison": f"{parent}-{child}", "with_petitions": parent,
                            "without_petitions": child, "model": model.upper(), "rows": after["rows"],
                            "rows_before": before["rows"], "removed_petitions": removed,
                            "removed_rate": before["petition_rate"], "min_class_support": after["min_class_support"],
                            **{f"with_gain_{m}": start[m] for m in METRICS}, **{f"without_gain_{m}": end[m] for m in METRICS},
                            **delta, "direction": _direction(delta["change_macro_f1"])})
    return support, metrics, effects


def _summary(table, keys, columns):
    return (table.loc[table["evaluation"].eq("cv_fold")].groupby(keys, sort=False).agg(
        folds=("rows", "size"), rows_mean=("rows", "mean"), rows_min=("rows", "min"),
        scored_folds=(columns[0], "count"),
        **{f"{name}_mean": (name, "mean") for name in columns},
        **{f"{name}_std": (name, "std") for name in columns},
    ).reset_index())


def _nested_bootstrap(truth, predictions, petitions, *, repeats, rng):
    """Draw parent row weights once and use the identical weights for retained rows.

    Compress identical joint predictions across saved seeds and models into
    multinomial cells, as in the fixed-length analysis.
    """
    _, seeds, _ = predictions.shape
    cm = np.zeros((2, repeats, seeds, 2, 2, 2))
    for excluded in (0, 1):
        for label in (0, 1):
            rows = predictions[(petitions == excluded) & (truth == label)].reshape(-1, seeds * 2)
            if not len(rows):
                continue
            patterns, counts = np.unique(rows, axis=0, return_counts=True)
            weights = rng.multinomial(len(rows), counts / len(rows), size=repeats)
            design = np.eye(2)[patterns].reshape(len(patterns), -1)
            cm[excluded, ..., label, :] = (weights @ design).reshape(repeats, seeds, 2, 2)
    with_f1 = confusion_metrics(cm.sum(axis=0))["macro_f1"]
    without_f1 = confusion_metrics(cm[0])["macro_f1"]
    change = (without_f1[..., 1] - without_f1[..., 0]) - (with_f1[..., 1] - with_f1[..., 0])
    return np.quantile(change.mean(axis=1), [0.025, 0.975])


def _infer(table, pooled, fixed, nested, rng):
    key = "comparison" if nested else "condition"
    metric = "change_macro_f1" if nested else "delta_macro_f1"
    results = []
    for evaluation, saved in (("cv", list(pooled.values())), ("final_holdout", [fixed])):
        subsets = dict(_conditions(saved[0]))
        comparisons = ({f"{parent}-{child}": (subsets[parent], subsets[child]) for parent, child, _ in CONTRASTS}
                       if nested else {name: (part, part) for name, part in subsets.items()})
        for name, (parent, retained) in comparisons.items():
            petitions = parent["feedback_type"].eq(PETITION).to_numpy()
            removed = len(parent) - len(retained)
            counts = _support(retained)
            bootstrap_ok = len(retained) >= MIN_BOOTSTRAP_N and counts["min_class_support"] >= MIN_BOOTSTRAP_CLASS
            bootstrap_ok = bootstrap_ok and (not nested or removed >= MIN_BOOT_REMOVED)
            for model in MODELS[1:]:
                selected = table.loc[table[key].eq(name) & table["model"].eq(model.upper())]
                observed = "pooled_oof" if evaluation == "cv" else evaluation
                row = {"target": "gain_change_after_exclusion" if nested else "gain_vs_e1", "contrast": name,
                       "evaluation": evaluation, "model": model.upper(), "parent_distinct_rows": len(parent),
                       "retained_distinct_rows": len(retained), "retained_min_class_support": counts["min_class_support"],
                       "removed_distinct_petitions": removed, "bootstrap_status": "low_support",
                       "test_status": "not_run_for_holdout", "p_raw": np.nan,
                       "bootstrap_estimate": selected.loc[selected["evaluation"].eq(observed), metric].mean()}
                if evaluation == "cv":
                    folds = selected.loc[selected["evaluation"].eq("cv_fold")]
                    scores = folds[metric]
                    eligible = (len(folds) == 15 and scores.notna().all() and folds["rows"].min() >= MIN_FOLD_N
                                and folds["min_class_support"].min() >= MIN_FOLD_CLASS)
                    if nested:
                        n_changed = int(folds["removed_petitions"].gt(0).sum())
                        eligible = eligible and removed >= MIN_TEST_REMOVED and n_changed >= MIN_FOLDS_WITH_REMOVALS
                        row["folds_with_removals"] = n_changed
                    row.update(cv_fold_estimate=scores.mean(), scored_folds=int(scores.count()),
                               cv_min_fold_rows=int(folds["rows"].min()),
                               cv_min_fold_class_support=int(folds["min_class_support"].min()), test_status="low_support")
                    if eligible:
                        row.update(corrected_paired(scores, folds["test_train_ratio"]))

                if bootstrap_ok:
                    y = parent["true_label"].to_numpy(dtype=int)
                    pred = np.stack([f.loc[parent.index, ["e1", model]].to_numpy(dtype=int) for f in saved], axis=1)
                    low, high = (_nested_bootstrap(y, pred, petitions, repeats=REPLICATES, rng=rng) if nested
                                 else paired_bootstrap(y, pred, 2, repeats=REPLICATES, rng=rng))
                    row.update(bootstrap_ci_low=low, bootstrap_ci_high=high, bootstrap_status="computed")
                results.append(row)
    return results


def _figure(path, cv, effects):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, constrained_layout=True)
    fig.suptitle("Binary · Petition exclusion sensitivity (exploratory post-hoc)", fontsize=14)
    titles = ("15 CV folds · Mean gain", "Final holdout · Gain")
    block_names = ("All lengths", "45+ words", "101+ words")
    color = ("#00769b", "#c95116", "#009168")
    for ax, title, data, suffix in zip(axes, titles, (cv, effects.query("evaluation == 'final_holdout'")), ("_mean", "")):
        ticks, labels = [], []
        for i, (parent, child, _) in enumerate(CONTRASTS):
            part = data.loc[data["comparison"].eq(f"{parent}-{child}")].set_index("model")
            for j, model in enumerate(MODEL_NAMES[1:]):
                y = 10 - 4 * i - j
                left, right = [100 * part.loc[model, f"{prefix}_gain_macro_f1{suffix}"] for prefix in ("with", "without")]
                ax.plot([left, right], [y, y], linewidth=1.8, color=color[j])
                ax.scatter(left, y, facecolors="white", edgecolors=color[j], zorder=3)
                ax.scatter(right, y, color=color[j], zorder=4)
                ticks.append(y)
                labels.append(f"{block_names[i]} · {model}")
        ax.set_yticks(ticks, labels)
        ax.axvline(0, color="#333333", linewidth=0.8, alpha=0.6)
        ax.set_xlabel("Macro-F1 gain vs E1 (percentage points)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.18)
    fig.legend(handles=[plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor=fill,
                                  markeredgecolor="#333333", label=name)
                        for fill, name in (("white", "Petitions included"), ("#333333", "Petitions excluded"))],
               loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=12))


def analyze(root, raw_path, approved_raw_sha, *, output_dir=None):
    output = Path(output_dir) if output_dir is not None else (root / "analysis/petition_sensitivity")
    if output.exists():
        raise FileExistsError(f"Analysis output already exists: {output}")
    raw_sha = file_sha256(raw_path)
    if raw_sha != approved_raw_sha:
        raise ValueError("Raw CSV fingerprint differs from the approved research source")
    manifest, development, fixed = _load_cohort(root, "binary", raw_sha)
    if manifest["labels"] != ["Negative", "Neutral"]:
        raise ValueError("Unexpected Binary label order")
    raw, encoding = read_csv_safely(raw_path)
    raw.index = (raw.index + 1).astype(str)
    raw_rows = raw.loc[list(development["row_id"]) + list(fixed["row_id"]), ["content", "agency", "type_text"]].copy()
    raw_rows["feedback_type"] = raw_rows.pop("type_text").map(clean_label)
    raw_rows["raw_agency"] = raw_rows.pop("agency").map(clean_label)
    raw_rows["raw_tokens"] = raw_rows["content"].map(lambda text: len(text.split()))
    raw_rows["normalized_hash"] = raw_rows.pop("content").map(_normalized_hash)
    development, fixed = (_enrich(frame, raw_rows, "binary", 255) for frame in (development, fixed))
    folds, pooled, holdout, provenance = _evaluation_blocks(root, "binary", manifest, development, fixed)
    if provenance["prediction_files"] != 64:
        raise ValueError("Expected exactly 64 verified Binary prediction files")

    blocks = [("cv_fold", seed, fold, frame, ratio) for (seed, fold), (frame, ratio) in folds.items()]
    blocks += [("pooled_oof", seed, None, frame, None) for seed, frame in pooled.items()]
    blocks.append(("final_holdout", provenance["holdout_seed"], None, holdout, None))
    cohort = pd.concat([next(iter(pooled.values())), holdout], verify_integrity=True)
    supports = [{"evaluation": "full_cohort", "condition": condition, **_support(part)}
                for condition, part in _conditions(cohort)]
    metrics, effects = [], []
    for evaluation, seed, fold, frame, ratio in blocks:
        counts, scores, deltas = _evaluate(frame, {"evaluation": evaluation, "seed": seed, "fold": fold, "test_train_ratio": ratio})
        supports.extend(counts)
        metrics.extend(scores)
        effects.extend(deltas)
    support, scores, removal = map(pd.DataFrame, (supports, metrics, effects))
    cv = _summary(scores, ["condition", "model"], [*METRICS, *(f"delta_{m}" for m in METRICS)])
    cv_removal = _summary(removal, ["comparison", "model"], ["removed_petitions",
                          *(f"{prefix}_{m}" for prefix in ("with_gain", "without_gain", "change") for m in METRICS)])
    rng = np.random.default_rng(SEED)
    inference = pd.DataFrame(_infer(scores, pooled, holdout, False, rng) + _infer(removal, pooled, holdout, True, rng))
    inference["p_holm"] = holm(inference["p_raw"])
    inference["reject_at_0_05"] = inference["p_holm"].lt(0.05).where(inference["p_holm"].notna(), None)
    tables = {"support": support, "metrics": scores, "cv_summary": cv, "removal_effects": removal,
              "cv_removal_summary": cv_removal, "paired_inference": inference}
    summary = {
        "analysis": "Exploratory post-hoc sensitivity after viewing final holdout results; nested overlapping conditions.",
        "provenance": provenance, "raw_csv_sha256": raw_sha, "raw_csv_encoding": encoding,
        "verified_binary_rows": len(cohort), "raw_join": "One-based parsed raw CSV row ID; archived cleaning replay and sealed text hash.",
        "conditions": {condition: {"minimum_clean_tokens": minimum, "include_petitions": condition == parent}
                       for parent, child, minimum in CONTRASTS for condition in (parent, child)},
        "method": {
            "length": "Whitespace token count of the cleaned text before max_len truncation.",
            "metrics": "Fixed Negative and Neutral label set. Undefined class metric is zero; empty evaluation scores are missing.",
            "gain_change": "(Model minus E1 after exclusion) minus (model minus E1 with petitions included).",
            "corrected_test": "Two-sided corrected paired test on 15 matched CV fold Macro-F1 effects. SE = sample SD × sqrt(1/15 + mean(full test / optimization train rows)). Used as an approximation for evaluation subsets. No holdout hypothesis test.",
            "cv_minimum": {"rows_per_fold": MIN_FOLD_N, "per_class_per_fold": MIN_FOLD_CLASS,
                           "distinct_petitions_removed_for_change": MIN_TEST_REMOVED,
                           "folds_with_at_least_one_removal_for_change": MIN_FOLDS_WITH_REMOVALS},
            "bootstrap": "Nominal 95% percentile CI, paired by row ID and clustered across seeds. CV estimate averages seed-pooled effects. For exclusion changes, resample parent rows stratified by true class and petition membership and apply the same sampled weights to the retained subset. Conditional on saved predictions and observed stratum sizes.",
            "bootstrap_minimum": {"distinct_rows": MIN_BOOTSTRAP_N, "per_class": MIN_BOOTSTRAP_CLASS,
                                  "distinct_removed_for_change": MIN_BOOT_REMOVED, "repeats": REPLICATES, "seed": SEED},
            "holm": "One family includes all eligible corrected CV p-values for condition gains and nested gain changes.",
            "references": ["https://ml.cms.waikato.ac.nz/publications/2004/bouckaert-frank.pdf#page=5",
                           "https://www.jstor.org/stable/4615733"],
        },
        "support": _records(support.loc[support["evaluation"].isin(["full_cohort", "final_holdout"])]),
        "cv_removal_effects": _records(cv_removal),
        "pooled_oof_and_holdout_removal_effects": _records(removal.loc[removal["evaluation"].ne("cv_fold")]),
        "inference": _records(inference),
        "artifact_rows": {f"{name}.csv": len(table) for name, table in tables.items()},
        "figure": "petition_sensitivity.png",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(f".petition_sensitivity_{uuid4().hex}")
    stage.mkdir()
    try:
        for name, table in tables.items():
            csv(stage / f"{name}.csv", table)
        _figure(stage / summary["figure"], cv_removal, removal)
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
        target = ctx.output_dir / "petition_sensitivity"
        result = analyze(root, ROOT / cfg["paths"]["raw_csv"], cfg["dataset"]["raw_sha256"], output_dir=target)
    print(f"{result['provenance']['prediction_files']} verified Binary predictions: {target}")


if __name__ == "__main__":
    main()
