"""Paired CV and holdout comparisons using predictions already on disk."""

from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src.analysis.fixed_length_stats import TOLERANCE, corrected_paired, holm, paired_bootstrap
from src.train.evaluation import report_scores
from src.utils.io import MODELS

BOOTSTRAP_SEED = 20261213
BOOTSTRAPS = 5000
OUTCOME_NAMES = ("both_correct", "e1_wrong_attention_correct", "e1_correct_attention_wrong", "both_wrong")


def outcomes(truth, baseline, attention):
    base, model = truth.eq(baseline), truth.eq(attention)
    return np.asarray(OUTCOME_NAMES)[np.where(base, np.where(model, 0, 2), np.where(model, 1, 3))]


def exact_mcnemar(gain, loss):
    return float(binomtest(gain, gain + loss, p=0.5).pvalue) if gain + loss else 1.0


def _truth_and_predictions(block, model):
    lookup = dict(zip(block.labels, range(len(block.labels))))
    truth, baseline, attention = (block.frame[key].map(lookup).to_numpy(dtype=int)
                                  for key in ("true_label", "e1", model))
    return truth, baseline, attention


def _delta(truth, baseline, attention, labels):
    f1_base = report_scores(truth, baseline, labels)[0]["macro_f1"]
    f1_model = report_scores(truth, attention, labels)[0]["macro_f1"]
    return f1_base, f1_model, f1_model - f1_base


def statistics(blocks, *, repeats=BOOTSTRAPS):
    cv = [block for block in blocks if block.protocol == "cv"]
    holdout, = [block for block in blocks if block.protocol == "holdout"]
    task = holdout.task
    scope = holdout.scope()
    fold_rows, cv_summary, final_summary = [], [], []
    for model in MODELS[1:]:
        comparison = {"task": task, "model": model.upper(), "baseline": "E1"}
        deltas, ratios = [], []
        for block in cv:
            truth, base, prediction = _truth_and_predictions(block, model)
            base_f1, model_f1, delta = _delta(truth, base, prediction, block.labels)
            ratio = block.runs["e1"].sizes["test"] / block.runs["e1"].sizes["train"]
            deltas.append(delta)
            ratios.append(ratio)
            fold_rows.append({**comparison, **block.scope(), "rows": len(truth), "test_train_ratio": ratio,
                              "e1_macro_f1": base_f1, "model_macro_f1": model_f1, "delta_macro_f1_pp": 100 * delta})
        delta_array = np.asarray(deltas)
        cv_summary.append({**comparison, "protocol": "cv", "folds": len(cv),
                           "mean_macro_f1_difference_pp": 100 * delta_array.mean(),
                           "sample_sd_macro_f1_difference_pp": 100 * delta_array.std(ddof=1),
                           "wins": int((delta_array > TOLERANCE).sum()),
                           "ties": int((np.abs(delta_array) <= TOLERANCE).sum()),
                           "losses": int((delta_array < -TOLERANCE).sum()), **corrected_paired(deltas, ratios)})
        truth, base, prediction = _truth_and_predictions(holdout, model)
        base_f1, model_f1, delta = _delta(truth, base, prediction, holdout.labels)
        samples = np.stack([base, prediction], axis=-1)[:, None, :]
        lower, upper = paired_bootstrap(truth, samples, len(holdout.labels), repeats=repeats,
                                        rng=np.random.default_rng(BOOTSTRAP_SEED))
        cells = Counter(outcomes(holdout.frame["true_label"], holdout.frame["e1"], holdout.frame[model]))
        gain, loss = (cells[key] for key in OUTCOME_NAMES[1:3])
        final_summary.append({**scope, **comparison, "rows": len(truth), "e1_macro_f1": base_f1,
                              "model_macro_f1": model_f1, "delta_macro_f1_pp": 100 * delta,
                              "bootstrap_ci95_lower_pp": 100 * lower, "bootstrap_ci95_upper_pp": 100 * upper,
                              "bootstrap_repeats": repeats, "bootstrap_seed": BOOTSTRAP_SEED,
                              **{key: cells[key] for key in OUTCOME_NAMES}, "p_raw": exact_mcnemar(gain, loss)})
    for family in (cv_summary, final_summary):
        raw = np.asarray([row["p_raw"] for row in family])
        tested = np.isfinite(raw)
        adjusted = np.where(tested, holm(np.where(tested, raw, 1.0)), np.nan)
        for row, value in zip(family, adjusted):
            row["p_holm"] = value
            row["holm_planned_family_size"] = len(family)
            row["holm_testable_family_size"] = int(np.isfinite(adjusted).sum())
    return {"cv_paired_folds.csv": fold_rows, "cv_corrected_tests.csv": cv_summary,
            "holdout_paired_tests.csv": final_summary}


def _confidence(probabilities):
    return np.asarray(("[0,0.50)", "[0.50,0.70)", "[0.70,0.90)", "[0.90,1]"))[
        np.searchsorted([0.50, 0.70, 0.90], probabilities.max(axis=1), side="right")]


def errors(blocks):
    """One-way slices per split and pooled per CV seed. No text is exported."""
    comparisons, classes = [], []
    frames = []
    for block in blocks:
        frame = block.frame[["true_label", *MODELS, "length_group", "feedback_type"]].copy()
        for model in MODELS:
            frame[f"{model}_confidence"] = _confidence(block.probabilities[model])
        frames.append(({**block.scope(), "level": "fold" if block.protocol == "cv" else "holdout"},
                       block.labels, frame))
    for seed in sorted({block.seed for block in blocks if block.protocol == "cv"}):
        parts = [frame for scope, _, frame in frames if scope["level"] == "fold" and scope["seed"] == seed]
        frames.append(({"task": blocks[0].task, "protocol": "cv", "seed": seed, "fold": None, "level": "pooled_oof"},
                       blocks[0].labels, pd.concat(parts, verify_integrity=True)))
    for scope, labels, frame in frames:
        lookup = dict(zip(labels, range(len(labels))))
        truth = frame["true_label"]
        for model in MODELS:
            _, scores = report_scores(truth.map(lookup), frame[model].map(lookup), labels)
            classes.extend({**scope, "model": model.upper(), **row} for row in scores.to_dict("records"))
        for model in MODELS[1:]:
            grouped = frame.assign(outcome=outcomes(truth, frame["e1"], frame[model]))
            dimensions = {"length_group": "length_group", "true_class": "true_label",
                          "feedback_type": "feedback_type", "e1_confidence": "e1_confidence",
                          "attention_confidence": f"{model}_confidence"}
            if scope["task"] == "agency12":
                dimensions["agency"] = "true_label"
            sections = [("all", "all", grouped)]
            sections.extend((dimension, group, part) for dimension, column in dimensions.items()
                            for group, part in grouped.groupby(column, sort=True))
            for dimension, group, part in sections:
                counts = part["outcome"].value_counts()
                for outcome in OUTCOME_NAMES:
                    count = int(counts.get(outcome, 0))
                    comparisons.append({**scope, "model": model.upper(), "baseline": "E1",
                                        "dimension": dimension, "group": group, "support": len(part),
                                        "outcome": outcome, "count": count, "rate": count / len(part)})
    return {"error_outcomes.csv": comparisons, "class_metrics.csv": classes}
