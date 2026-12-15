"""Paired inference on saved predictions and dependent CV folds."""

import numpy as np
from scipy.stats import t

TOLERANCE = 1e-12


def corrected_paired(deltas, ratios):
    """Two-sided corrected repeated-CV test with the mean test/train ratio."""
    values = np.asarray(deltas, dtype=float)
    ratios = np.asarray(ratios, dtype=float)
    if (values.ndim != 1 or len(values) < 2 or ratios.shape != values.shape
            or not np.isfinite(values).all() or not np.isfinite(ratios).all() or (ratios <= 0).any()):
        raise ValueError("Invalid paired differences or CV ratios")
    df = len(values) - 1
    ratio = float(ratios.mean())
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    result = {"corrected_df": df, "mean_test_train_ratio": ratio, "fold_delta_sample_sd": sd}
    if sd <= TOLERANCE:
        return {**result, "corrected_t": 0.0 if abs(mean) <= TOLERANCE else np.nan,
                "p_raw": 1.0 if abs(mean) <= TOLERANCE else np.nan,
                "test_status": "tied_folds" if abs(mean) <= TOLERANCE else "zero_variance"}
    statistic = mean / (sd * np.sqrt(1 / len(values) + ratio))
    return {**result, "corrected_t": statistic, "p_raw": 2 * t.sf(abs(statistic), df), "test_status": "computed"}


def holm(values):
    """Keep input order and leave skipped tests missing."""
    values = np.asarray(values, dtype=float)
    valid = np.flatnonzero(np.isfinite(values))
    order = valid[np.argsort(values[valid], kind="stable")]
    adjusted = np.full(values.shape, np.nan)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(values[order] * np.arange(len(order), 0, -1)))
    return adjusted


def confusion_metrics(confusion):
    """Metrics over the fixed task label set, assigning zero to undefined classes."""
    diagonal = np.diagonal(confusion, axis1=-2, axis2=-1)
    support = confusion.sum(axis=-1)
    predicted = confusion.sum(axis=-2)
    return {
        "accuracy": diagonal.sum(axis=-1) / support.sum(axis=-1),
        "macro_f1": (2 * diagonal / np.maximum(support + predicted, 1)).mean(axis=-1),
        "macro_precision": (diagonal / np.maximum(predicted, 1)).mean(axis=-1),
        "macro_recall": (diagonal / np.maximum(support, 1)).mean(axis=-1),
    }


def paired_bootstrap(truth, predictions, num_classes, *, repeats, rng):
    """Stratified row bootstrap of mean seed-pooled F1 difference.

    Predictions are [row, seed, model] with baseline first. The joint prediction
    pattern preserves the pairing between models and repeated predictions of each
    row across seeds. Drawing its multinomial count is equivalent to sampling
    the row IDs with replacement within each true class.
    """
    n, seeds, models = predictions.shape
    if len(truth) != n or not n or models != 2 or repeats < 2:
        raise ValueError("Paired bootstrap requires aligned rows and two models")
    confusion = np.zeros((repeats, seeds, models, num_classes, num_classes))
    for actual in range(num_classes):
        class_predictions = predictions[truth == actual].reshape(-1, seeds * models)
        if not len(class_predictions):
            continue
        patterns, counts = np.unique(class_predictions, axis=0, return_counts=True)
        weights = rng.multinomial(len(class_predictions), counts / len(class_predictions), size=repeats)
        design = np.eye(num_classes)[patterns].reshape(len(patterns), -1)
        confusion[..., actual, :] = (weights @ design).reshape(repeats, seeds, models, num_classes)
    f1 = confusion_metrics(confusion)["macro_f1"]
    return np.quantile((f1[..., 1] - f1[..., 0]).mean(axis=1), [0.025, 0.975])
