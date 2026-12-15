"""Post-hoc evaluation of sealed Research predictions by text length."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from src.preprocessing.dataset import check_split_integrity, cv_folds, load_manifest
from src.train.evaluation import report_scores
from src.utils.config import load_config
from src.utils.io import COLUMNS, IDENTITY, MODELS, ROOT, TASKS, artifact_path, csv, fingerprint, read_json, read_split, write_json

GROUPS = ("Q1", "Q2", "Q3", "Q4")
METRICS = ("accuracy", "macro_f1", "micro_f1", "weighted_f1", "macro_precision", "macro_recall")
QUANTILES = (25, 50, 75, 90, 95, 99)
PREDICTION_FIELDS = [*IDENTITY, "year", "true_label", "predicted_label"]
MIN_GROUP = 30
MIN_CLASS = 5
TIE_TOLERANCE = 1e-12


def _lengths(frame, max_len, bounds=None):
    frame = frame.assign(original_tokens=frame["clean_content"].map(lambda text: len(text.split())))
    frame["model_tokens"] = frame["original_tokens"].clip(upper=max_len)
    if bounds is None:
        bounds = frame["original_tokens"].quantile([0.25, 0.5, 0.75], interpolation="linear").tolist()
    # Equal token counts stay together even if that leaves an empty quartile.
    frame["length_group"] = np.array(GROUPS)[np.searchsorted(bounds, frame["original_tokens"], side="left")]
    return frame, bounds


def _statistics(series):
    return {"minimum": series.min(), "maximum": series.max(), "mean": series.mean(),
            "median": series.median(), "std": series.std(ddof=1),
            **{f"p{q}": series.quantile(q / 100, interpolation="linear") for q in QUANTILES}}


def _distribution(frame, task, subset, bounds):
    stats = [{"task": task, "subset": subset, "token_type": kind, "rows": len(frame), **_statistics(frame[kind])}
             for kind in ("original_tokens", "model_tokens")]
    groups = []
    limits = [None, *bounds, None]
    for i, name in enumerate(GROUPS):
        part = frame[frame["length_group"].eq(name)]
        tokens = part["original_tokens"]
        truncation = tokens - part["model_tokens"]
        groups.append({"task": task, "subset": subset, "length_group": name, "lower_exclusive": limits[i],
                       "upper_inclusive": limits[i + 1], "rows": len(part), "proportion": len(part) / len(frame),
                       "min_original_tokens": tokens.min(), "max_original_tokens": tokens.max(),
                       "mean_original_tokens": tokens.mean(), "mean_model_tokens": part["model_tokens"].mean(),
                       "truncated_rows": int((truncation > 0).sum()), "tokens_removed": int(truncation.sum())})
    return stats, groups


def _inventory(root, task, manifest):
    runs = {}
    cohort = set()
    for protocol in ("cv", "holdout"):
        folder = root / "runs" / task / protocol
        for directory in sorted(folder.glob("s*/f*/*/e*")):
            if directory.name not in MODELS:
                continue
            record = read_json(directory / "config.json")
            identity, split = record["identity"], record["split"]
            seed, fold, model = (identity[name] for name in ("seed", "fold", "model"))
            required = {"task": task, "protocol": protocol, "dataset_sha256": manifest["dataset_sha256"],
                        "seed": seed, "fold": fold}
            if (model != directory.name or directory.parents[1].name != f"f{fold or 0}"
                    or directory.parents[2].name != f"s{seed}"
                    or any(identity[name] != value or split[name] != value for name, value in required.items())
                    or identity["job_sha256"] != fingerprint({k: v for k, v in identity.items() if k != "job_sha256"})
                    or identity["config_sha256"] != fingerprint(record["settings"])
                    or identity["split_sha256"] != split["split_sha256"]
                    or identity["corpus_sha256"] != split["corpus_sha256"]
                    or split["split_sha256"] != fingerprint(split["partition_sha256"])):
                raise ValueError(f"Run metadata fingerprint or location mismatch: {directory}")
            key = (protocol, seed, fold, model)
            if key in runs:
                raise ValueError(f"Duplicate prediction run for {task}: {key}")
            cohort.add((identity["source_sha256"], identity["config_sha256"], record["settings"]["bilstm"]["max_len"]))
            runs[key] = (directory, identity, split["partition_sha256"])
    if len(cohort) != 1:
        raise ValueError(f"{task}: expected one verified cohort, found {len(cohort)}")
    source, config, max_len = cohort.pop()
    if max_len != 255:
        raise ValueError(f"{task}: expected max_len=255, found {max_len}")
    cv_seeds = sorted({seed for protocol, seed, _, _ in runs if protocol == "cv"})
    holdout_seeds = sorted({seed for protocol, seed, _, _ in runs if protocol == "holdout"})
    expected = {(p, seed, fold, model) for p, seeds, folds in
                (("cv", cv_seeds, range(1, 6)), ("holdout", holdout_seeds, (None,)))
                for seed, fold, model in product(seeds, folds, MODELS)}
    if len(cv_seeds) != 3 or len(holdout_seeds) != 1 or runs.keys() != expected:
        raise ValueError(f"{task}: expected 15 complete CV folds and one final holdout "
                         f"(64 model runs); found {len(runs)} runs. Missing slots: {sorted(expected - runs.keys(), key=str)}")
    return runs, cv_seeds, holdout_seeds[0], source, config, max_len


def _align(path, digest, expected, labels):
    frame, _ = read_split(path, digest)
    if not set(PREDICTION_FIELDS).issubset(frame.columns):
        raise ValueError(f"Missing prediction columns at {path}: {sorted(set(PREDICTION_FIELDS) - set(frame.columns))}")
    frame = frame[PREDICTION_FIELDS].set_index("row_id", verify_integrity=True)
    if len(frame) != len(expected) or set(frame.index) != set(expected.index):
        raise ValueError(f"Prediction row IDs differ from the sealed evaluation set: {path}")
    frame = frame.reindex(expected.index)
    if (not frame[["text_hash", "year", "true_label"]].equals(expected[["text_hash", "year", "true_label"]])
            or not frame["predicted_label"].isin(labels).all()):
        raise ValueError(f"Prediction hash, year or labels differ from the sealed evaluation set: {path}")
    return frame["predicted_label"]


def _scores(true, predicted, labels):
    if true.empty:
        return dict.fromkeys(METRICS, np.nan)
    mapping = {label: index for index, label in enumerate(labels)}
    values, _ = report_scores(true.map(mapping).to_numpy(dtype=int), predicted.map(mapping).to_numpy(dtype=int), labels)
    return {name: values[name] for name in METRICS}


def _predictions(runs, protocol, seed, fold, sealed, labels, fixed_sha):
    expected = sealed[[*IDENTITY, "year", "label_name", "length_group"]].rename(columns={"label_name": "true_label"})
    expected = expected.set_index("row_id", verify_integrity=True)
    partition = {"test": fingerprint(sealed[IDENTITY].to_dict("records"))}
    if protocol == "holdout":
        partition["fixed_test_file"] = fixed_sha
    else:
        partition["test_labels"] = fingerprint(sealed[COLUMNS].to_dict("records"))

    fold_identity = set()
    for model in MODELS:
        directory, identity, stored = runs[protocol, seed, fold, model]
        fold_identity.add(tuple(identity[k] for k in ("split_sha256", "corpus_sha256", "embedding_sha256")))
        if any(stored.get(key) != value for key, value in partition.items()):
            raise ValueError(f"Evaluation split fingerprint mismatch: {directory}")
        metrics = read_json(directory / "metrics.json")
        test = metrics["test"]
        if metrics["test_sha256"] != fingerprint(test):
            raise ValueError(f"Evaluation metrics fingerprint mismatch: {directory}")
        expected[model] = _align(directory / "predictions.csv", metrics["test_files"]["predictions.csv"], expected, labels)
        scores = _scores(expected["true_label"], expected[model], labels)
        if any(not np.isclose(values, test[k], rtol=0, atol=TIE_TOLERANCE) for k, values in scores.items()):
            raise ValueError(f"Prediction scores disagree with saved test metrics: {directory}")
    if len(fold_identity) != 1:
        raise ValueError(f"Models used different split or embedding for {protocol}, seed {seed}, fold {fold}")
    return expected


def _by_length(frame, truth, labels, scope, support, warnings, models=()):
    rows = []
    for name in GROUPS:
        part = frame[frame["length_group"].eq(name)]
        true = part[truth]
        counts = true.value_counts().reindex(labels, fill_value=0)
        key = {**scope, "length_group": name}
        support.extend({**key, "label": label, "support": int(n), "group_rows": len(part)} for label, n in counts.items())
        scarce = {label: int(n) for label, n in counts.items() if n < MIN_CLASS}
        if len(part) < MIN_GROUP or scarce:
            warnings.append({**key, "group_rows": len(part), "small_group": len(part) < MIN_GROUP,
                             "classes_with_low_support": scarce})
        by_model = {model: _scores(true, part[model], labels) for model in models}
        for model, values in by_model.items():
            rows.append({**key, "model": model.upper(), "rows": len(part), **values,
                         "macro_f1_gain_vs_e1": values["macro_f1"] - by_model["e1"]["macro_f1"]})
    return rows


def _summarize_models(folds):
    groups = folds.groupby(["task", "protocol", "model", "length_group"], sort=True)
    return groups.agg(folds=("rows", "size"), scored_folds=("macro_f1", "count"),
                      **{f"{metric}_{stat}": (metric, stat) for metric, stat in product(METRICS, ("mean", "std"))}).reset_index()


def _summarize_gains(*frames):
    data = pd.concat(frames, ignore_index=True)
    keys = ["task", "protocol", "level", "model", "length_group"]
    rows = []
    for key, group in data.loc[data["model"].ne("E1")].groupby(keys, sort=True):
        delta = group["macro_f1_gain_vs_e1"].dropna()
        rows.append({**dict(zip(keys, key)), "baseline_model": "E1", "expected_pairs": len(group), "valid_pairs": len(delta),
                     "mean_macro_f1_gain": delta.mean(), "std_macro_f1_gain": delta.std(ddof=1),
                     "wins": int((delta > TIE_TOLERANCE).sum()), "ties": int((delta.abs() <= TIE_TOLERANCE).sum()),
                     "losses": int((delta < -TIE_TOLERANCE).sum())})
    return pd.DataFrame(rows)


def _analyze_task(root, task):
    folder = root / "data" / task
    manifest = load_manifest(folder)
    if manifest["task"] != task:
        raise ValueError(f"Unexpected dataset task: {folder}")
    labels, files = manifest["labels"], manifest["files"]
    mapping = {str(i): label for i, label in enumerate(labels)}
    development, _ = read_split(folder / "development.csv", files["development"])
    fixed, _ = read_split(folder / "test.csv", files["test"])
    fixed_ids, _ = read_split(folder / "test_ids.csv", files["test_ids"])
    check_split_integrity({"development": development, "fixed_test": fixed})
    if (not fixed[IDENTITY].equals(fixed_ids)
            or any(len(frame) != manifest["rows"][subset] for subset, frame in (("development", development), ("test", fixed)))
            or any(not frame["label_name"].eq(frame["label"].map(mapping)).all() for frame in (development, fixed))):
        raise ValueError(f"Dataset labels, sizes or fixed test identities mismatch: {folder}")
    runs, seeds, holdout_seed, source, config, max_len = _inventory(root, task, manifest)
    development, bounds = _lengths(development, max_len)
    fixed, _ = _lengths(fixed, max_len, bounds)
    inputs = {"development": development, "fixed_test": fixed, "full_cohort": pd.concat([development, fixed])}
    statistics, distribution, support, fold_rows, seed_rows, warnings = [], [], [], [], [], []
    for subset, frame in inputs.items():
        stats, counts = _distribution(frame, task, subset, bounds)
        statistics.extend(stats)
        distribution.extend(counts)
        scope = {"task": task, "protocol": "", "level": "cohort", "subset": subset, "seed": None, "fold": None}
        _by_length(frame, "label_name", labels, scope, support, warnings)

    scope = {"task": task, "protocol": "cv", "subset": "development"}
    for seed in seeds:
        combined = []
        for fold, sealed in enumerate(cv_folds(development, seed, 5), 1):
            frame = _predictions(runs, "cv", seed, fold, sealed, labels, files["test"])
            fold_rows.extend(_by_length(frame, "true_label", labels, {**scope, "level": "fold", "seed": seed, "fold": fold},
                                        support, warnings, MODELS))
            combined.append(frame)
        pooled = pd.concat(combined, verify_integrity=True)
        if len(pooled) != len(development) or set(pooled.index) != set(development["row_id"]):
            raise ValueError(f"{task} seed {seed}: pooled OOF must cover development exactly once")
        seed_rows.extend(_by_length(pooled, "true_label", labels, {**scope, "level": "pooled_oof", "seed": seed, "fold": None},
                                    support, warnings, MODELS))
    scope = {"task": task, "protocol": "holdout", "level": "final_holdout", "subset": "fixed_test",
             "seed": holdout_seed, "fold": None}
    final = _predictions(runs, "holdout", holdout_seed, None, fixed, labels, files["test"])
    holdout = _by_length(final, "true_label", labels, scope, support, warnings, MODELS)
    tables = dict(zip(("length_statistics", "length_distribution", "class_distribution_by_length",
                       "metrics_by_fold", "metrics_by_seed", "final_holdout_summary"),
                      (statistics, distribution, support, fold_rows, seed_rows, holdout)))
    metadata = {"dataset_sha256": manifest["dataset_sha256"], "source_sha256": source, "config_sha256": config,
                "max_len": max_len, "quartile_cutoffs": dict(zip(("P25", "P50", "P75"), bounds)),
                "runs": len(runs), "cv_seeds": seeds, "cv_folds_per_seed": 5, "holdout_seed": holdout_seed,
                "development_rows": len(development), "fixed_test_rows": len(fixed), "warnings": warnings}
    return tables, metadata, {
        "development": development[["original_tokens", "model_tokens"]],
        "fixed_test": fixed[["original_tokens", "model_tokens"]],
    }


def analyze(root, tasks, *, output_dir=None):
    from src.analysis.length_plots import save_plots

    tables, metadata, lengths = {}, {}, {}
    for task in tasks:
        task_tables, metadata[task], lengths[task] = _analyze_task(root, task)
        for name, rows in task_tables.items():
            tables.setdefault(name, []).extend(rows)
    tables = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    tables["model_summary"] = _summarize_models(tables["metrics_by_fold"])
    tables["attention_gain_summary"] = _summarize_gains(tables["metrics_by_fold"], tables["metrics_by_seed"],
                                                      tables["final_holdout_summary"])
    output = Path(output_dir) if output_dir is not None else (root / "analysis" / "length")
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        csv(output / f"{name}.csv", frame)
    for task in tasks:
        save_plots(output / task, task, lengths[task], tables, list(metadata[task]["quartile_cutoffs"].values()), GROUPS)
    summary = {
        "post_hoc": True, "prediction_runs": sum(data["runs"] for data in metadata.values()), "tasks": metadata,
        "method": {
            "token_count": "Whitespace split of normalized text, before and after min(tokens, max_len).",
            "quartiles": "Development original token counts, linear quantiles. Upper bounds inclusive. Ties stay together.",
            "metrics": "Fixed task label set with zero_division=0. Empty groups have missing scores.",
            "aggregation": "CV summary uses unweighted fold means and sample SD. OOF pools rows separately for each seed.",
            "gain": "Paired Macro-F1(model) minus Macro-F1(E1) with absolute differences <= 1e-12 treated as ties.",
            "sparse_groups": {"group_rows_below": MIN_GROUP, "class_support_below": MIN_CLASS},
        },
        "output": str(output),
    }
    write_json(output / "analysis_summary.json", summary)
    return summary


def main(argv=None):
    from src.utils.logger import run_logging
    from src.utils.run_context import allocate_run

    parser = argparse.ArgumentParser(description="Post-hoc attention pooling performance by text length")
    parser.add_argument("--task", required=True, choices=(*TASKS, "all"))
    parser.add_argument("--input-root", type=Path, help="Runs/data root to analyze")
    args = parser.parse_args(argv)
    try:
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
            result = analyze(root, TASKS if args.task == "all" else (args.task,), output_dir=ctx.output_dir / "length")
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"Уртын шинжилгээний өгөгдлийг бэлтгэхэд алдаа гарлаа. {error}", file=sys.stderr)
        return 1
    print(f"{result['prediction_runs']} prediction run-ийг шинжиллээ. Үр дүн: {result['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
