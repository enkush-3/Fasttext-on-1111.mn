"""Count-only long-text Binary feasibility audit on the approved raw snapshot."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.analysis.long_text_history import Identities, history
from src.preprocessing.dataset import _proportional_quotas, checked_text_hashes, load_manifest
from src.preprocessing.cleaner import BINARY_LABELS, TYPE_SETTINGS, _clean_representatives
from src.preprocessing.text import binary_labels, read_csv_safely
from src.utils.config import load_config
from src.utils.io import IDENTITY, ROOT, artifact_path, csv, file_sha256, read_split, write_json

THRESHOLDS = {f"L{i}": n for i, n in enumerate((31, 45, 61, 101, 151, 255), start=1)}
CLASS_NAMES = [label.lower() for label in BINARY_LABELS]
TYPE_NAMES = tuple(TYPE_SETTINGS["label_map"])
SCOPES = {
    "all_eligible": None,
    "fixed_holdouts_excluded": "all_verified_fixed_holdouts",
    "outside_known_supervised": "all_known_supervised_and_protected",
    "outside_known_supervised_and_embeddings": "all_known_supervised_or_embedding",
}
MIN_OUTER_TEST_PER_CLASS = 200
MIN_CV_TEST_PER_CLASS = 100


def _binary_pool(raw):
    def classify(values):
        labels = binary_labels(values, TYPE_SETTINGS)
        return labels, labels.fillna("")

    clean, raw_unique = _clean_representatives(raw, "type_text", classify)
    before_conflicts = len(clean)
    evidence = clean.groupby("text_hash")["_evidence"].agg(lambda groups: frozenset().union(*groups))
    conflicts = evidence.index[evidence.map(len).gt(1)]
    clean = clean.loc[~clean["text_hash"].isin(conflicts)]
    selected = clean["label_name"].notna()
    # Same stable label priority and normalized representative as preprocessing._binary.
    priority = selected.sort_values(ascending=False, kind="stable").index
    ids = clean.loc[priority].drop_duplicates("text_hash").index
    corpus = clean.loc[clean.index.isin(ids)]
    binary = clean.loc[clean.index.isin(ids) & selected].copy()
    binary["words"] = binary["clean_content"].map(lambda text: len(text.split()))
    checked_text_hashes(binary, "full eligible Binary")
    if binary["row_id"].duplicated().any() or not binary["words"].between(2, 500).all():
        raise ValueError("Invalid deduplicated Binary identities or token lengths")
    audit = {"raw_rows": len(raw), "raw_unique": raw_unique, "after_text_filters": before_conflicts,
             "conflict_groups_removed": len(conflicts), "conflict_rows_removed": before_conflicts - len(clean),
             "after_conflicts": len(clean), "after_normalized_dedup": len(corpus),
             "binary_eligible": len(binary), "non_binary_clean": len(corpus) - len(binary)}
    return binary, corpus, audit


def _counts(frame):
    return frame["label_name"].value_counts().reindex(BINARY_LABELS, fill_value=0).astype("int64")


def _breakdown(counts, prefix):
    return {prefix + "_" + label: int(counts.iloc[i]) for i, label in enumerate(CLASS_NAMES)}


def _capacities(counts, balanced):
    if balanced:
        counts = counts.copy()
        counts[:] = counts.min()
        outer = counts.map(lambda n: round(0.20 * n))
    else:
        outer = _proportional_quotas(counts, round(0.20 * int(counts.sum())))
    dev = counts - outer
    left = dev.copy()
    folds = []
    for fold in range(1, 6):
        cv_test = _proportional_quotas(left, round(int(left.sum()) / (6 - fold)))
        left -= cv_test
        fitting = dev - cv_test
        validation = _proportional_quotas(fitting, round(0.10 * int(dev.sum())))
        train = fitting - validation
        folds.append({"fold": fold, "cv_train": int(train.sum()), "cv_early_stop_val": int(validation.sum()),
                      "cv_test": int(cv_test.sum()), "cv_fit_and_val": int(fitting.sum()),
                      **_breakdown(train, "train"), **_breakdown(validation, "early_stop_val"),
                      **_breakdown(cv_test, "cv_test")})
    if left.sum() != 0:
        raise ValueError("Projected CV test sizes do not exhaust development")
    overview = {"cohort_rows": int(counts.sum()), "development_rows": int(dev.sum()), "outer_test_rows": int(outer.sum()),
                **_breakdown(counts, "cohort"), **_breakdown(dev, "development"), **_breakdown(outer, "outer_test"),
                "outer_test_min_per_class": int(outer.min()),
                "cv_test_min_per_class": min(min(row["cv_test_negative"], row["cv_test_neutral"]) for row in folds),
                "cv_repeats": 3, "cv_folds_per_repeat": 5}
    for name in ("cv_train", "cv_early_stop_val", "cv_test", "cv_fit_and_val"):
        overview[f"{name}_min"] = min(r[name] for r in folds)
        overview[f"{name}_max"] = max(r[name] for r in folds)
    return overview, folds


def _rows(binary, refs):
    summaries, overlap, years, types, splits, folds = [], [], [], [], [], []
    for name, minimum in THRESHOLDS.items():
        all_rows = binary.loc[binary["words"].ge(minimum)]
        key = {"condition": name, "min_clean_words": minimum}
        for ref_name, cohort in refs.items():
            by_id = all_rows["row_id"].astype(str).isin(cohort.rows)
            by_hash = all_rows["text_hash"].isin(cohort.hashes)
            overlap.append({**key, "reference": ref_name, "threshold_rows": len(all_rows),
                            "row_id_overlap": int(by_id.sum()), "text_hash_overlap": int(by_hash.sum()),
                            "both_overlap": int((by_id & by_hash).sum()), "row_id_only": int((by_id & ~by_hash).sum()),
                            "text_hash_only": int((by_hash & ~by_id).sum()), "either_overlap": int((by_id | by_hash).sum()),
                            "neither_overlap": int((~(by_id | by_hash)).sum())})
        for scope, excluded in SCOPES.items():
            part = all_rows if excluded is None else all_rows.loc[~refs[excluded].matches(all_rows)]
            row = {**key, "scope": scope}
            by_class, words = _counts(part), part["words"]
            restriction = {f"truncated_at_{limit}": int(words.gt(limit).sum()) for limit in (255, 500)}
            summaries.append({**row, "rows": len(part), "negative": int(by_class["Negative"]),
                              "neutral": int(by_class["Neutral"]), "balanced_max": int(2 * by_class.min()),
                              "mean_words": words.mean(), "median_words": words.median(), "max_words": words.max(),
                              **restriction, **{k + "_rate": n / len(part) if len(part) else float("nan") for k, n in restriction.items()}})
            type_counts = part["type_text"].value_counts().reindex(TYPE_NAMES, fill_value=0)
            types.extend({**row, "original_type": t, "binary_class": TYPE_SETTINGS["label_map"][t], "rows": int(n)}
                         for t, n in type_counts.items())
            years.extend({**row, "binary_class": cls, "year": year, "rows": int(n)}
                         for (cls, year), n in part.groupby(["label_name", "year"]).size().items())
            for balanced, ratio in ((False, "native"), (True, "balanced_50_50")):
                summary, fold_rows = _capacities(by_class, balanced)
                splits.append({**row, "class_plan": ratio, **summary})
                folds.extend({**row, "class_plan": ratio, **fold} for fold in fold_rows)

    return {name: pd.DataFrame(data) for name, data in (
        ("threshold_summary", summaries), ("overlap_audit", overlap), ("class_year_distribution", years),
        ("type_distribution", types), ("split_capacity", splits), ("fold_capacity", folds),
    )}


def _recommend(splits):
    plan = splits.query("scope == 'outside_known_supervised' and class_plan == 'balanced_50_50'")
    qualifies = plan.loc[plan["outer_test_min_per_class"].ge(MIN_OUTER_TEST_PER_CLASS)
                         & plan["cv_test_min_per_class"].ge(MIN_CV_TEST_PER_CLASS)]
    primary = qualifies.sort_values("min_clean_words").tail(1)
    selected = None if primary.empty else json.loads(primary.to_json(orient="records"))[0]
    strict = splits.query("scope == 'outside_known_supervised_and_embeddings' and class_plan == 'balanced_50_50'")
    return {
        "first_research_candidate": selected,
        "criterion": "Largest threshold meeting the stated per-class planning floors in the balanced pool outside known supervised datasets and all protected holdouts. Earlier attention scores are not used.",
        "planning_floors_per_class": {"outer_test": MIN_OUTER_TEST_PER_CLASS, "each_cv_test_fold": MIN_CV_TEST_PER_CLASS},
        "floor_interpretation": "Planning heuristic, not a statistical power estimate.",
        "strict_historically_unseen_balanced_max": int(strict["cohort_rows"].max()),
        "independence": "A new test can avoid known historical supervised rows and fixed holdouts. Keep its row IDs and hashes out of every new fit, including newly fitted embeddings. Previously fitted embeddings can already have seen these texts. A test untouched by all verified earlier embedding corpora requires an external pool if the strict count is zero.",
    }


def _plot(path, summary, splits):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    all_rows = summary.query("scope == 'all_eligible'")
    x = range(len(all_rows))
    labels = [f"{n}+" for n in all_rows["min_clean_words"]]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.4), constrained_layout=True)
    axes[0].plot(x, all_rows["neutral"], marker="o", color="#0072B2", label="Neutral")
    axes[0].plot(x, all_rows["negative"], marker="s", color="#D55E00", label="Negative")
    axes[0].set_yscale("log")
    axes[0].set(title="Full eligible population", ylabel="Rows (log scale)")
    axes[0].legend(frameon=False)
    for scope, text, color in (
        ("all_eligible", "All eligible", "#262626"),
        ("fixed_holdouts_excluded", "Without fixed holdouts", "#0072B2"),
        ("outside_known_supervised", "Outside known supervised", "#009E73"),
    ):
        values = splits.loc[splits["scope"].eq(scope) & splits["class_plan"].eq("balanced_50_50")]
        axes[1].plot(x, values["outer_test_min_per_class"], marker="o", color=color, label=text)
    axes[1].axhline(MIN_OUTER_TEST_PER_CLASS, color="#666666", linestyle=":", label="Planning floor")
    axes[1].set_yscale("symlog", linthresh=20)
    axes[1].set_ylim(bottom=0)
    axes[1].set(title="Balanced outer test capacity", ylabel="Projected rows per class")
    axes[1].legend(frameon=False, fontsize=7.4)
    axes[2].plot(x, 100 * all_rows["truncated_at_255_rate"], marker="o", color="#A93472", label="Limit 255")
    axes[2].plot(x, 100 * all_rows["truncated_at_500_rate"], marker="s", color="#737373", label="Limit 500")
    axes[2].set(title="Truncation in full population", ylabel="Texts truncated (%)")
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.set_xticks(list(x), labels)
        ax.set_xlabel("Minimum cleaned word count")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Binary long-text dataset · Feasibility audit")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _approved_population(root, cfg, raw_path):
    raw_sha = file_sha256(raw_path)
    if raw_sha != cfg["dataset"]["raw_sha256"]:
        raise ValueError("Raw CSV fingerprint differs from the approved source")
    raw, encoding = read_csv_safely(raw_path)
    binary, corpus, preprocessing = _binary_pool(raw)
    manifest = load_manifest(root / "data/binary")
    reference, _ = read_split(root / "data/binary/corpus.csv", manifest["files"]["corpus"])
    replayed = Identities.from_frames(corpus)
    if (replayed != Identities.from_frames(reference)
            or set(zip(corpus["row_id"].astype(str), corpus["text_hash"])) != set(reference[IDENTITY].itertuples(index=False, name=None))):
        raise ValueError("Full-corpus replay does not match the prior approved Binary source corpus")
    for field in ("raw_rows", "raw_unique", "conflict_groups_removed"):
        if preprocessing[field] != manifest["preprocessing"][field]:
            raise ValueError(f"Approved preprocessing audit count changed: {field}")
    return binary, raw, {"raw_sha256": raw_sha, "raw_encoding": encoding, "preprocessing": preprocessing}


def analyze(root, cfg, raw_path, legacy_root, *, output_dir=None):
    output = Path(output_dir) if output_dir is not None else (root / "analysis/long_text_feasibility")
    if output.exists():
        raise FileExistsError(f"Analysis output already exists: {output}")
    binary, _, source = _approved_population(root, cfg, raw_path)
    refs, coverage = history(root, cfg, legacy_root)
    old = refs["research_binary_cohort"]
    if len(old.rows) != 20000 or len(old.hashes) != 20000 or int(old.matches(binary).sum()) != 20000:
        raise ValueError("Replayed Binary pool does not cover the previous 20,000 cohort")
    tables = _rows(binary, refs)
    answer = {
        "analysis": "Dataset feasibility audit only. All future allocations are counts.",
        **source,
        "eligible_class_counts": {k: int(n) for k, n in _counts(binary).items()},
        "historical_reference_coverage": coverage,
        "projections": "Outer holdout about 20%; projection of native counts uses largest remainder. Balanced mode takes the minority count from each class and rounds the outer holdout per class. Development has 3 repeats of 5-fold CV. Each historical-style inner fold reserves about 20% of development for fold test and an additional 10% of development for early stopping. Reports store five fold-size templates. Class/year strata and near-duplicates can further constrain deployment.",
        "method": {"word_count": "Whitespace tokens of normalized text before truncation.",
                   "truncate": "A row is truncated only when word count is strictly greater than the limit.",
                   "overlap": "Compare row_id and normalized text hash separately. Exclusions use the union of both matches.",
                   "type_counts": "Original type of the stable normalized representative selected by the approved Binary preprocessing rules.",
                   "scopes": list(SCOPES)},
        "recommendation": _recommend(tables["split_capacity"]),
        "thresholds": json.loads(tables["threshold_summary"].to_json(orient="records")),
        "artifact_rows": {f"{name}.csv": len(frame) for name, frame in tables.items()},
        "figure": "long_text_feasibility.png",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(f".long_text_feasibility_{uuid4().hex}")
    stage.mkdir()
    try:
        for name, frame in tables.items():
            csv(stage / f"{name}.csv", frame)
        _plot(stage / answer["figure"], tables["threshold_summary"], tables["split_capacity"])
        write_json(stage / "audit_summary.json", answer)
        stage.rename(output)
    finally:
        if stage.is_dir():
            for file in stage.iterdir():
                file.unlink()
            stage.rmdir()
    return answer


def main(argv=None):
    from src.utils.logger import run_logging
    from src.utils.run_context import allocate_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, help="Optional read-only repository holding the archived B2 datasets")
    parser.add_argument("--input-root", type=Path, help="Research data root")
    args = parser.parse_args(argv)
    cfg = load_config()
    root = artifact_path(args.input_root) if args.input_root else artifact_path(
        ROOT / cfg["paths"].get("archive_dir", "outputs/archive") / "research_results" / "artifacts" / "research"
    )
    legacy = artifact_path(args.legacy_root) if args.legacy_root else None
    ctx = allocate_run(
        "analysis",
        logs_root=artifact_path(ROOT / cfg["paths"].get("logs_dir", "logs")),
        outputs_root=artifact_path(ROOT / cfg["paths"].get("outputs_dir", "outputs")),
    )
    with run_logging(ctx.log_dir):
        target = ctx.output_dir / "long_text_feasibility"
        report = analyze(root, cfg, ROOT / cfg["paths"]["raw_csv"], legacy, output_dir=target)
    print(f"{report['preprocessing']['binary_eligible']} eligible Binary texts; {target}")


if __name__ == "__main__":
    main()
