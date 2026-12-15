"""Count-only percentile feasibility audit for independent Binary candidates."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.analysis.long_text_feasibility import (
    CLASS_NAMES, MIN_CV_TEST_PER_CLASS, MIN_OUTER_TEST_PER_CLASS, TYPE_NAMES,
    _approved_population, _breakdown, _capacities, _counts,
)
from src.analysis.long_text_history import Identities, history
from src.analysis.length import _statistics
from src.preprocessing.dataset import _proportional_quotas
from src.preprocessing.cleaner import BINARY_LABELS, TYPE_SETTINGS
from src.utils.config import load_config
from src.utils.io import MODELS, ROOT, artifact_path, csv, write_json

PERCENTILES = {"P50": 50, "P75": 75, "P90": 90, "P95": 95}
SEED, CV_FOLDS = 42, 5
MIN_VALIDATION_PER_CLASS = 5
SUPERVISED = "all_verified_supervised"
EXCLUSIONS = "all_known_supervised_and_protected"
PROTECTED = "all_verified_fixed_holdouts"
EMBEDDINGS = "all_verified_embedding_corpora"
FIGURE = "percentile_feasibility.png"


def percentile_thresholds(words):
    if words.empty:
        return dict.fromkeys(PERCENTILES, (None, None))
    ordered = sorted(map(int, words))
    thresholds = {}
    for name, percentile in PERCENTILES.items():
        lower, fraction = divmod((len(ordered) - 1) * percentile, 100)
        high = ordered[min(lower + 1, len(ordered) - 1)]
        # Interpolate with exact integer arithmetic so ceil never promotes an exact boundary.
        numerator = ordered[lower] * (100 - fraction) + high * fraction
        thresholds[name] = numerator / 100, (numerator + 99) // 100
    return thresholds


def _overlap(frame, identities):
    by_id = frame["row_id"].astype(str).isin(identities.rows)
    by_hash = frame["text_hash"].isin(identities.hashes)
    either = by_id | by_hash
    return {"row_id_overlap": int(by_id.sum()), "text_hash_overlap": int(by_hash.sum()),
            "both_overlap": int((by_id & by_hash).sum()), "either_overlap": int(either.sum()),
            "neither_overlap": int((~either).sum())}


def _plan_row(protocol, fold, supports, context):
    missing = [f"{role}:{label}" for role, count in supports.items() for label in BINARY_LABELS if not count[label]]
    low = []
    warning_floors = {"validation": MIN_VALIDATION_PER_CLASS,
                      "test": MIN_CV_TEST_PER_CLASS if protocol == "cv" else MIN_OUTER_TEST_PER_CLASS}
    if missing:
        low.append("missing_class_support=" + ",".join(missing))
    else:
        for role, minimum in warning_floors.items():
            if supports[role].min() < minimum:
                low.append(f"{role}_support_below_{minimum}_per_class")
    fields = {key: value for role, counts in supports.items()
              for key, value in {f"{role}_rows": int(counts.sum()), **_breakdown(counts, role)}.items()}
    return {**context, "protocol": protocol, "seed": SEED, "fold": fold, **fields,
            "status": "infeasible" if missing else "low_support" if low else "feasible",
            "warnings": "; ".join(low), "planned_neural_jobs": len(MODELS), "planned_fasttext_fits": 1,
            "feasible_neural_jobs": 0 if missing else len(MODELS), "feasible_fasttext_fits": 0 if missing else 1}


def _plans(counts, balanced):
    overview, cv = _capacities(counts, balanced)
    context = {key: overview[key] for key in (
        "cohort_rows", "cohort_negative", "cohort_neutral", "development_rows", "development_negative",
        "development_neutral", "outer_test_rows", "outer_test_negative", "outer_test_neutral",
    )}
    context.update(class_plan="balanced_50_50" if balanced else "native", cv_repeats=1, cv_folds=CV_FOLDS)

    def support(row, prefix):
        return pd.Series([row[f"{prefix}_{label}"] for label in CLASS_NAMES], index=BINARY_LABELS)

    rows = [_plan_row("cv", fold["fold"], {"train": support(fold, "train"),
             "validation": support(fold, "early_stop_val"), "test": support(fold, "cv_test")}, context) for fold in cv]
    development = support(overview, "development")
    validation = _proportional_quotas(development, round(0.125 * int(development.sum())))
    rows.append(_plan_row("final_holdout", None, {"train": development - validation,
                                                 "validation": validation, "test": support(overview, "outer_test")}, context))
    return rows


def _safe_fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _size(frame, prefix):
    counts = _counts(frame)
    return {f"{prefix}_rows": len(frame), **_breakdown(counts, prefix),
            f"{prefix}_negative_share": _safe_fraction(counts["Negative"], len(frame)),
            f"{prefix}_neutral_share": _safe_fraction(counts["Neutral"], len(frame)),
            f"{prefix}_neutral_to_negative": _safe_fraction(counts["Neutral"], counts["Negative"]),
            f"{prefix}_balanced_max": int(2 * counts.min()),
            f"{prefix}_petitions": int(frame["type_text"].eq("Өргөдөл").sum()),
            f"{prefix}_petition_rate": _safe_fraction(frame["type_text"].eq("Өргөдөл").sum(), len(frame))}


def _distributions(frame, key):
    counts = _counts(frame)
    classes = [{**key, "class": label, "rows": int(count), "share": _safe_fraction(count, len(frame))}
               for label, count in counts.items()]
    years = [{**key, "class": label, "year": year, "rows": int(count)}
             for (label, year), count in frame.groupby(["label_name", "year"], dropna=False).size().items()]
    types = [{**key, "original_type": name, "class": TYPE_SETTINGS["label_map"][name], "rows": int(count),
              "share": _safe_fraction(count, len(frame))}
             for name, count in frame["type_text"].value_counts().reindex(TYPE_NAMES, fill_value=0).items()]
    lengths = [{**key, "length_basis": basis, "rows": len(frame), **_statistics(frame[column])}
               for basis, column in (("raw", "raw_words"), ("clean", "words"))]
    truncation = [{**key, "max_len": n, "rows": len(frame), "truncated_rows": int(frame["words"].gt(n).sum()),
                   "truncation_rate": _safe_fraction(frame["words"].gt(n).sum(), len(frame))} for n in (255, 500)]
    return classes, years, types, lengths, truncation


def build_report(binary, references, coverage):
    refs = {**references, SUPERVISED: Identities.union(*(references[name] for name, detail in coverage.items()
            if detail.get("role") in ("supervised", "evaluation")))}
    excluded = Identities.union(refs[EXCLUSIONS], refs[SUPERVISED], refs[PROTECTED])
    refs[EXCLUSIONS] = excluded
    independent = binary.loc[~excluded.matches(binary)]
    lengths, classes, years, types, truncation, percentiles, overlaps, plans, warnings = ([] for _ in range(9))
    for name, (value, minimum) in percentile_thresholds(independent["words"]).items():
        eligible = binary.iloc[:0] if minimum is None else binary.loc[binary["words"].ge(minimum)]
        remaining = independent.iloc[:0] if minimum is None else independent.loc[independent["words"].ge(minimum)]
        key = {"percentile": name, "quantile_words": value, "minimum_clean_words": minimum}
        row = {**key, **_size(eligible, "eligible"), **_size(remaining, "independent"),
               "prior_supervised_overlap": int(refs[SUPERVISED].matches(eligible).sum()),
               "protected_holdout_overlap": int(refs[PROTECTED].matches(eligible).sum()),
               "excluded_supervised_or_holdout": len(eligible) - len(remaining),
               "prior_embedding_overlap": int(refs[EMBEDDINGS].matches(eligible).sum()),
               "independent_embedding_overlap": int(refs[EMBEDDINGS].matches(remaining).sum()),
               "independent_without_embedding_overlap": int((~refs[EMBEDDINGS].matches(remaining)).sum())}
        if minimum is None:
            warnings.append({"percentile": name, "warning": "undefined_percentile_empty_independent_pool"})
        counts = _counts(remaining)
        for balanced in (False, True):
            schedule = _plans(counts, balanced)
            suffix = schedule[0]["class_plan"]
            row[f"{suffix}_cv_feasible"] = all(f["status"] != "infeasible" for f in schedule[:-1])
            row[f"{suffix}_holdout_feasible"] = schedule[-1]["status"] != "infeasible"
            planned_for = ("planned_neural_jobs", "planned_fasttext_fits", "feasible_neural_jobs", "feasible_fasttext_fits")
            row.update({f"{suffix}_{field}": sum(f[field] for f in schedule) for field in planned_for})
            plans.extend({**key, **f} for f in schedule)
        percentiles.append(row)

        for scope, frame in (("all_eligible", eligible), ("independent_supervised", remaining)):
            scope_key = {**key, "scope": scope}
            c, y, t, l, tr = _distributions(frame, scope_key)
            for target, rows in ((classes, c), (years, y), (types, t), (lengths, l), (truncation, tr)):
                target.extend(rows)
            for ref_name, identity in refs.items():
                overlaps.append({**scope_key, "reference": ref_name, "rows": len(frame),
                                 "reference_role": coverage.get(ref_name, {}).get("role", "aggregate"),
                                 **_overlap(frame, identity)})
    for scope, frame in (("all_eligible", binary), ("independent_supervised", independent)):
        for basis, column in (("raw", "raw_words"), ("clean", "words")):
            lengths.append({"percentile": "reference_population", "scope": scope, "length_basis": basis,
                            "rows": len(frame), **_statistics(frame[column])})
    for name, details in coverage.items():
        if details.get("status") in ("partial_or_unavailable", "unavailable"):
            warnings.append({"reference": name, "warning": "partial_archive_coverage", "reason": details.get("reason")})
    warnings.extend({k: r[k] for k in ("percentile", "class_plan", "protocol", "fold", "status", "warnings")}
                    for r in plans if r["warnings"])

    tables = {name: pd.DataFrame(rows) for name, rows in (
        ("percentile_summary", percentiles), ("class_distribution", classes), ("type_distribution", types),
        ("length_statistics", lengths), ("overlap_audit", overlaps), ("truncation_summary", truncation),
        ("split_capacity", plans),
    )}
    tables["class_year_distribution"] = pd.DataFrame(
        years, columns=["percentile", "quantile_words", "minimum_clean_words", "scope", "class", "year", "rows"])
    summary = {"analysis": "Preliminary percentile feasibility audit. No prospective split or final test is selected.",
               "populations": {**_size(binary, "eligible"), **_size(independent, "independent"),
                               "independent_embedding_overlap": int(refs[EMBEDDINGS].matches(independent).sum()),
                               "independent_without_embedding_overlap": int((~refs[EMBEDDINGS].matches(independent)).sum())},
               "historical_reference_coverage": coverage,
               "percentiles": json.loads(tables["percentile_summary"].to_json(orient="records", double_precision=12)),
               "warnings": warnings,
               "method": {
                   "length": "Whitespace tokens, using the original raw representative and its cleaned normalized text separately. Thresholds use the cleaned count before truncation.",
                   "percentiles": "Linear interpolation over the entire verified independent supervised pool for feasibility only. Rank = (n - 1) × percentile / 100, calculated with exact integer rank arithmetic. Apply ceil to the interpolated value; include all texts with at least that many words, including every tie.",
                   "future_test_protocol": "Reserve the outer holdout from the independent pool before estimating any cutoff. Set and freeze the cutoff using development lengths only, then apply that same integer cutoff to both partitions without tuning it on the final set. This audit's 80/20 counts are projections after the illustrative cutoff; actual sizes can differ.",
                   "independence": "Exclude exact row ID or normalized hash matches to known supervised and protected sources. Embedding exposure is counted separately; partial archival coverage limits the exclusions that can be verified.",
                   "allocation": "Count-only largest-remainder quotas. Native outer test rounds 20% of the cohort; balanced outer test rounds 20% per class. CV uses five roughly equal test folds and early-stopping validation of 10% of development; final holdout training uses 12.5% of development for validation. No row assignments or new splits are created.",
                   "support": f"Both classes are required in train, validation and test. Low-support warnings use {MIN_VALIDATION_PER_CLASS} validation rows, {MIN_CV_TEST_PER_CLASS} CV test rows and {MIN_OUTER_TEST_PER_CLASS} outer test rows per class as planning floors. No percentile is selected automatically.",
                   "jobs": "Four E1–E4 neural jobs and one shared FastText fit per feasible partition. A fully feasible CV plus holdout plan has 24 neural jobs and 6 fits. Any future fit must exclude its validation/test and the new outer holdout; these are counts only.",
               }}
    return tables, summary


def _plot(path, summary):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import numpy as np

    positions = np.arange(len(summary))
    labels = [f"{r.percentile}\n{int(r.minimum_clean_words)}+ words" if pd.notna(r.minimum_clean_words)
              else f"{r.percentile}\nUndefined" for r in summary.itertuples(index=False)]
    fig, ax = plt.subplots(figsize=(8.4, 4.6), constrained_layout=True)
    for i, (key, title, color) in enumerate((
        ("eligible_rows", "All eligible at cutoff", "#86929D"),
        ("independent_rows", "Independent supervised pool", "#0072B2"),
        ("independent_balanced_max", "Independent balanced capacity", "#009E73"),
    )):
        ax.bar(positions + (i - 1) * 0.24, summary[key], width=0.23, label=title, color=color)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Binary texts")
    ax.set_title("Preliminary percentile feasibility")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def publish(output, tables, summary):
    if output.exists():
        raise FileExistsError(f"Analysis output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(f".percentile_feasibility_{uuid4().hex}")
    stage.mkdir()
    try:
        for name, frame in tables.items():
            csv(stage / f"{name}.csv", frame)
        _plot(stage / FIGURE, tables["percentile_summary"])
        write_json(stage / "audit_summary.json", {**summary, "figure": FIGURE,
                   "artifact_rows": {f"{name}.csv": len(frame) for name, frame in tables.items()}})
        stage.rename(output)
    finally:
        if stage.is_dir():
            for file in stage.iterdir():
                file.unlink()
            stage.rmdir()


def analyze(root, cfg, raw_path, legacy_root, *, output_dir=None):
    output = Path(output_dir) if output_dir is not None else (root / "analysis/percentile_feasibility")
    if output.exists():
        raise FileExistsError(f"Analysis output already exists: {output}")
    binary, raw, provenance = _approved_population(root, cfg, raw_path)
    raw_text = raw["content"].iloc[binary["row_id"].astype(int).to_numpy() - 1]
    binary["raw_words"] = raw_text.map(lambda value: len(value.split())).to_numpy()
    references, coverage = history(root, cfg, legacy_root)
    tables, report = build_report(binary, references, coverage)
    publish(output, tables, {**report, **provenance})
    return report


def main(argv=None):
    from src.utils.logger import run_logging
    from src.utils.run_context import allocate_run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, help="Read-only repository containing archived B2 data")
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
        target = ctx.output_dir / "percentile_feasibility"
        result = analyze(root, cfg, ROOT / cfg["paths"]["raw_csv"], legacy, output_dir=target)
    print(f"{result['populations']['independent_rows']} independent supervised candidates; {target}")


if __name__ == "__main__":
    main()
