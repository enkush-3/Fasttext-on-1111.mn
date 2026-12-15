"""Stage publication, descriptive aggregation, and Markdown reporting."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.analysis.attention_diagnostics import figures
from src.utils.io import csv, file_sha256, fingerprint, job_lock, read_json, write_bytes, write_json


MANIFEST = "stage.json"


def _files(path):
    return {file.name: file_sha256(file) for file in sorted(path.iterdir())
            if file.is_file() and file.name != MANIFEST}


def verify_stage(path, scope):
    seal = read_json(path / MANIFEST)
    if (seal["scope"] != scope or seal["stage"] != path.name or seal["files"] != _files(path)
            or seal["sha256"] != fingerprint({k: v for k, v in seal.items() if k != "sha256"})):
        raise ValueError(f"Diagnostic stage identity or file checksum mismatch: {path}")
    return seal


@contextmanager
def stage_directory(root, name, scope):
    """Publish an immutable stage; retries only proceed after checking existing artifacts."""
    destination = root / name
    with job_lock(root / f".{name}.lock"):
        if destination.exists():
            verify_stage(destination, scope)
            yield None
            return
        with TemporaryDirectory(dir=root) as temp:
            stage = Path(temp) / name
            stage.mkdir()
            yield stage
            payload = {"scope": scope, "stage": name, "files": _files(stage)}
            write_json(stage / MANIFEST, {**payload, "sha256": fingerprint(payload)})
            stage.rename(destination)


def tables(directory, results):
    for name, records in results.items():
        csv(directory / name, pd.DataFrame(records))


def _aggregate(frame, by, metrics):
    values = {f"{metric}_{suffix}": (metric, method) for metric in metrics
              for suffix, method in (("mean", "mean"), ("sample_sd", "std"))}
    return frame.groupby(by, dropna=False, sort=True).agg(rows=(metrics[0], "count"), **values).reset_index()


def summarize_entropy(directory, extraction):
    frame = pd.read_csv(extraction / "entropy_rows.csv", dtype={"head": str})
    base = ["task", "protocol", "model", "head"]
    groups = ["length_group", "correct"]
    csv(directory / "entropy_by_fold_length_correctness.csv",
        _aggregate(frame, [*base, "seed", "fold", *groups], ("entropy",)))
    csv(directory / "entropy_by_length_correctness.csv", _aggregate(frame, [*base, *groups], ("entropy",)))
    pooled = _aggregate(frame, [*base, "length_group"], ("entropy",))
    csv(directory / "entropy_by_length.csv", pooled)
    figures.entropy_plots(directory, pooled)


def summarize_diversity(directory, extraction):
    frame = pd.read_csv(extraction / "head_pair_rows.csv")
    base = ["task", "protocol", "head_left", "head_right"]
    metrics = ("cosine_similarity", "js_divergence_nats")
    csv(directory / "head_pairs_by_fold.csv",
        _aggregate(frame, [*base, "seed", "fold", "length_group", "correct"], metrics))
    pooled = _aggregate(frame, base, metrics)
    csv(directory / "head_pair_summary.csv", pooled)
    ent = pd.read_csv(extraction / "entropy_rows.csv", dtype={"head": str})
    e4 = ent.loc[ent["model"].eq("E4")]
    csv(directory / "e4_head_entropy.csv", _aggregate(e4, ["task", "protocol", "head"], ("entropy",)))
    figures.diversity_plots(directory, pooled)


def _pretty(value):
    return "—" if pd.isna(value) else f"{value:.5g}"


def report(directory, root, plan):
    cv = pd.read_csv(root / "statistics/cv_corrected_tests.csv")
    final = pd.read_csv(root / "statistics/holdout_paired_tests.csv")
    parity = read_json(root / "extract/parity_summary.json")
    thresholds = read_json(root / "extract/length_boundaries.json")
    lines = [
        "# Attention diagnostics",
        "",
        "Энэ нь үндсэн үнэлгээний дараа хийсэн exploratory post-hoc шинжилгээ. LongText үр дүнг хамруулаагүй.",
        "",
        f"Prediction файл {plan['prediction_files']}, сэргээсэн attention checkpoint {parity['verified_runs']}.",
        "Архив raw logits хадгалаагүй. Сэргээсэн загварын ердийн forward болон attention жингээр тооцсон logits-ийг тулгасан. "
        "Архивтай softmax probability, predicted label болон epoch-оор тулгасан.",
        f"Logits-ийн дотоод тулгалтын хамгийн их абсолют зөрүү {_pretty(parity['max_logit_error'])}. "
        f"Архивын probability-тай тулгалтын хамгийн их абсолют зөрүү {_pretty(parity['max_archived_probability_error'])}.",
        "",
        "## CV",
        "",
        "| Task | Model − E1 | Mean Δ Macro-F1 (pp) | Sample SD (pp) | W/T/L | p | Holm p |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for row in cv.itertuples(index=False):
        lines.append(f"| {row.task} | {row.model} | {_pretty(row.mean_macro_f1_difference_pp)} "
                     f"| {_pretty(row.sample_sd_macro_f1_difference_pp)} | {row.wins}/{row.ties}/{row.losses} "
                     f"| {_pretty(row.p_raw)} | {_pretty(row.p_holm)} |")
    lines.extend([
        "",
        "Хоёр талт corrected repeated CV paired t-test нь mean(d)/(s × √(1/n + mean(n_test/n_train))) томьёотой. "
        "n=15, df=14. Training-ийн мөрийн тоонд validation орохгүй. Энэ нь fold хамаарлыг тооцсон ойролцоолсон үнэлгээ. "
        "Бүх fold тэнцвэл p=1, zero variance бүхий тэгээс ялгаатай зөрүүнд p тооцоогүй.",
        "",
        "## Final holdout",
        "",
        "| Task | Model − E1 | Δ Macro-F1 (pp) | Bootstrap 95% CI (pp) | Exact McNemar p | Holm p |",
        "|---|---|---:|---|---:|---:|",
    ])
    for row in final.itertuples(index=False):
        lines.append(f"| {row.task} | {row.model} | {_pretty(row.delta_macro_f1_pp)} | "
                     f"[{_pretty(row.bootstrap_ci95_lower_pp)}, {_pretty(row.bootstrap_ci95_upper_pp)}] "
                     f"| {_pretty(row.p_raw)} | {_pretty(row.p_holm)} |")
    lines.extend([
        "",
        "Paired bootstrap нь true class дотор мөрийг хамтад нь дахин түүвэрлэсэн 5,000 тойргийн percentile CI. "
        "CI бүр тусдаа 95%-ийн coverage-тэй. McNemar нь discordant зөв/буруу ангиллын хосыг шалгана. "
        "Holm-ийг task тус бүрийн гурван харьцуулалтад CV болон holdout тестээр тусад нь хэрэглэсэн.",
        "",
        "## Entropy, head diversity, жишээ ба алдаа",
        "",
        f"Development дээрх цэвэр уртын 1/3 ба 2/3 quantile босго {thresholds}. Тэнцсэн мөрийг доод бүлэгт оруулсан.",
        "Attention entropy нь padding-ийг хасна. Нэг токентой мөрийн entropy 0, all-padding мөрийн entropy тодорхойгүй. "
        "E4-ийн дундаж нь дөрвөн head-ийн normalized entropy-ийн арифметик дундаж. E1 нь uniform лавлагаа.",
        "E4-ийн Jensen–Shannon divergence нь natural log ашиглана. Өндөр cosine similarity нь head redundancy-ийн боломжит шинж. "
        "CV-д нэг бичвэр өөр seed-д дахин үнэлэгддэг тул нэгтгэсэн weight хэмжүүрүүд descriptive.",
        "Heatmap-д task, protocol, model, уртын бүлэг, зөв/буруу нөхцөл бүрээс seed 42-оор SHA-256 эрэмбэлсэн эхний жишээг сонгосон. "
        "Зөвхөн token position ба weight гаргасан.",
        "Алдааны хүснэгт confidence-ийг E1 болон attention загварын max probability-аар тус тус бүлэглэсэн. "
        "Agency12-ийн байгууллага нь баталгаажсан true class. Нэгж бүрийн support CSV-д бий.",
        "",
    ])
    write_bytes(directory / "summary.md", "\n".join(lines).encode("utf-8"))
    write_json(directory / "summary.json", {"plan": plan, "parity": parity, "development_length_boundaries": thresholds,
                                           "exploratory_post_hoc": True})
