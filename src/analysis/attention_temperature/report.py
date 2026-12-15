"""Descriptive summaries for the prespecified grid; no temperature selection."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.attention_temperature.pooling import TEMPERATURES, condition
from src.analysis.attention_temperature.runner import HIST_EDGES, MEASURES, METRICS
from src.utils.io import csv, write_bytes, write_json

GRID = tuple(condition(t) for t in TEMPERATURES)
COMPARISONS = ("delta_vs_tau1_pp", "delta_vs_e1_pp")
TIE_PP = 1e-10


def summaries(frame):
    cv = frame.loc[frame["protocol"].eq("cv")]
    final = frame.loc[frame["protocol"].eq("holdout")].copy()
    rows, paired = [], []
    for (task, model, name), group in cv.groupby(["task", "model", "condition"], sort=False):
        positions = set(zip(group["seed"], group["fold"]))
        expected = {(seed, fold) for seed in (42, 123, 2026) for fold in range(1, 6)}
        if len(group) != 15 or positions != expected:
            raise ValueError("Temperature CV requires fifteen distinct archived fold positions")
        scope = {"task": task, "protocol": "cv", "model": model, "condition": name, "folds": len(group)}
        aggregated = {f"{k}_{suffix}": values for k in (*METRICS, *MEASURES, *COMPARISONS)
                      for suffix, values in (("mean", group[k].mean()), ("sample_sd", group[k].std(ddof=1)))}
        rows.append({**scope, **aggregated, "row_observations": int(group["rows"].sum()),
                     "changed_vs_tau1": int(group["changed_vs_tau1"].sum()), "changed_vs_e1": int(group["changed_vs_e1"].sum())})
        for difference in COMPARISONS:
            delta = group[difference]
            paired.append({**scope, "baseline": "tau1" if difference == COMPARISONS[0] else "E1",
                           "mean_delta_macro_f1_pp": delta.mean(), "sample_sd_delta_macro_f1_pp": delta.std(ddof=1),
                           "wins": int(delta.gt(TIE_PP).sum()), "ties": int(delta.abs().le(TIE_PP).sum()),
                           "losses": int(delta.lt(-TIE_PP).sum())})
    for task, part in frame.groupby("task"):
        expected = {(model, name) for model in ("E2", "E3", "E4") for name in GRID}
        if set(zip(part["model"], part["condition"])) != expected:
            raise ValueError(f"Temperature grid incomplete: {task}")
        targets = final.loc[final["task"].eq(task)]
        if len(targets) != len(expected) or set(zip(targets["model"], targets["condition"])) != expected:
            raise ValueError(f"Final holdout results incomplete: {task}")
    return pd.DataFrame(rows), pd.DataFrame(paired), final


def _series(stage, cv, final):
    for protocol, table in (("cv", cv), ("holdout", final)):
        suffix = "_mean" if protocol == "cv" else ""
        hist = protocol == "cv"
        for task, group in table.groupby("task"):
            for metric, label in (("entropy", "Normalized entropy"), ("macro_f1", "Macro-F1")):
                fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
                for model, series in group.groupby("model"):
                    indexed = series.set_index("condition").reindex(GRID)
                    line = ax.errorbar(np.arange(len(GRID) - 1), indexed[metric + suffix].iloc[:-1],
                                       yerr=indexed[f"{metric}_sample_sd"].iloc[:-1] if hist else None,
                                       marker="o", capsize=3, label=model)
                    ax.errorbar(len(GRID) - 1, indexed[metric + suffix].iloc[-1],
                                yerr=indexed[f"{metric}_sample_sd"].iloc[-1] if hist else None,
                                fmt="x", capsize=3, color=line[0].get_color())
                ax.set_xticks(range(len(GRID)), GRID)
                ax.set(xlabel="Temperature (uniform shown separately)", ylabel=label,
                       title=f"{task} · {protocol} · {label}")
                ax.axvline(GRID.index("1.0"), color="grey", linestyle="--", alpha=0.5)
                ax.axvline(len(GRID) - 1.5, color="grey", alpha=0.4)
                ax.legend()
                fig.savefig(stage / f"{task}_{protocol}_temperature_vs_{metric}.png", dpi=140)
                plt.close(fig)

            fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
            for model, series in group.groupby("model"):
                series = series.set_index("condition").reindex(GRID)
                x, y = series["entropy" + suffix], series["macro_f1" + suffix]
                line, = ax.plot(x.iloc[:-1], y.iloc[:-1], marker="o", label=model)
                ax.scatter(x.iloc[-1], y.iloc[-1], marker="x", color=line.get_color())
                base = GRID.index("1.0")
                ax.scatter(x.iloc[base], y.iloc[base], facecolors="none", edgecolors=line.get_color(), s=90)
            ax.set(xlabel="Normalized entropy", ylabel="Macro-F1",
                   title=f"{task} · {protocol} · circle outline: tau=1, x: uniform")
            ax.legend()
            fig.savefig(stage / f"{task}_{protocol}_entropy_vs_macro_f1.png", dpi=140)
            plt.close(fig)


def _score_plots(stage, histogram):
    edges = HIST_EDGES.copy()
    edges[[0, -1]] = [2 * edges[1], 2 * edges[-2]]
    for (task, protocol), group in histogram.groupby(["task", "protocol"]):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
        for ax, (model, part) in zip(axes, group.groupby("model")):
            for basis, subset in part.groupby("score_basis"):
                counts = subset.groupby("bin")["count"].sum().reindex(range(len(edges) - 1), fill_value=0)
                ax.stairs(counts / counts.sum(), edges, label=basis)
            ax.set_xscale("symlog", linthresh=1e-4)
            ax.set(xlabel="Attention score", title=model)
            ax.legend()
        axes[0].set_ylabel("Probability mass per bin")
        fig.suptitle(f"{task} · {protocol} · valid tokens only")
        fig.savefig(stage / f"{task}_{protocol}_score_distribution.png", dpi=140)
        plt.close(fig)


def write(stage, analysis, plan):
    frame = pd.read_csv(analysis / "sensitivity_by_split.csv", dtype={"condition": str})
    cv, paired, final = summaries(frame)
    csv(stage / "cv_summary.csv", cv)
    csv(stage / "cv_paired_differences.csv", paired)
    csv(stage / "final_holdout_summary.csv", final)
    _series(stage, cv, final)
    _score_plots(stage, pd.read_csv(analysis / "score_histogram.csv"))
    parity = pd.read_csv(analysis / "baseline_parity.csv")
    maxima = {key: float(parity[key].max()) for key in
              ("original_forward_logits_max_abs_error", "archive_softmax_max_abs_error", "prior_row_head_entropy_max_abs_error")}
    metrics_json = {name: table.astype(object).where(table.notna(), None).to_dict("records")
                    for name, table in (("cv_summary", cv), ("cv_paired_differences", paired), ("final_holdout", final))}
    write_json(stage / "summary.json", {"exploratory_post_hoc": True, "conditions": list(GRID),
                                        "verified_attention_checkpoints": len(parity), "parity_max_abs_error": maxima,
                                        "archive_sha256": plan["archive_sha256"], **metrics_json})
    lines = [
        "# Attention temperature sensitivity",
        "",
        "Үндсэн Binary болон Agency12 архивын inference-д урьдчилан тогтоосон бүх temperature болон uniform нөхцөлийг "
        "exploratory post-hoc байдлаар харуулав. Shortlist, шилдэг temperature эсвэл шинэ hyperparameter сонгоогүй.",
        "",
        f"τ=1 үед {len(parity)} checkpoint-ийн ердийн forward logits, архивын softmax probability, predicted label, "
        f"Macro-F1 болон мөр/head бүрийн өмнөх entropy шалгагдсан. Хамгийн их абсолют зөрүү {maxima}. "
        "Архивласан evaluation нь raw logits хадгалдаггүй.",
        "",
        "## Хэмжүүрийн тайлбар",
        "",
        "- E2-д raw болон scaled score ижил. E3-д 1/√300, E4-д head хэмжээ 75 тул 1/√75 scaling-ийг хадгалсан.",
        "- Diagnostic CSV нь valid token-ий score mean, population variance/std, min/max/range, мөн бичвэр доторх "
        "score стандарт хазайлтыг тусад нь гаргасан. Score histogram нь raw/scaled bin дэх probability mass.",
        "- E4-ийн uniform attention нь projected V болон output projection-ийг хэвээр ашигладаг. E1 нь encoder state-ийг "
        "masked mean-аар шууд нэгтгэдэг.",
        "- Uniform-аас ялгарал нь total variation distance, E4 Jensen–Shannon divergence нь natural log ашигласан nats.",
        "- Query norm нь сургалтын дараах checkpoint-оос хэмжигдсэн. Actual initialization checkpoint ашиглаагүй.",
        "- CV нь 15 fold-ийн тэнцүү жинтэй mean, sample SD ашигласан. Өөрчлөгдсөн prediction count нь fold-ийн мөрийн "
        "тооллого тул seed давтагдана. Holdout тусдаа.",
        "",
        "## Үр дүн",
        "",
        "| Task | Protocol | Model | Temperature | Macro-F1 | Entropy | Δ vs τ=1 (pp) | Δ vs E1 (pp) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for protocol, table, suffix in (("cv", cv, "_mean"), ("holdout", final, "")):
        for (task, model), group in table.groupby(["task", "model"]):
            for name, row in group.set_index("condition").reindex(GRID).iterrows():
                lines.append(f"| {task} | {protocol} | {model} | {name} | {row['macro_f1' + suffix]:.6f} | "
                             f"{row['entropy' + suffix]:.6f} | {row['delta_vs_tau1_pp' + suffix]:+.4f} | "
                             f"{row['delta_vs_e1_pp' + suffix]:+.4f} |")
    write_bytes(stage / "summary.md", ("\n".join(lines) + "\n").encode("utf-8"))
