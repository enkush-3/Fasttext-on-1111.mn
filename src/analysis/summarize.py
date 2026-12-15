"""Aggregate all 224 archived experiments (128 Main + 96 LongText) into paper/report summaries and figures."""

import argparse
from datetime import datetime
import json
import logging
from math import isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_project_path
from src.utils.io import MODELS, TASKS, artifact_path, csv, read_json, write_bytes, write_json
from src.utils.logger import run_logging
from src.utils.run_context import LOCAL_TIMEZONE, allocate_run, append_run_index

LOGGER = logging.getLogger("research.analysis.summarize")


def _load_main_runs_from_archive(runs_root: Path) -> pd.DataFrame:
    """Scan all archived raw run directories (config.json + metrics.json) without re-training."""
    rows = []
    if not runs_root.is_dir():
        return pd.DataFrame()
    for metrics_path in sorted(runs_root.glob("*/*/*/*/*/*/metrics.json")):
        config_path = metrics_path.with_name("config.json")
        if not config_path.is_file():
            continue
        cfg = read_json(config_path)
        metrics = read_json(metrics_path)
        identity = cfg.get("identity", {})
        test = metrics.get("test")
        if not test:
            continue
        rows.append({
            "task": identity.get("task"),
            "protocol": identity.get("protocol"),
            "seed": identity.get("seed"),
            "fold": identity.get("fold"),
            "model": str(identity.get("model", "")).upper(),
            "best_epoch": test.get("epoch"),
            "accuracy": float(test["accuracy"]),
            "macro_f1": float(test["macro_f1"]),
            "micro_f1": float(test["micro_f1"]),
            "weighted_f1": float(test["weighted_f1"]),
            "macro_precision": float(test["macro_precision"]),
            "macro_recall": float(test["macro_recall"]),
        })
    return pd.DataFrame(rows)


def _json_safe(value):
    """Recursively convert NaN/Inf floats to None for strict allow_nan=False JSON."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        return fval if isfinite(fval) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _summarize_main(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = []
    for task in TASKS:
        part = df.loc[df["task"].eq(task)]
        for model in [m.upper() for m in MODELS]:
            cv_part = part.loc[part["protocol"].eq("cv") & part["model"].eq(model)]
            ho_part = part.loc[part["protocol"].eq("holdout") & part["model"].eq(model)]
            rows.append({
                "task": task,
                "model": model,
                "cv_runs": int(len(cv_part)),
                "cv_macro_f1_mean": float(cv_part["macro_f1"].mean()) if len(cv_part) else np.nan,
                "cv_macro_f1_sd": float(cv_part["macro_f1"].std(ddof=1)) if len(cv_part) > 1 else np.nan,
                "cv_accuracy_mean": float(cv_part["accuracy"].mean()) if len(cv_part) else np.nan,
                "holdout_runs": int(len(ho_part)),
                "holdout_macro_f1": float(ho_part["macro_f1"].mean()) if len(ho_part) else np.nan,
                "holdout_accuracy": float(ho_part["accuracy"].mean()) if len(ho_part) else np.nan,
            })
    summary = pd.DataFrame(rows)
    # Add delta vs E1 in percentage points
    e1_cv = summary.loc[summary["model"].eq("E1")].set_index("task")["cv_macro_f1_mean"]
    e1_ho = summary.loc[summary["model"].eq("E1")].set_index("task")["holdout_macro_f1"]
    summary["cv_delta_vs_e1_pp"] = (summary["cv_macro_f1_mean"] - summary["task"].map(e1_cv)) * 100.0
    summary["holdout_delta_vs_e1_pp"] = (summary["holdout_macro_f1"] - summary["task"].map(e1_ho)) * 100.0
    return summary


def _summarize_longtext(compiled_dir: Path) -> tuple[pd.DataFrame, int]:
    jobs_path = compiled_dir / "longtext_evaluation_jobs.csv"
    if not jobs_path.is_file():
        return pd.DataFrame(), 0
    jobs = pd.read_csv(jobs_path)
    rows = []
    for percentile in ("P50", "P75", "P90", "P95"):
        sub = jobs.loc[jobs["percentile"].eq(percentile)]
        if sub.empty:
            continue
        cutoff = int(sub["cutoff"].iloc[0])
        for model in ("E1", "E2", "E3", "E4"):
            cv_part = sub.loc[sub["protocol"].eq("cv") & sub["model"].eq(model)]
            ho_part = sub.loc[sub["protocol"].eq("holdout") & sub["model"].eq(model)]
            rows.append({
                "percentile": percentile,
                "cutoff_words": cutoff,
                "model": model,
                "cv_runs": int(len(cv_part)),
                "cv_macro_f1_mean": float(cv_part["macro_f1"].mean()) if len(cv_part) else np.nan,
                "cv_macro_f1_sd": float(cv_part["macro_f1"].std(ddof=1)) if len(cv_part) > 1 else np.nan,
                "cv_gain_vs_e1_pp": float(cv_part["gain_pp"].mean()) if len(cv_part) else np.nan,
                "holdout_runs": int(len(ho_part)),
                "holdout_macro_f1": float(ho_part["macro_f1"].iloc[0]) if len(ho_part) else np.nan,
                "holdout_gain_vs_e1_pp": float(ho_part["gain_pp"].iloc[0]) if len(ho_part) else np.nan,
            })
    return pd.DataFrame(rows), int(len(jobs))


def _summarize_fasttext_screening(archive_root: Path) -> pd.DataFrame:
    matches = sorted(archive_root.glob("research_results/artifacts/agency12/fasttext/*/metrics_summary.csv"))
    if not matches:
        return pd.DataFrame()
    frame = pd.read_csv(matches[0])
    macro = frame.loc[frame["metric"].eq("macro_f1")].copy()
    if macro.empty:
        return pd.DataFrame()
    return macro[["method", "model", "n", "mean", "std", "min", "max"]].reset_index(drop=True)


def _summarize_diagnostics(compiled_dir: Path) -> dict:
    info: dict = {}
    cv_stats = compiled_dir / "cv_statistics.csv"
    if cv_stats.is_file():
        df = pd.read_csv(cv_stats)
        info["cv_tests"] = df[["task", "model", "baseline", "mean_macro_f1_difference_pp", "wins", "ties", "losses", "p_raw", "p_holm"]].to_dict("records")
        info["min_holm_p"] = float(df["p_holm"].min()) if not df.empty else None
    ho_stats = compiled_dir / "holdout_statistics.csv"
    if ho_stats.is_file():
        df = pd.read_csv(ho_stats)
        info["holdout_tests"] = df[["task", "model", "delta_macro_f1_pp", "bootstrap_ci95_lower_pp", "bootstrap_ci95_upper_pp", "p_holm"]].to_dict("records")
    entropy = compiled_dir / "attention_entropy.csv"
    if entropy.is_file():
        df = pd.read_csv(entropy)
        cv_ent = df.loc[df["protocol"].eq("cv")].groupby(["task", "model"], as_index=False)["mean"].mean()
        info["cv_entropy_mean"] = cv_ent.to_dict("records")
    head_sim = compiled_dir / "e4_head_similarity.csv"
    if head_sim.is_file():
        df = pd.read_csv(head_sim)
        info["e4_head_cosine_mean"] = (
            df.groupby(["task", "protocol"], as_index=False)["cosine_similarity_mean"].mean().to_dict("records")
        )
    temp_cv = compiled_dir / "temperature_cv.csv"
    if temp_cv.is_file():
        df = pd.read_csv(temp_cv)
        uni = df.loc[df["condition"].astype(str).eq("uniform")]
        if not uni.empty:
            info["temperature_uniform_cv_delta_pp"] = uni[["task", "model", "delta_vs_tau1_pp_mean", "entropy_mean"]].to_dict("records")
    return info


def _plot_main_results(path: Path, main_summary: pd.DataFrame) -> None:
    if main_summary.empty or main_summary["cv_macro_f1_mean"].isna().all():
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    try:
        colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
        for ax, (task, title) in zip(axes, (("binary", "Binary (Negative vs Neutral)"), ("agency12", "Agency12 (12 Agencies)"))):
            sub = main_summary.loc[main_summary["task"].eq(task)]
            if sub.empty or sub["cv_macro_f1_mean"].isna().all():
                continue
            x = np.arange(len(sub))
            vals = sub["cv_macro_f1_mean"].to_numpy() * 100.0
            errs = sub["cv_macro_f1_sd"].fillna(0.0).to_numpy() * 100.0
            bars = ax.bar(x, vals, yerr=errs, capsize=4, color=colors[: len(sub)], alpha=0.88, label="3x5 CV Mean +/- SD")
            ax.scatter(x, sub["holdout_macro_f1"].to_numpy() * 100.0, color="#1F2937", zorder=5, s=36, label="Fixed Holdout")
            ax.set_xticks(x)
            ax.set_xticklabels(sub["model"].tolist())
            ax.set_ylabel("Macro-F1 (%)")
            ax.set_title(title)
            ymin = max(0.0, float(np.nanmin(vals)) - 3.5)
            ymax = min(100.0, float(np.nanmax(vals)) + 3.5)
            ax.set_ylim(ymin, ymax)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            for bar, v in zip(bars, vals):
                if isfinite(float(v)):
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        axes[0].legend(loc="lower right", fontsize=8)
        fig.suptitle("Main 128 Runs: FastText FT1 + BiLSTM Attention Pooling Comparison", fontsize=11)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    finally:
        plt.close(fig)


def _plot_longtext_gains(path: Path, longtext_summary: pd.DataFrame) -> None:
    if longtext_summary.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=160)
    try:
        percentiles = ["P50", "P75", "P90", "P95"]
        x = np.arange(len(percentiles))
        width = 0.25
        palette = {"E2": "#F58518", "E3": "#54A24B", "E4": "#E45756"}
        for idx, model in enumerate(("E2", "E3", "E4")):
            sub = longtext_summary.loc[longtext_summary["model"].eq(model)].set_index("percentile").reindex(percentiles)
            vals = sub["cv_gain_vs_e1_pp"].to_numpy(dtype=float)
            ax.bar(x + (idx - 1) * width, vals, width=width, label=f"{model} - E1", color=palette[model], alpha=0.88)
        ax.axhline(0.0, color="#111827", linewidth=0.9)
        ax.set_xticks(x)
        labels = []
        for p in percentiles:
            match = longtext_summary.loc[longtext_summary["percentile"].eq(p), "cutoff_words"]
            labels.append(f"{p} (>={int(match.iloc[0])}w)" if len(match) else p)
        ax.set_xticklabels(labels)
        ax.set_ylabel("CV Macro-F1 Gain vs E1 (pp)")
        ax.set_title("LongText 96 Runs (max_len=500): Attention Gain Over Masked Mean (E1)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=9)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    finally:
        plt.close(fig)


def _plot_fasttext_comparison(path: Path, ft_df: pd.DataFrame) -> None:
    if ft_df.empty:
        return
    grouped = ft_df.groupby("method", as_index=False)["mean"].mean()
    order = [m for m in ("W2V", "FT1", "FT2", "FT3") if m in set(grouped["method"])]
    grouped = grouped.set_index("method").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=160)
    try:
        colors = ["#9CA3AF" if m != "FT1" else "#2563EB" for m in grouped["method"]]
        vals = grouped["mean"].to_numpy() * 100.0
        bars = ax.bar(grouped["method"], vals, color=colors, alpha=0.9)
        ax.set_ylabel("Mean Macro-F1 across E1-E4 (%)")
        ax.set_title("Embedding Screening (Agency12): Custom FT1 vs W2V, FT2, Pretrained FT3")
        ax.set_ylim(max(0.0, float(np.min(vals)) - 3.0), min(100.0, float(np.max(vals)) + 2.5))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    finally:
        plt.close(fig)


def _format_markdown(payload: dict, main_summary: pd.DataFrame, longtext_summary: pd.DataFrame, ft_df: pd.DataFrame) -> str:
    counts = payload["experiment_counts"]
    lines = [
        "# 11-11.mn FastText + BiLSTM Attention Судалгааны Нэгтгэл (Paper & Report Summary)",
        "",
        f"- **Нийт баталгаажсан туршилтын тоо:** **{counts['total_verified_runs']}** "
        f"(Үндсэн судалгаа: `{counts['main_runs']}` [CV `{counts['main_cv_runs']}` + Holdout `{counts['main_holdout_runs']}`], "
        f"LongText судалгаа: `{counts['longtext_runs']}` [CV `{counts['longtext_cv_runs']}` + Holdout `{counts['longtext_holdout_runs']}`]).",
        "- **Өгөгдлийн эх сурвалж:** `outputs/archive/` (дахин сургалт хийгээгүй, архивын баталгаажсан үр дүнгээс нэгтгэв).",
        "",
        "## 1. RQ1 — Үндсэн үр дүн (128 туршилт, max_len=255)",
        "",
        "| Task | Model | 3×5 CV Macro-F1 (%) | Δ vs E1 (pp) | Fixed Holdout Macro-F1 (%) | Holdout Δ vs E1 (pp) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in main_summary.iterrows():
        lines.append(
            f"| {row['task']} | {row['model']} | "
            f"{row['cv_macro_f1_mean'] * 100:.2f} ± {row['cv_macro_f1_sd'] * 100:.2f} | "
            f"{row['cv_delta_vs_e1_pp']:+.2f} | "
            f"{row['holdout_macro_f1'] * 100:.2f} | "
            f"{row['holdout_delta_vs_e1_pp']:+.2f} |"
        )

    diag = payload.get("diagnostics", {})
    if diag.get("min_holm_p") is not None:
        lines.extend([
            "",
            f"- **Статистик дүгнэлт (Corrected paired t-test + Holm):** Хамгийн бага Holm-adjusted `p = {diag['min_holm_p']:.4f}` "
            "(ямар ч attention хувилбар E1 masked mean-ээс статистикийн хувьд ач холбогдолтой давамгайлаагүй).",
        ])

    if not longtext_summary.empty:
        lines.extend([
            "",
            "## 2. RQ2 — Урт бичвэрийн туршилт (LongText, 96 туршилт, max_len=500)",
            "",
            "| Percentile | Босго (үг ≥) | Model | 5-Fold CV Macro-F1 (%) | CV Δ vs E1 (pp) | Holdout Macro-F1 (%) | Holdout Δ vs E1 (pp) |",
            "|---|---:|---|---:|---:|---:|---:|",
        ])
        for _, row in longtext_summary.iterrows():
            lines.append(
                f"| {row['percentile']} | {int(row['cutoff_words'])} | {row['model']} | "
                f"{row['cv_macro_f1_mean'] * 100:.2f} ± {row['cv_macro_f1_sd'] * 100:.2f} | "
                f"{row['cv_gain_vs_e1_pp']:+.2f} | "
                f"{row['holdout_macro_f1'] * 100:.2f} | "
                f"{row['holdout_gain_vs_e1_pp']:+.2f} |"
            )

    if diag.get("cv_entropy_mean") or diag.get("e4_head_cosine_mean"):
        lines.extend(["", "## 3. RQ3 — Attention Механизмын Оношилгоо", ""])
        if diag.get("cv_entropy_mean"):
            lines.append("**CV Normalized Attention Entropy (1.0 = жигд / uniform):**")
            for item in diag["cv_entropy_mean"]:
                lines.append(f"- `{item['task']}` / `{item['model']}`: `{item['mean']:.4f}`")
        if diag.get("e4_head_cosine_mean"):
            lines.append("")
            lines.append("**E4 Multi-Head Cosine Similarity (6 head pair-ийн дундаж):**")
            for item in diag["e4_head_cosine_mean"]:
                lines.append(f"- `{item['task']}` / `{item['protocol']}`: `{item['cosine_similarity_mean']:.4f}`")
        if diag.get("temperature_uniform_cv_delta_pp"):
            lines.append("")
            lines.append("**Temperature Sensitivity — Uniform (τ → ∞) үеийн CV Macro-F1 зөрүү (vs τ=1):**")
            for item in diag["temperature_uniform_cv_delta_pp"]:
                lines.append(f"- `{item['task']}` / `{item['model']}`: `{item['delta_vs_tau1_pp_mean']:+.2f} pp`")

    if not ft_df.empty:
        lines.extend([
            "",
            "## 4. Embedding Сонголт (FastText FT1 vs W2V, FT2, FT3)",
            "",
            "| Method | Mean Macro-F1 across models (%) |",
            "|---|---:|",
        ])
        for method, grp in ft_df.groupby("method"):
            lines.append(f"| {method} | {grp['mean'].mean() * 100:.2f}% |")

    lines.extend(["", "## 5. Үүсгэсэн график ба хүснэгтүүд"])
    for rel in payload.get("tables", []):
        lines.append(f"- `{rel}`")
    for fig_path in payload.get("figures", []):
        lines.append(f"- `figures/{Path(fig_path).name}`")
    lines.append("")
    return "\n".join(lines)


def summarize(archive_root: Path, output_dir: Path, *, make_plots: bool = True) -> dict:
    """Summarize all archived experiments under outputs/archive/ into output_dir."""
    archive_root = Path(archive_root)
    output_dir = Path(output_dir)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)

    runs_root = archive_root / "research_results" / "artifacts" / "research" / "runs"
    compiled_dir = archive_root / "compiled_tables"

    main_jobs = _load_main_runs_from_archive(runs_root)
    if main_jobs.empty and (compiled_dir / "main_evaluation_jobs.csv").is_file():
        main_jobs = pd.read_csv(compiled_dir / "main_evaluation_jobs.csv")
    main_summary = _summarize_main(main_jobs)

    longtext_summary, longtext_count = _summarize_longtext(compiled_dir)
    ft_df = _summarize_fasttext_screening(archive_root)
    diagnostics = _summarize_diagnostics(compiled_dir)

    main_cv = int(main_jobs["protocol"].eq("cv").sum()) if not main_jobs.empty else 0
    main_ho = int(main_jobs["protocol"].eq("holdout").sum()) if not main_jobs.empty else 0
    lt_cv = int(longtext_summary["cv_runs"].sum()) if not longtext_summary.empty else 0
    lt_ho = int(longtext_summary["holdout_runs"].sum()) if not longtext_summary.empty else 0

    generated_tables = []
    if not main_summary.empty:
        csv(tables_dir / "main_summary.csv", main_summary)
        generated_tables.append("tables/main_summary.csv")
    if not longtext_summary.empty:
        csv(tables_dir / "longtext_summary.csv", longtext_summary)
        generated_tables.append("tables/longtext_summary.csv")
    if not ft_df.empty:
        csv(tables_dir / "fasttext_comparison.csv", ft_df)
        generated_tables.append("tables/fasttext_comparison.csv")

    generated_figures = []
    if make_plots:
        figures_dir.mkdir(parents=True, exist_ok=True)
        if not main_summary.empty and not main_summary["cv_macro_f1_mean"].isna().all():
            fig_main = figures_dir / "main_macro_f1_summary.png"
            _plot_main_results(fig_main, main_summary)
            generated_figures.append(str(fig_main))
        if not longtext_summary.empty:
            fig_lt = figures_dir / "longtext_gain_summary.png"
            _plot_longtext_gains(fig_lt, longtext_summary)
            generated_figures.append(str(fig_lt))
        if not ft_df.empty:
            fig_ft = figures_dir / "fasttext_embedding_comparison.png"
            _plot_fasttext_comparison(fig_ft, ft_df)
            generated_figures.append(str(fig_ft))

    payload = _json_safe({
        "generated_at": datetime.now(LOCAL_TIMEZONE).isoformat(),
        "archive_root": str(archive_root),
        "output_dir": str(output_dir),
        "experiment_counts": {
            "main_runs": int(len(main_jobs)),
            "main_cv_runs": main_cv,
            "main_holdout_runs": main_ho,
            "longtext_runs": longtext_count,
            "longtext_cv_runs": lt_cv,
            "longtext_holdout_runs": lt_ho,
            "total_verified_runs": int(len(main_jobs)) + longtext_count,
        },
        "main_summary": main_summary.to_dict("records") if not main_summary.empty else [],
        "longtext_summary": longtext_summary.to_dict("records") if not longtext_summary.empty else [],
        "diagnostics": diagnostics,
        "tables": generated_tables,
        "figures": generated_figures,
    })
    write_json(output_dir / "summary.json", payload)
    md_text = _format_markdown(payload, main_summary, longtext_summary, ft_df)
    write_bytes(output_dir / "paper_summary.md", md_text.encode("utf-8"))
    LOGGER.info(
        "Нэгтгэл дууслаа. Нийт=%d туршилт (Үндсэн=%d, LongText=%d). Гаралт=%s",
        payload["experiment_counts"]["total_verified_runs"],
        payload["experiment_counts"]["main_runs"],
        payload["experiment_counts"]["longtext_runs"],
        output_dir,
    )
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="224 туршилтын өгүүлэл/тайлангийн нэгтгэл ба график гаргах")
    parser.add_argument("--archive-root", type=Path, default=None, help="Архивын хавтас (default: outputs/archive)")
    parser.add_argument("--no-plots", action="store_true", help="График зурахгүйгээр зөвхөн CSV/JSON/MD гаргах")
    args = parser.parse_args(argv)

    cfg = load_config()
    paths = cfg["paths"]
    logs_root = artifact_path(resolve_project_path(paths.get("logs_dir", "logs")))
    outputs_root = artifact_path(resolve_project_path(paths.get("outputs_dir", "outputs")))
    archive_root = (
        artifact_path(args.archive_root)
        if args.archive_root is not None
        else artifact_path(resolve_project_path(paths.get("archive_dir", "outputs/archive")))
    )

    ctx = allocate_run("analysis", logs_root=logs_root, outputs_root=outputs_root)
    meta = ctx.to_metadata(task="all", status="running", extra={"analysis_kind": "summarize"})
    write_json(ctx.output_dir / "run_meta.json", meta)

    with run_logging(ctx.log_dir):
        try:
            result = summarize(archive_root, ctx.output_dir / "summarize", make_plots=not args.no_plots)
            meta["status"] = "completed"
            meta["finished_at"] = datetime.now(LOCAL_TIMEZONE).isoformat()
            write_json(ctx.output_dir / "run_meta.json", meta)
            append_run_index(outputs_root, meta)
            print(json.dumps(result["experiment_counts"], ensure_ascii=False, indent=2))
            return 0
        except KeyboardInterrupt:
            meta["status"] = "interrupted"
            meta["finished_at"] = datetime.now(LOCAL_TIMEZONE).isoformat()
            write_json(ctx.output_dir / "run_meta.json", meta)
            append_run_index(outputs_root, meta)
            LOGGER.exception("Summarize хэрэглэгчийн хүсэлтээр тасалдлаа.")
            return 130
        except Exception as error:
            meta["status"] = "failed"
            meta["error"] = f"{type(error).__name__}: {error}"
            meta["finished_at"] = datetime.now(LOCAL_TIMEZONE).isoformat()
            write_json(ctx.output_dir / "run_meta.json", meta)
            append_run_index(outputs_root, meta)
            LOGGER.exception("Summarize хийхэд алдаа гарлаа.")
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
