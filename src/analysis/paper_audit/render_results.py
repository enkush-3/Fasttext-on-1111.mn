"""Publication figures and tables. Write only below paper/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from src.analysis.paper_audit.result_data import TASK_LABELS
from src.utils.io import write_bytes

MODELS = ["E1", "E2", "E3", "E4"]
COLORS = dict(zip(MODELS, ("#505b69", "#276881", "#b35329", "#27764e")))
TEMPS = ["0.05", "0.1", "0.25", "0.5", "1.0", "2.0", "5.0", "uniform"]


class PaperOutput:
    def __init__(self, paper):
        self.paper = Path(paper)
        self.figures = self.paper / "figures"
        self.tables = self.paper / "tables"
        for folder in (self.figures, self.tables):
            folder.mkdir(exist_ok=True)
        plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                             "axes.spines.right": False, "axes.labelpad": 5,
                             "pdf.fonttype": 42, "savefig.facecolor": "white"})

    def table(self, table, name):
        write_bytes(self.tables / f"{name}.csv", table.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        tex = table.to_latex(index=False, float_format=lambda x: f"{x:.6g}", escape=True, na_rep="--")
        write_bytes(self.tables / f"{name}.tex", tex.encode("utf-8"))
        return table

    def save(self, fig, name):
        fig.savefig(self.figures / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
        path = self.figures / f"{name}.png"
        fig.savefig(path, dpi=400, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        return path


def architecture(out, layers, cfg):
    params = cfg["bilstm"]
    relation = layers.iloc[0]
    fig, ax = plt.subplots(figsize=(3.6, 3.55), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    def node(x, y, width, height, text, color="#eaf2f7"):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.008", facecolor=color,
                                    edgecolor="#415468", linewidth=0.8))
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center")

    def arrow(x, y, xf, yf):
        ax.annotate("", xy=(xf, yf), xytext=(x, y), arrowprops={"arrowstyle": "->", "lw": 0.85, "color": "#415468"})

    node(.18, .89, .64, .085, f"Frozen FastText · {cfg['fasttext']['vector_size']}D")
    h1, h2 = params["hidden_sizes"]
    node(.18, .714, .64, .114, f"Packed BiLSTM\n{h1} → {h2} hidden units per direction")
    arrow(.5, .89, .5, .828)
    for i, label in enumerate(("E1\nMean", "E2\nAdditive", "E3\nDot-product", "E4\nMulti-head")):
        x = .017 + i * .247
        node(x, .47, .225, .119, label, "#f4f7fa")
        arrow(.5, .714, x + .1125, .589)
        arrow(x + .1125, .47, .5, .32)
    node(.16, .212, .68, .108, f"Dense {relation.dense_dim} + ReLU\nClassifier dropout {params['dropout']}")
    arrow(.5, .212, .5, .14)
    node(.20, .039, .60, .10, "Class logits · 2 or 12", "#f4f7fa")
    return out.save(fig, "architecture")


def lengths(out, data):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.7), layout="constrained", sharey=True)
    for ax, (task, title) in zip(axes, TASK_LABELS.items()):
        for scope, label, color in (("development", "Development", "#276881"), ("fixed_test", "Fixed holdout", "#b35329")):
            values = np.sort(data["token_values"][task, scope])
            ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=label, color=color, lw=1.3)
        ax.axvline(255, ls="--", color="#707980", lw=.85)
        ax.set(xscale="log", xlabel="Clean tokens before truncation", title=title)
        ax.grid(axis="y", color="#dce3e6")
    axes[0].set_ylabel("Cumulative proportion")
    axes[1].legend(loc="lower right", frameon=False)
    return out.save(fig, "length_distribution")


def _mean_sd_cv(cv, task, model):
    row = cv.loc[cv["task"].eq(task) & cv["model"].eq(model)].iloc[0]
    return 100 * row.macro_f1_mean, 100 * row.macro_f1_sample_sd


def article_rq1(main):
    rows = []
    for model in MODELS:
        row = {"Model": model}
        for task, label in TASK_LABELS.items():
            mean, sd = _mean_sd_cv(main["cv"], task, model)
            final = main["holdout"].loc[main["holdout"]["task"].eq(task) & main["holdout"]["model"].eq(model), "macro_f1"].item()
            row.update({f"{label} CV": f"{mean:.2f} ± {sd:.2f}", f"{label} fixed test": f"{100 * final:.2f}"})
        rows.append(row)
    return pd.DataFrame(rows)


def main_plot(out, main):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.6), layout="constrained")
    for ax, (task, title) in zip(axes, TASK_LABELS.items()):
        for i, model in enumerate(MODELS):
            mean, sd = _mean_sd_cv(main["cv"], task, model)
            fixed = main["holdout"].query("task == @task and model == @model")["macro_f1"].item() * 100
            ax.errorbar(mean, i + .11, xerr=sd, fmt="o", color=COLORS[model], capsize=3, lw=1.1,
                        label="CV mean ± sample SD" if not i else None)
            ax.scatter(fixed, i - .11, marker="D", s=20, facecolors="white", edgecolors=COLORS[model],
                       label="Fixed holdout" if not i else None, zorder=3)
        ax.set_yticks(range(len(MODELS)), MODELS)
        ax.invert_yaxis()
        ax.set(xlabel="Macro-F1 (%)", title=title)
        ax.grid(axis="x", color="#dce3e6")
    axes[0].legend(frameon=False, loc="lower right", fontsize=7.5)
    return out.save(fig, "main_macro_f1")


def article_rq2(result):
    values = result["cv"].pivot(index="percentile", columns="model", values="gain_pp_mean").drop(columns="E1")
    values.columns = [f"{model} - E1" for model in values]
    cutoffs = result["cohorts"].set_index("percentile")["cutoff"]
    return values.assign(**{"Words ≥": cutoffs}).reset_index()[["percentile", "Words ≥", "E2 - E1", "E3 - E1", "E4 - E1"]]


def long_plot(out, result):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.6), layout="constrained", sharey=True)
    cohorts = result["cohorts"].set_index("percentile")
    x = np.arange(len(cohorts))
    names = [f"{name}\n≥{row.cutoff}" for name, row in cohorts.iterrows()]
    for ax, (table, field, label) in zip(axes, ((result["cv"], "gain_pp_mean", "5-fold CV"),
                                              (result["holdout"], "gain_pp", "Fixed holdout"))):
        for model in MODELS[1:]:
            values = table.loc[table["model"].eq(model)].set_index("percentile").reindex(cohorts.index)
            error = values["gain_pp_sample_sd"] if field.endswith("_mean") else None
            ax.errorbar(x, values[field], yerr=error, marker="o", color=COLORS[model], lw=1.1, capsize=2, label=model)
        ax.axhline(0, color="#666", ls="--", lw=.8)
        ax.set_xticks(x, names)
        ax.set(xlabel="Development threshold (words)", title=label)
        ax.grid(axis="y", color="#dce3e6")
    axes[0].set_ylabel("Macro-F1 difference vs E1 (pp)")
    axes[1].legend(frameon=False, ncol=3, fontsize=7.5)
    return out.save(fig, "longtext_attention_gain")


def entropy_plot(out, attention):
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.32), layout="constrained", sharex=True, sharey=True)
    frame = attention["entropy"].loc[attention["entropy"]["head"].isin(("single", "mean", "uniform"))]
    for ax, (task, label) in zip(axes, TASK_LABELS.items()):
        for protocol, mark, shift in (("cv", "o", -.10), ("holdout", "D", .10)):
            values = frame.query("task == @task and protocol == @protocol").set_index("model").reindex(MODELS)
            ax.scatter(np.arange(4) + shift, values["mean"], marker=mark, label=protocol, s=26)
        ax.set(title=label, ylim=(0, 1.07))
        ax.grid(axis="y", color="#dce3e6")
    axes[0].legend(frameon=False, ncol=2, fontsize=7, loc="lower left")
    axes[1].set_xticks(range(4), MODELS)
    fig.supylabel("Mean normalized entropy")
    return out.save(fig, "attention_entropy")


def head_plot(out, attention):
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 5.0), layout="constrained")
    for ax, (task, protocol) in zip(axes.flat, ((task, p) for task in TASK_LABELS for p in ("cv", "holdout"))):
        table = attention["head_pairs"].query("task == @task and protocol == @protocol")
        values = np.eye(4)
        for row in table.itertuples():
            i, j = row.head_left - 1, row.head_right - 1
            values[i, j] = values[j, i] = row.cosine_similarity_mean
        image = ax.imshow(values, cmap="viridis", vmin=0, vmax=1)
        for i, j in np.ndindex(values.shape):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center",
                    color="black" if values[i, j] > 0.7 else "white")
        ax.set_xticks(range(4), range(1, 5))
        ax.set_yticks(range(4), range(1, 5))
        ax.set(title=f"{TASK_LABELS[task]} · {protocol}", xlabel="Head", ylabel="Head")
    fig.colorbar(image, ax=axes, shrink=.72, label="Mean cosine similarity")
    return out.save(fig, "e4_head_similarity")


def temperature_plot(out, attention, protocol="cv"):
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.95), layout="constrained", sharex=True)
    table = attention["temp_cv"] if protocol == "cv" else attention["temp_holdout"]
    field = "delta_vs_tau1_pp_mean" if protocol == "cv" else "delta_vs_tau1_pp"
    for ax, (task, title) in zip(axes, TASK_LABELS.items()):
        for model in MODELS[1:]:
            values = table.query("task == @task and model == @model").set_index("condition").reindex(TEMPS)
            ax.plot(range(7), values[field].iloc[:7], marker="o", color=COLORS[model], lw=1.1, ms=3, label=model)
            ax.scatter(7, values[field].iloc[-1], marker="x", color=COLORS[model], s=24)
        ax.set(title=title, ylabel="Macro-F1 Δ (pp)")
        ax.axhline(0, color="#757575", lw=.7)
        ax.axvline(6.5, color="#bbb", lw=.7)
        ax.grid(axis="y", color="#dce3e6")
    axes[0].legend(frameon=False, ncol=3, fontsize=7)
    axes[1].set_xticks(range(8), TEMPS, rotation=30)
    axes[1].set_xlabel("Temperature · baseline τ = 1.0")
    return out.save(fig, "temperature_sensitivity" if protocol == "cv" else "temperature_fixed_holdout")
