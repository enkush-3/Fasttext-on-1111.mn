"""Comparison figures for the fixed-length exploratory analysis."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

COLORS = {"E1": "#303640", "E2": "#0072B2", "E3": "#D55E00", "E4": "#009E73"}


def _model_panels(stage, task, frames, bins, overlap):
    title = "Binary" if task == "binary" else "Agency12"
    full = frames["cv_summary"].query("task == @task and feedback_type == 'ALL'")
    fixed = frames["metrics"].query("task == @task and evaluation == 'final_holdout' and feedback_type == 'ALL'")
    groups = (*bins, overlap)
    x = np.arange(len(groups))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True, sharex=True)
    for row, block in enumerate((full, fixed)):
        for model, color in COLORS.items():
            part = block.loc[block["model"].eq(model)].set_index("length_group").reindex(groups)
            for col, key in enumerate(("macro_f1", "macro_f1_delta")):
                if col == 1 and model == "E1":
                    continue
                values = 100 * part[key].to_numpy()
                ax = axes[row, col]
                ax.plot(x[:-1], values[:-1], marker="o", color=color, label=model)
                ax.plot(x[-1:], values[-1:], marker="o", linestyle="none", markerfacecolor="white", color=color)
        unit = "CV fold mean" if row == 0 else "Final holdout"
        axes[row, 0].set_ylabel(f"{unit}\nMacro-F1 (%)")
        axes[row, 1].set_ylabel(f"{unit}\nChange vs E1 (pp)")
        axes[row, 1].axhline(0, color="#60656a", linewidth=0.9)
        for ax in axes[row]:
            ax.axvline(x[-1] - 0.5, color="#73777a", linestyle=":", linewidth=1)
            ax.grid(axis="y", alpha=0.18)
    for ax in axes[-1]:
        ax.set_xticks(x, [*bins, "45+*"])
        ax.set_xlabel("Cleaned words before truncation")
    axes[0, 0].legend(frameon=False, ncols=4)
    fig.suptitle(f"{title} · Fixed-length exploratory post-hoc analysis\n*45+ overlaps the three preceding bins")
    fig.savefig(stage / f"{task}_fixed_length.png", dpi=160)
    plt.close(fig)


def _binary_focus(stage, frames):
    focus = frames["binary_focus"].query("feedback_type == 'ALL' and evaluation != 'cv_fold'")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
    blocks = (("CV fold mean", "cv_fold_mean", None), ("OOF 42", "pooled_oof", 42),
              ("OOF 123", "pooled_oof", 123), ("OOF 2026", "pooled_oof", 2026),
              ("Final holdout", "final_holdout", None))
    for ax, group in zip(axes, ("31-44", "45+")):
        rows = focus.loc[focus["length_group"].eq(group)]
        for offset, (model, color) in enumerate(list(COLORS.items())[1:]):
            values = []
            for _, edition, seed in blocks:
                selected = rows.loc[rows["evaluation"].eq(edition) & rows["model"].eq(model)]
                if seed is not None:
                    selected = selected.loc[selected["seed"].eq(seed)]
                values.append(100 * selected["macro_f1_delta"].item())
            ax.scatter(np.arange(len(blocks)) + (offset - 1) * 0.13, values, color=color, label=model, zorder=3)
        ax.axhline(0, color="#626262", linewidth=1)
        ax.set_xticks(range(len(blocks)), [row[0] for row in blocks], rotation=20, ha="right")
        ax.set_title(f"{group} words" if group != "45+" else "45+ words (overlapping)")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Macro-F1 change vs E1 (percentage points)")
    axes[1].legend(frameon=False)
    fig.suptitle("Binary · Exploratory post-hoc focus")
    fig.savefig(stage / "binary_focus.png", dpi=160)
    plt.close(fig)


def save_figures(stage, frames, bins, overlap):
    for task in ("binary", "agency12"):
        _model_panels(stage, task, frames, bins, overlap)
    _binary_focus(stage, frames)
