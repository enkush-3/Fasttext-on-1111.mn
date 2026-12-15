"""Plots contain aggregated measures, or anonymized token positions only."""

from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.attention_diagnostics.inputs import LENGTH_GROUPS
from src.utils.io import MODELS


def example_plots(directory, frame):
    for (task, protocol, model), group in frame.groupby(["task", "protocol", "model"], sort=True):
        # Correct examples on the first row, wrong examples on the second.
        fig, axes = plt.subplots(2, 3, figsize=(14, 5), layout="constrained")
        limit = float(group["weight"].max())
        image = None
        for row, col in product(range(2), range(3)):
            length, correct = LENGTH_GROUPS[col], row == 0
            part = group.loc[group["length_group"].eq(length) & group["correct"].eq(correct)]
            ax = axes[row, col]
            ax.set_title(f"{length} · {'correct' if correct else 'wrong'}")
            if part.empty:
                ax.text(0.5, 0.5, "No eligible example", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            weights = part.pivot(index="head", columns="position", values="weight")
            image = ax.imshow(weights, aspect="auto", interpolation="nearest", vmin=0, vmax=limit,
                              extent=(0.5, len(weights.columns) + 0.5, len(weights) + 0.5, 0.5))
            ax.set_yticks(weights.index)
            ax.set_ylabel("Head" if model == "E4" else "Attention")
            ax.set_xlabel("Token position")
        if image is not None:
            fig.colorbar(image, ax=axes, label="Weight")
        fig.suptitle(f"{task} · {protocol} · {model} · anonymized examples")
        fig.savefig(directory / f"{task}_{protocol}_{model.lower()}_examples.png", dpi=140)
        plt.close(fig)


def entropy_plots(directory, pooled):
    for (task, protocol), group in pooled.groupby(["task", "protocol"], sort=True):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for model in (m.upper() for m in MODELS):
            part = group.loc[group["model"].eq(model) & group["head"].isin(("uniform", "single", "mean"))]
            # The separate correctness dimension is retained in the CSVs.
            values = part.set_index("length_group").reindex(LENGTH_GROUPS)
            if not values.empty:
                ax.plot(LENGTH_GROUPS, values["entropy_mean"], marker="o", label=model)
        ax.set(ylim=(0, 1.02), ylabel="Mean normalized entropy", xlabel="Pre-truncation length group",
               title=f"{task} · {protocol}")
        ax.legend()
        fig.savefig(directory / f"{task}_{protocol}_entropy.png", dpi=140)
        plt.close(fig)


def diversity_plots(directory, pooled):
    for (task, protocol), group in pooled.groupby(["task", "protocol"], sort=True):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for ax, metric, title, diagonal, vmax in zip(
                axes, ("cosine_similarity_mean", "js_divergence_nats_mean"),
                ("Cosine similarity", "Jensen–Shannon divergence (nats)"), (1, 0), (1, np.log(2))):
            matrix = np.full((4, 4), np.nan)
            np.fill_diagonal(matrix, diagonal)
            for row in group.itertuples(index=False):
                i, j = row.head_left - 1, row.head_right - 1
                matrix[i, j] = matrix[j, i] = getattr(row, metric)
            image = ax.imshow(matrix, vmin=0, vmax=vmax, cmap="viridis")
            ax.set_xticks(range(4), range(1, 5))
            ax.set_yticks(range(4), range(1, 5))
            ax.set(xlabel="Head", ylabel="Head", title=title)
            for i, j in product(range(4), repeat=2):
                if np.isfinite(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                            color="black" if matrix[i, j] > vmax * 0.65 else "white")
            fig.colorbar(image, ax=ax, shrink=0.8)
        fig.suptitle(f"{task} · {protocol} · E4")
        fig.savefig(directory / f"{task}_{protocol}_head_pairs.png", dpi=140)
        plt.close(fig)
