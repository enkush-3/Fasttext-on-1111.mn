"""Write separate Binary and Agency12 research figures with a headless backend."""

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np

def save_plots(output, task, lengths, tables, bounds, groups):
    output.mkdir(parents=True, exist_ok=True)
    title = "Binary" if task == "binary" else "Agency12"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, column, heading in zip(axes, ("original_tokens", "model_tokens"), ("Before truncation", "After truncation")):
        bins = np.linspace(0, max(frame[column].max() for frame in lengths.values()), 31)
        for label, frame in lengths.items():
            ax.hist(frame[column], bins=bins, weights=np.full(len(frame), 100 / len(frame)), histtype="step",
                    linewidth=1.6, label=label.replace("_", " ").capitalize())
        if column == "original_tokens":
            for cut in dict.fromkeys(bounds):
                ax.axvline(cut, color="0.6", linestyle=":", linewidth=1)
        ax.set(title=heading, xlabel="Whitespace tokens", ylabel="Texts per bin (%)")
        ax.legend(frameon=False)
    fig.suptitle(f"{title} · Text length")
    fig.savefig(output / "length_distribution.png", dpi=150)
    plt.close(fig)

    means = tables["model_summary"].query("task == @task")
    fixed = tables["final_holdout_summary"].query("task == @task")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
    for model in ("E1", "E2", "E3", "E4"):
        cv = means.loc[means["model"].eq(model)].set_index("length_group").reindex(groups)
        holdout = fixed.loc[fixed["model"].eq(model)].set_index("length_group").reindex(groups)
        axes[0].errorbar(groups, cv["macro_f1_mean"], yerr=cv["macro_f1_std"], marker="o", capsize=3, label=model)
        axes[1].plot(groups, holdout["macro_f1"], marker="o", label=model)
    axes[0].set(title="CV · Mean ± sample SD", ylabel="Macro-F1")
    axes[1].set_title("Final holdout")
    for ax in axes:
        ax.set_xlabel("Development length quartile")
        ax.legend(frameon=False)
    fig.suptitle(f"{title} · Macro-F1 by length")
    fig.savefig(output / "macro_f1_by_length.png", dpi=150)
    plt.close(fig)

    gains = tables["attention_gain_summary"].query("task == @task")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
    for model in ("E2", "E3", "E4"):
        for ax, level in zip(axes, ("fold", "final_holdout")):
            part = gains.loc[gains["model"].eq(model) & gains["level"].eq(level)].set_index("length_group").reindex(groups)
            ax.plot(groups, 100 * part["mean_macro_f1_gain"], marker="o", label=f"{model} − E1")
    axes[0].set(title="CV · Mean paired gain", ylabel="Macro-F1 difference (percentage points)")
    axes[1].set_title("Final holdout")
    for ax in axes:
        ax.axhline(0, linestyle=":", color="0.5", linewidth=1)
        ax.set_xlabel("Development length quartile")
        ax.legend(frameon=False)
    fig.suptitle(f"{title} · Attention gain by length")
    fig.savefig(output / "attention_gain_by_length.png", dpi=150)
    plt.close(fig)
