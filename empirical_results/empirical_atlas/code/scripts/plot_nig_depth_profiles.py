"""Plot mean and median regret by variance ratio for the NIG appendix."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/nig_depth10_grid81/20261109_paired_N10"
FIGURE = ROOT / "outputs/nig_planning_horizon_appendix/fig/nig_planning_depth_profiles.png"
HORIZONS = (2, 3, 5, 10)
COLORS = ("#535a65", "#24699b", "#be641e", "#087d6b")
MARKERS = ("D", "o", "s", "^")


def cell_bootstrap(final, draws, seed):
    rng = np.random.default_rng(seed)
    replications = final.shape[1]
    means = np.empty((len(final), draws, final.shape[2]))
    medians = np.empty_like(means)
    for env, cell in enumerate(final):
        # One set of replication indices for all policies in this environment.
        indices = rng.integers(replications, size=(draws, replications))
        sample = cell.T[:, indices]
        means[env] = sample.mean(axis=-1).T
        medians[env] = np.median(sample, axis=-1, overwrite_input=True).T
    return means, medians


def plot_profile(ax, rho, levels, labels, effects, bootstrap, baseline):
    masks = [rho == level for level in levels]
    np.testing.assert_array_equal([mask.sum() for mask in masks], np.full(len(levels), 9))
    for col, (horizon, color, marker) in enumerate(zip(HORIZONS, COLORS, MARKERS, strict=True)):
        if col == baseline:
            continue
        estimate = [(effects[mask, col] - effects[mask, baseline]).mean() for mask in masks]
        lo, hi = np.array([
            np.quantile((bootstrap[mask, :, col] - bootstrap[mask, :, baseline]).mean(axis=0),
                        [.025, .975])
            for mask in masks
        ]).T
        ax.fill_between(levels, lo, hi, color=color, alpha=.14, linewidth=0)
        ax.plot(levels, estimate, color=color, marker=marker, linewidth=1.8,
                markersize=4.4, label=rf"$N={horizon}$")
    ax.set_xscale("log")
    ax.set_xticks(levels, labels)
    ax.minorticks_off()
    ax.axhline(0, color="#7b8288", linewidth=.85, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    protocol = json.loads((STUDY / "protocol.json").read_text())
    with np.load(STUDY / "analysis/regret_checkpoints.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["policies"], ["MPB_N2", "MPB_N3", "MPB_N5", "MPB_N10", "TS"])
        np.testing.assert_equal(data["checkpoints"][-1], protocol["T"])
        final = data["regret"][:, :, :, -1]
        rho = data["rho"]
    draws = protocol["inference"]["bootstrap_draws"]
    seed = protocol["inference"]["bootstrap_seed"]
    effects = final.mean(axis=1), np.median(final, axis=1)
    bootstrap = cell_bootstrap(final, draws, seed)

    plt.rcParams.update({"font.size": 10, "axes.labelcolor": "#24303b", "text.color": "#24303b",
                         "xtick.color": "#24303b", "ytick.color": "#24303b", "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.5), layout="constrained")
    ratios = np.unique(rho)
    tick_labels = ["1/9", "0.192", "1/3", "0.577", "1", "1.73", "3", "5.20", "9"]
    rows = [(ratios, tick_labels, 4, "TS"),
            (ratios[ratios > 1], tick_labels[-4:], 0, r"$N=2$ ($\rho>1$)")]
    for row, (levels, labels, baseline, comparison) in enumerate(rows):
        for col, ax in enumerate(axes[row]):
            plot_profile(ax, rho, levels, labels, effects[col], bootstrap[col], baseline)
            ax.set_xlabel(r"Variance ratio $\rho=\sigma_2^2/\sigma_1^2$")
            ax.set_ylabel("Mean regret difference" if col == 0 else "Average cell-median difference")
            metric = "Mean regret" if col == 0 else "Median regret"
            ax.set_title(f"{metric} vs. {comparison}", fontweight="bold")
            ax.tick_params(axis="x", labelsize=9)
            if row == 0:
                ax.axvline(1, color="#a0a6ab", linewidth=.8, zorder=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(HORIZONS), frameon=False,
               title=rf"NIG planning horizons at $T={protocol['T']:,}$",
               title_fontsize=13)
    fig.savefig(FIGURE, dpi=360)
    plt.close(fig)


if __name__ == "__main__":
    main()
