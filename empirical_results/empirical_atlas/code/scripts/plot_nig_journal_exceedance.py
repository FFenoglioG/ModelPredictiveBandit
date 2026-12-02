"""Plot the journal's two NIG endpoint cases from verified saved outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT / "empirical_study/NIG/NIG_2_arm/results/nig_fixed_optimal_grid81"
    / "20261119_fixed_optimal_9x9_T20000_R2048/analysis/tail_histograms"
)
DESTINATION = ROOT / "outputs/journal_empirical_figures"
STYLES = (("MPB", "#176485", "-"), ("TS", "#a34824", "--"))


def plot_exceedance(source, destination):
    provenance = json.loads((source / "provenance.json").read_text())
    filenames = ("paired_seed_outcomes.csv.gz", "distribution_summary.csv")
    for name in filenames:
        actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if actual != provenance["artifact_sha256"][name]:
            raise ValueError(f"Saved outcome checksum mismatch for {name}")

    outcomes = pd.read_csv(source / filenames[0])
    summary = pd.read_csv(source / filenames[1])
    policies = (provenance["selected"]["name"], "TS")
    replications = provenance["replications_per_cell"]
    lower, upper = provenance["full_range"]
    gap = provenance["gap"]

    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 9,
        "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#777777", "axes.linewidth": 0.7,
    })
    fig = plt.figure(figsize=(7.4, 3.75))
    grid = fig.add_gridspec(2, 2, height_ratios=(3.2, 1), hspace=0.40, wspace=0.13)
    fig.subplots_adjust(left=0.107, right=0.966, top=0.81, bottom=0.075)
    first_ax = fig.add_subplot(grid[0, 0])
    axes = (first_ax, fig.add_subplot(grid[0, 1], sharex=first_ax, sharey=first_ax))

    for panel, (ax, rho, ratio, title) in enumerate(zip(
        axes, (1 / 9, 9), ("1/9", "9"), ("Optimal arm noisier", "Inferior arm noisier")
    )):
        cell = outcomes[np.isclose(outcomes["rho"], rho) & np.isclose(outcomes["gap"], gap)]
        cell_stats = summary[np.isclose(summary["rho"], rho)].set_index("policy")
        metrics = []
        for policy, (label, color, linestyle) in zip(policies, STYLES):
            runs = cell[cell["policy"].eq(policy)].sort_values("replication")
            np.testing.assert_array_equal(runs["replication"], np.arange(replications))
            regrets = np.sort(runs["regret"].to_numpy())
            failures = runs["late_optimal_fraction"].le(0.1)
            np.testing.assert_array_equal(failures, runs["late_failure"])
            median, q95 = np.quantile(regrets, [0.5, 0.95])
            np.testing.assert_allclose(
                [regrets.mean(), median, q95, failures.sum()],
                cell_stats.loc[policy, ["mean", "median", "q95", "late_failure_count"]].to_numpy(dtype=float),
                rtol=0, atol=1e-9,
            )
            if regrets[0] < lower or regrets[-1] > upper:
                raise ValueError(f"Regret outside the stated range for {policy} at rho={rho}")
            thresholds = np.unique(np.r_[lower, regrets])
            exceedances = replications - np.searchsorted(regrets, thresholds[:-1], side="right")
            ax.stairs(exceedances / replications, thresholds, baseline=None,
                      color=color, linestyle=linestyle, linewidth=1.55, label=label)
            metrics.append((f"{median:.2f}", f"{q95:.2f}", f"{failures.sum():,}"))

        ax.set_title(f"{chr(65 + panel)}  {title}  ($\\rho={ratio}$)", loc="left", fontsize=10)
        ax.set_yscale("log")
        ax.set(xlim=(lower, upper), ylim=(0.7 / replications, 1.12))
        ax.set_xticks(np.linspace(lower, upper, 6))
        ax.set_yticks([0.001, 0.01, 0.1, 1], ["0.1%", "1%", "10%", "100%"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="both", width=0.7, length=3, labelleft=panel == 0)
        ax.grid(axis="y", color="#d7d7d7", linewidth=0.55)
        if panel == 0:
            ax.set_ylabel("Exceedance probability  $P(R_T > r)$")

        stats_ax = fig.add_subplot(grid[1, panel])
        stats_ax.set_axis_off()
        columns = (0.39, 0.62, 0.86)
        for label, x in zip(("Median", "95th pct.", "Late failures"), columns):
            stats_ax.text(x, 0.94, label, ha="center", va="top", fontsize=8)
        stats_ax.axhline(0.68, xmin=0.025, xmax=0.98, color="#d7d7d7", linewidth=0.6)
        for (label, color, _), values, y in zip(STYLES, metrics, (0.47, 0.10)):
            stats_ax.text(0.03, y, label, color=color, va="center")
            for value, x in zip(values, columns):
                stats_ax.text(x, y, value, ha="center", va="center")

    fig.text(0.536, 0.238, "Final cumulative pseudo-regret threshold, $r$", ha="center")
    fig.legend(*first_ax.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.536, 0.94), frameon=False, ncol=2, handlelength=3)
    destination.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(destination / f"nig_regret_exceedance.{extension}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DESTINATION)
    args = parser.parse_args()
    plot_exceedance(args.source, args.output_dir)
