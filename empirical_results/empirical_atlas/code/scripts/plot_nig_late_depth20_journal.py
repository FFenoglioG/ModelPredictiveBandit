"""Draw the journal comparison from the verified NIG checkpoint audit."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "empirical_study/NIG/NIG_plan_h/results/nig_late_depth20/20261125"
DESTINATION = ROOT / "outputs/journal_empirical_figures"
ARM_COLORS = {1: "#196580", 2: "#a34d2c"}
RATIO_LABELS = ("Optimal arm noisier", "Equal variances", "Inferior arm noisier")
CHECKPOINT_STYLES = (("o", "#196580"), ("s", "#404040"))


def draw_switches(ax, summary):
    groups = list(summary.groupby("rho", sort=True))
    for y, (_, rows) in enumerate(groups):
        for offset, (row, (marker, color)) in enumerate(zip(rows.itertuples(), CHECKPOINT_STYLES)):
            position = y + (-0.14 if offset == 0 else 0.14)
            rate = row.same_state_action_changed_rate
            limits = (row.same_state_action_changed_lo, row.same_state_action_changed_hi)
            ax.errorbar(rate, position, xerr=[[rate - limits[0]], [limits[1] - rate]],
                        fmt=marker, color=color, markersize=4.6, capsize=2, lw=1,
                        label=f"{row.completed_pulls:,} pulls" if y == 0 else None)
            if row.same_state_action_changed:
                count = f"{row.same_state_action_changed}/{row.states:,}"
                ax.annotate(count, (limits[1], position), xytext=(4, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=7.5)
    ax.set(yticks=range(len(groups)), yticklabels=RATIO_LABELS, ylim=(2.55, -0.5),
           xlim=(-0.00042, 0.0168), xticks=[0, 0.005, 0.01, 0.015],
           xlabel="First-arm switch rate")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.set_title("A  First-arm switches", loc="left", fontsize=9.5, pad=26)
    switched = summary.same_state_action_changed.sum()
    toward_optimal = summary.changes_to_optimal.sum()
    ax.text(0, 1.045, f"{toward_optimal} of {switched} switches were to the optimal arm",
            transform=ax.transAxes, fontsize=7.7, va="bottom")
    ax.legend(loc="lower center", bbox_to_anchor=(0.49, -0.42),
              ncols=2, frameon=False, fontsize=7.5, columnspacing=0.9, handletextpad=0.2)


def draw_plans(ax, plans, example, tolerance):
    selected = {
        int(horizon): group.sort_values("stage").arm.to_numpy()
        for horizon, group in plans[plans.allocation.eq(1)].groupby("horizon")
    }
    longer = selected[20]
    other_first = np.flatnonzero(longer != longer[0])[0]
    alternate = np.r_[longer[other_first], longer[:other_first], longer[other_first + 1:]]
    np.testing.assert_array_equal(np.bincount(alternate), np.bincount(longer))
    np.testing.assert_allclose(example["first_dominance_value_N20_optimal"],
                               example["first_dominance_value_N20_inferior"], rtol=0, atol=tolerance)
    count_columns = (23.0, 27.8)
    for row, plan in enumerate((selected[2], longer, alternate)):
        positions = np.arange(1, len(plan) + 1)
        ax.barh(row, 0.83, left=positions - 0.415, height=0.44, color=[ARM_COLORS[arm] for arm in plan])
        ax.barh(row, 0.83, left=0.585, height=0.44, facecolor="none", edgecolor="#222222", linewidth=0.85)
        for arm, x in enumerate(count_columns, start=1):
            ax.text(x, row, str(np.count_nonzero(plan == arm)), color=ARM_COLORS[arm],
                    ha="center", va="center", fontsize=8.6)
    ax.axvline(20.75, color="#dddddd", linewidth=0.65)
    for arm, (x, label) in enumerate(zip(count_columns, ("Optimal", "Inferior")), start=1):
        ax.text(x, -0.57, label, color=ARM_COLORS[arm], ha="center", va="center", fontsize=6.9)
    ax.set(xlim=(0.45, 30.4), ylim=(2.55, -0.75), xticks=[1, 5, 10, 15, 20],
           yticks=[0, 1, 2], yticklabels=[r"$N=2$", r"$N=20$", r"$N=20$ reordered"],
           xlabel="Prediction stage")
    ax.set_title("B  Plans from one saved state", loc="left", fontsize=9.5, pad=26)
    ax.text(0, 1.045, rf"$\rho=1/9$ at {example['completed_pulls']:,} pulls",
            transform=ax.transAxes, fontsize=7.7, va="bottom")
    ax.spines["bottom"].set_bounds(0.5, 20.5)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(facecolor=ARM_COLORS[arm], label=label)
                       for arm, label in ((1, "Optimal arm"), (2, "Inferior arm"))],
              loc="lower center", bbox_to_anchor=(0.43, -0.42),
              ncols=2, frameon=False, fontsize=7.5, columnspacing=1, handlelength=1)


def main(source, destination):
    receipt = json.loads((source / "audit_receipt.json").read_text())
    assert receipt["status"] == "complete" and not receipt["smoke"]
    for name in ("summary.csv", "example_state.json", "example_plans.csv"):
        assert sha256((source / name).read_bytes()).hexdigest() == receipt["output_sha256"][name]
    summary = pd.read_csv(source / "summary.csv").sort_values(["rho", "completed_pulls"])
    example = json.loads((source / "example_state.json").read_text())
    plans = pd.read_csv(source / "example_plans.csv")

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8,
                         "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#777777", "axes.linewidth": 0.65})
    fig, axes = plt.subplots(1, 2, figsize=(7.65, 2.80), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.55], "wspace": 0.11})
    draw_switches(axes[0], summary)
    draw_plans(axes[1], plans, example, receipt["objective_tolerance"])
    destination.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(destination / f"nig_late_depth20_journal.{extension}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DESTINATION)
    args = parser.parse_args()
    main(args.source, args.output_dir)
