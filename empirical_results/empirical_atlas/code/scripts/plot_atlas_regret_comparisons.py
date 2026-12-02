"""Render the atlas warm-up and environment comparisons from saved result tables."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/atlas_regret_comparisons"
MPB, TS = "#24699b", "#bf682d"


def plot_warmup(family, study):
    fig, ax = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
    runs = study["runs"]
    protocol = json.loads((ROOT / runs["controlled_sweeps"] / "protocol.json").read_text())
    data = pd.read_csv(ROOT / runs["main_sweep_figures"] / "analysis/warmup_decomposition.csv").sort_values("gap")
    warmup = protocol["policy_specs"][0]["G"]
    np.testing.assert_allclose(data.warmup_regret, warmup * data.gap)
    np.testing.assert_allclose(data.warmup_regret + data.mpb_post_warmup_mean, data.mpb_mean)
    x = np.arange(len(data))
    ax.bar(x, data.warmup_regret, width=.62, color=MPB)
    ax.bar(x, data.mpb_post_warmup_mean, bottom=data.warmup_regret, width=.62, color="#a5c8df")
    ax.plot(x, data.ts_mean, "D", ms=4.5, color=TS)
    ax.set_xticks(x, [f"{value:g}" for value in data.gap], rotation=45, ha="right")
    ax.set(xlabel="Mean gap Δ = θ₁ − θ₂", ylabel="Mean cumulative regret")
    ax.set_title(f"{family} · G = {warmup} pulls per arm", fontweight="bold", fontsize=11)
    ax.grid(axis="y", color="#dedede", linewidth=.6)
    fig.suptitle("Two-arm regret across the gap sweep\n"
                 "T = 20,000 · 2,048 paired replications per environment", fontsize=12)
    fig.legend(handles=[
        Patch(color=MPB, label="MPB during warm-up"),
        Patch(color="#a5c8df", label="MPB after warm-up"),
        Line2D([], [], marker="D", linestyle="", color=TS, ms=5, label="TS over all decisions"),
    ], loc="outside lower center", ncols=3)
    return fig


def strip_offsets(values):
    """Displace nearby dots vertically while retaining their measured horizontal positions."""
    offsets = []
    for i, value in enumerate(values):
        nearby = [offset for other, offset in zip(values[:i], offsets) if value - other < 38]
        candidates = [0, *(sign * step for step in range(1, len(nearby) + 1) for sign in (1, -1))]
        offsets.append(next(candidate for candidate in candidates if candidate not in nearby))
    return .10 * np.array(offsets)


def plot_environment_effects(study):
    path = ROOT / study["runs"]["extension"] / "analysis/environment_comparisons.csv"
    data = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    labels = []
    groups = [(10, "unrestricted", 24), (10, "restricted10", 10),
              (20, "unrestricted", 24), (20, "restricted20", 30)]
    for i, (arms, population, expected) in enumerate(groups):
        unrestricted = population == "unrestricted"
        policy = "MPB_selected" if unrestricted else "MPB"
        rows = data[(data.M == arms) & (data.study == population) & (data.policy == policy)]
        if len(rows) != expected or rows.environment.nunique() != expected or not rows.n.eq(1024).all():
            raise ValueError(f"Incomplete comparison for {arms} arms in {population}")
        values = np.sort(rows.mean_difference.to_numpy())
        ax.scatter(values, i + strip_offsets(values), c=np.where(values < 0, MPB, TS),
                   edgecolors="white", linewidths=.6, s=39, zorder=3)
        label = "Unrestricted" if unrestricted else "Noisier runners-up"
        labels.append(f"{arms} arms · {label}\n{sum(values < 0)} of {expected} favor MPB")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(groups) - .45, -.55)
    ax.axvline(0, color="#666666", lw=.9)
    ax.set_xlabel("Mean final regret difference (MPB − TS)")
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", color="#dedede", linewidth=.6)
    fig.suptitle("NIG regret differences by environment\n"
                 "T = 200,000 · 1,024 paired replications per environment", fontsize=12)
    return fig


def main():
    studies = json.loads((ROOT / "empirical_study/studies.json").read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "legend.frameon": False}):
        for filename, fig in [("bb_warmup_regret.png", plot_warmup("BB", studies["BB_2_arm"])),
                              ("nig_warmup_regret.png", plot_warmup("NIG", studies["NIG_2_arm"])),
                              ("nig_regret_by_environment.png", plot_environment_effects(studies["NIG_10_20"]))]:
            fig.savefig(OUTPUT / filename, dpi=190)
            plt.close(fig)


if __name__ == "__main__":
    main()
