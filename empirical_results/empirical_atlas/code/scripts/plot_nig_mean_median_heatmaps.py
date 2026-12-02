"""Render the two-arm NIG regret maps from the saved paired evaluation."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT / "empirical_study/NIG/NIG_2_arm/results/nig_fixed_optimal_grid81"
    / "20261119_fixed_optimal_9x9_T20000_R2048"
)
DESTINATION = ROOT / "outputs/journal_empirical_figures"
METRICS = ("mean_difference", "marginal_median_difference")


def plot_heatmaps(source, destination):
    protocol = json.loads((source / "protocol.json").read_text())
    selected = json.loads((source / "selection.json").read_text())["selected"]
    horizon = protocol["T"]
    replications = protocol["evaluation"]["replications"]
    gaps = protocol["grid"]["gaps"]
    ratios = protocol["grid"]["variance_ratios"]
    environments = pd.DataFrame(protocol["environments"]).set_index("id")
    cells = pd.read_csv(source / "analysis/map_cells.csv").set_index("environment")

    with np.load(source / "analysis/regret_samples.npz", allow_pickle=False) as samples:
        ids = samples["environment_ids"].tolist()
        policies = samples["policies"].tolist()
        time_index = samples["times"].tolist().index(horizon)
        final = samples["regret"][:, :, :, time_index]

    np.testing.assert_array_equal(ids, protocol["evaluation_ids"])
    np.testing.assert_array_equal(final.shape[:2], [len(ratios) * len(gaps), replications])
    mpb = final[:, :, policies.index(selected["name"])]
    ts = final[:, :, policies.index("TS")]
    effects = np.column_stack((
        (mpb - ts).mean(axis=1),
        np.median(mpb, axis=1) - np.median(ts, axis=1),
    ))
    np.testing.assert_allclose(effects, cells.loc[ids, list(METRICS)], rtol=0, atol=1e-10)

    grid = environments.loc[ids, ["rho", "gap"]].assign(**dict(zip(METRICS, effects.T)))
    matrices = [
        grid.pivot(index="rho", columns="gap", values=metric)
        .reindex(index=ratios, columns=gaps).to_numpy()
        for metric in METRICS
    ]
    if not np.isfinite(matrices).all():
        raise ValueError("The saved evaluation does not cover the full NIG grid.")

    limit = float(np.abs(matrices).max())
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.6), layout="constrained")
        titles = ("Mean final regret difference", "Median final regret difference")
        x_edges = np.arange(len(gaps) + 1) - 0.5
        y_edges = np.arange(len(ratios) + 1) - 0.5
        for ax, matrix, title in zip(axes, matrices, titles):
            mesh = ax.pcolormesh(
                x_edges, y_edges, matrix, cmap="RdBu_r", norm=norm,
                edgecolors="face", linewidth=0.4,
            )
            ax.set_xticks(range(len(gaps)), [f"{gap:g}" for gap in gaps], fontsize=8)
            ax.set_yticks(range(len(ratios)), [f"{ratio:.3g}" for ratio in ratios])
            ax.set_xlabel("Mean gap Δ")
            ax.set_ylabel(r"Variance ratio $\rho = \sigma_2^2 / \sigma_1^2$")
            ax.set_title(title, fontweight="bold")
        fig.colorbar(mesh, ax=axes, label="MPB − TS cumulative pseudo-regret", shrink=0.85)
        fig.suptitle(
            rf"NIG with fixed optimal-arm variance ($\sigma_1^2 = 1$), N = {protocol['N']}, T = {horizon:,}"
            f"\n{replications:,} paired replications per cell",
            fontsize=11,
        )
        destination.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            fig.savefig(destination / f"nig_mean_median_heatmaps.{extension}", dpi=220)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DESTINATION)
    args = parser.parse_args()
    plot_heatmaps(args.source, args.output_dir)
