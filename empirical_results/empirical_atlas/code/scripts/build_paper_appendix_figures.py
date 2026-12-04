"""Build the paper's appendix figures from retained analysis artifacts."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
import numpy as np
import pandas as pd
from scipy.stats import norm, t

from write_nig_combined_subsection import load_cases

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BB = RESULTS / "bb_bad_prior_pilot/20261116_G10_T20000_R128"
DEPTH3 = RESULTS / "nig_depth3_grid81/20261109_paired_N3"
DEPTH = RESULTS / "nig_depth10_grid81/20261109_paired_N10"
DEPTH_EFFECTS = (
    ROOT / "empirical_study/NIG/NIG_plan_h/results/nig_equal_variance_extension/20261117"
    / "environment_depth_effects.csv"
)
DEPTH_REGIME_LABELS = ("Optimal arm noisier", "Equal variances", "Inferior arm noisier")
MULTIARM = (
    RESULTS / "nig_quieter_optimum/20261106_M10_E10_R256_T200000_G20_c1p0_quieter_optimum",
    RESULTS / "nig_quieter_optimum_20arms_confirmation/20261109_M20_E30_R256_T200000",
)
BLUE, GREEN, VERMILION = "#0072B2", "#00836C", "#D55E00"
INK, GRAY, GRID = "#20252B", "#69727B", "#DDE2E7"
PRIOR_POLICIES = ("Bound-selected MPB", "Calibrated MPB", "TS")
PRIOR_STYLES = dict(zip(PRIOR_POLICIES, ((BLUE, "o"), (GREEN, "s"), (VERMILION, "^"))))
PRIOR_OFFSETS = (-0.19, 0, 0.19)
DEPTH_POLICIES = ("MPB_N2", "MPB_N3", "MPB_N5", "MPB_N10", "TS")
DEPTH_STYLES = {"$N=3$": (GRAY, "o"), "$N=5$": (BLUE, "s"), "$N=10$": ("#183D62", "D")}
REGIONS = ("ρ < 1", "ρ = 1", "ρ > 1")


def canvas(height, **kwargs):
    return plt.subplots(figsize=(6.5, height / 72), **kwargs)


def tone(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, lw=0.5)


def legend_items(styles):
    return [
        Line2D([], [], color=color, marker=marker, ls="none", ms=3.6, label=label)
        for label, (color, marker) in styles.items()
    ]


def errorbars(ax, positions, frame, columns, style, horizontal=False, scale=1):
    estimate, lower, upper = scale * frame.loc[:, list(columns)].to_numpy(dtype=float).T
    err = [np.maximum(0, estimate - lower), np.maximum(0, upper - estimate)]
    color, marker = style
    points = (estimate, positions) if horizontal else (positions, estimate)
    orientation = {"xerr" if horizontal else "yerr": err}
    ax.errorbar(
        *points, **orientation, fmt=marker, color=color, ms=3.5, capsize=1.65,
        elinewidth=0.8, capthick=0.75, zorder=3,
    )


def bb_data(*, include_samples=False):
    protocol = json.loads((BB / "protocol.json").read_text())
    summary = pd.read_csv(BB / "analysis/policy_summary.csv").set_index(["environment", "policy"])
    patterns = ("correct", "underestimate_best", "overestimate_inferior", "both_wrong")
    roles = dict(zip(("MPB_bound", "MPB_calibrated", "TS"), PRIOR_POLICIES, strict=True))
    rows = []
    with np.load(BB / "analysis/endpoints.npz", allow_pickle=False) as endpoints:
        for index, environment in enumerate(protocol["environments"]):
            pattern = environment["pattern"]
            condition = "ABCD"[patterns.index(pattern)]
            for policy_index, (policy, role) in enumerate(roles.items()):
                row = summary.loc[(environment["id"], policy)]
                regret = endpoints["final_regret"][index, :, policy_index]
                failures = endpoints["late_failure"][index, :, policy_index]
                n = len(regret)
                assert n == row.n == 128
                half = t.ppf(0.975, n - 1) * regret.std(ddof=1) / np.sqrt(n)
                np.testing.assert_allclose(
                    [row["mean"], row.ci_low, row.ci_high],
                    regret.mean() + np.array([0, -half, half]),
                )
                z = norm.ppf(0.975)
                rate = failures.mean()
                denominator = 1 + z**2 / n
                mid = (rate + z**2 / (2 * n)) / denominator
                radius = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denominator
                np.testing.assert_allclose(
                    [row.failures, row.failure_rate, row.failure_low, row.failure_high],
                    [failures.sum(), rate, max(0, mid - radius), min(1, mid + radius)],
                    atol=1e-14,
                )
                record = dict(row, case=condition, plot_label=role)
                if include_samples:
                    record["regret_samples"] = regret
                rows.append(record)
    assert len(rows) == len(summary) == 36
    return pd.DataFrame(rows)


REGRET = ("mean", "ci_low", "ci_high")
FAILURE = ("failure_rate", "failure_low", "failure_high")


def prior_panel(ax, data, cases, failure=False):
    tone(ax)
    ax.set(xlim=(-0.48, len(cases) - 0.52), xticks=np.arange(len(cases)), xticklabels=list(cases))
    if failure:
        ax.set(ylim=(-6, 108), yticks=[0, 25, 50, 75, 100])
    else:
        ax.set(ylim=(-108, 2150), yticks=[0, 500, 1000, 1500, 2000])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for offset, policy in zip(PRIOR_OFFSETS, PRIOR_POLICIES, strict=True):
        rows = data[data.plot_label == policy].set_index("case").loc[list(cases)]
        errorbars(
            ax, np.arange(len(cases)) + offset, rows, FAILURE if failure else REGRET,
            PRIOR_STYLES[policy], scale=100 if failure else 1,
        )


def prior_legend(fig):
    fig.legend(
        handles=legend_items(PRIOR_STYLES), loc="upper center", bbox_to_anchor=(0.53, 1.0),
        ncols=3, handletextpad=0.35, columnspacing=1.65,
    )


def prior_box_panel(ax, data, cases):
    tone(ax)
    ax.set_yscale("asinh", linear_width=50)
    ax.set(
        xlim=(-0.48, len(cases) - 0.52), xticks=np.arange(len(cases)), xticklabels=list(cases),
        ylim=(-12, 2350), yticks=[0, 50, 200, 600, 2000],
    )
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_minor_locator(NullLocator())
    indexed = data.set_index(["case", "plot_label"], verify_integrity=True)
    for center, case in enumerate(cases):
        for offset, policy in zip(PRIOR_OFFSETS, PRIOR_POLICIES, strict=True):
            values = indexed.at[(case, policy), "regret_samples"]
            color, marker = PRIOR_STYLES[policy]
            x = center + offset
            ax.boxplot(
                values, positions=[x], widths=0.136, manage_ticks=False,
                patch_artist=True, showfliers=False, zorder=3,
                boxprops={"facecolor": to_rgba(color, 0.15), "edgecolor": color, "linewidth": 0.65},
                medianprops={"color": color, "linewidth": 1.05},
                whiskerprops={"color": color, "linewidth": 0.65},
                capprops={"color": color, "linewidth": 0.65},
            )
            # Match strip jitter within a condition across policies that share replication IDs.
            jitter = np.random.default_rng(901 + center).uniform(-0.06, 0.06, len(values))
            ax.scatter(x + jitter, values, color=color, marker=marker, s=2.6, linewidths=0,
                       alpha=0.32 if len(values) == 128 else 0.13, zorder=2)


def plot_bb(*, box_strip=False):
    data = bb_data(include_samples=box_strip)
    fig, axes = canvas(225 if box_strip else 195, nrows=2, ncols=3, sharex="col", sharey="row")
    fig.subplots_adjust(left=0.126 if box_strip else 0.112, right=0.99, bottom=0.176,
                        top=0.77, hspace=0.25, wspace=0.15)
    for col, mass in enumerate((2, 10, 100)):
        subset = data[data.strength == mass]
        axes[0, col].set_title(rf"$p_1=p_2={mass}$", pad=4)
        regret_panel = prior_box_panel if box_strip else prior_panel
        regret_panel(axes[0, col], subset, "ABCD")
        prior_panel(axes[1, col], subset, "ABCD", failure=True)
        for ax in axes[:, col]:
            ax.tick_params(axis="y", left=col == 0, labelleft=col == 0)
    axes[0, 0].set_ylabel("Final pseudo-regret\n(asinh scale)" if box_strip else "Mean pseudo-regret",
                          labelpad=4, fontsize=8.5)
    axes[1, 0].set_ylabel("Late failure (%)", labelpad=4, fontsize=8.5)
    fig.supxlabel("Prior-mean condition", x=0.55, y=0.036)
    prior_legend(fig)
    return fig


def plot_nig_prior(*, box_strip=False):
    data, _, _ = load_cases(include_samples=box_strip)
    fig, axes = canvas(174, ncols=2)
    fig.subplots_adjust(left=0.102, right=0.985, bottom=0.20, top=0.77, wspace=0.27)
    regret_panel = prior_box_panel if box_strip else prior_panel
    regret_panel(axes[0], data, "ABC")
    prior_panel(axes[1], data, "ABC", failure=True)
    regret_title = "Final pseudo-regret (asinh scale)" if box_strip else "Mean pseudo-regret"
    axes[0].set_title(f"(a)  {regret_title}", loc="left", pad=4)
    axes[1].set_title("(b)  Late-failure rate (%)", loc="left", pad=4)
    fig.supxlabel("Prior condition", x=0.54, y=0.046)
    prior_legend(fig)
    return fig


def study_curves():
    for index, study in enumerate(MULTIARM):
        protocol = json.loads((study / "protocol.json").read_text())
        summary = "interpretation.json" if index == 0 else "completion.json"
        result = json.loads((study / "analysis" / summary).read_text())
        n = len(protocol["environments"])
        assert n == (10, 30)[index]
        assert protocol["T"] == 200_000 and protocol["evaluation"]["replications"] == 256
        mpb = next(p for p in protocol["policies"] if p["name"] == "MPB")
        assert (mpb["c"], mpb["sigma_floor"], protocol["G"]) == (1.0, 0.625, 20)
        if index == 0:
            source = pd.read_csv(study / "analysis/curves.csv.gz")
            paired = source.pivot(index="t", columns=["policy", "environment"], values="mean")
            values = np.stack([paired.MPB, paired.TS, paired.MPB - paired.TS], axis=2)
            mean = values.mean(axis=1)
            half = t.ppf(0.975, n - 1) * values.std(axis=1, ddof=1) / np.sqrt(n)
            time = paired.index.to_numpy()
            endpoint = result["policy_ensemble_means"]
            interval = result["environment_t_95_ci"]
        else:
            source = pd.read_csv(study / "analysis/curves.csv")
            mean = source[["mpb", "ts", "difference"]].to_numpy()
            half = source[["mpb_half_width", "ts_half_width", "difference_half_width"]].to_numpy()
            time = source.decisions.to_numpy()
            endpoint = result["expected_cumulative_regret"]
            interval = result["environment_t_95_ci"]
        np.testing.assert_allclose(mean[-1, :2], [endpoint["MPB"], endpoint["TS"]])
        np.testing.assert_allclose(mean[-1, 2] + np.array([-1, 1]) * half[-1, 2], interval)
        np.testing.assert_allclose(mean[:, 0] - mean[:, 1], mean[:, 2], atol=1e-11)
        assert time[0] == 0 and time[-1] == 200_000 and np.all(np.diff(time) > 0)
        yield n, time, mean, half


def plot_multiarm():
    fig, axes = canvas(230, nrows=2, ncols=2, sharex=True, sharey="row")
    fig.subplots_adjust(left=0.135, right=0.978, bottom=0.146, top=0.79, hspace=0.19, wspace=0.16)
    styles = ((BLUE, "-"), (VERMILION, (0, (4, 2))), (BLUE, "-"))
    for col, (environments, time, mean, half) in enumerate(study_curves()):
        top, diff = axes[:, col]
        top.set_title(f"({'ab'[col]})  {(10, 20)[col]} arms · {environments} environments", loc="left", pad=5)
        diff.axhline(0, color=GRAY, lw=0.75, zorder=1)
        for index, (color, linestyle) in enumerate(styles):
            ax = top if index < 2 else diff
            center = mean[:, index]
            ax.fill_between(time, center - half[:, index], center + half[:, index],
                            color=color, alpha=0.14, lw=0)
            ax.plot(time, center, color=color, linestyle=linestyle, lw=1.45)
        for ax in (top, diff):
            tone(ax)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.set_xlim(0, 200_000)
        top.set(ylim=(0, 1480), yticks=[0, 400, 800, 1200])
        diff.set(ylim=(-330, 126), yticks=[-300, -200, -100, 0, 100])
        diff.set_xticks(np.arange(0, 200_001, 50_000), ["0", "50k", "100k", "150k", "200k"])
    axes[0, 0].set_ylabel("Mean cumulative\npseudo-regret")
    axes[1, 0].set_ylabel("MPB − TS\npseudo-regret")
    fig.supxlabel("Completed decisions", x=0.55, y=0.027)
    fig.legend(
        handles=[Line2D([], [], color=c, ls=s, lw=1.45, label=name)
                 for name, (c, s) in zip(("MPB", "TS"), styles[:2], strict=True)],
        loc="upper center", bbox_to_anchor=(0.55, 1), ncols=2, handlelength=2.5,
    )
    return fig


def depth_data():
    protocol = json.loads((DEPTH / "protocol.json").read_text())
    with np.load(DEPTH / "analysis/regret_checkpoints.npz", allow_pickle=False) as data:
        assert tuple(data["policies"]) == DEPTH_POLICIES
        assert data["checkpoints"][-1] == protocol["T"] == 20_000
        difference = data["regret"][:, :, 1:4, -1] - data["regret"][:, :, :1, -1]
        rho = data["rho"]
        environments = data["environments"]
    cells, replications, horizons = difference.shape
    assert (cells, replications, horizons) == (81, 1024, 3)
    draws = protocol["inference"]["bootstrap_draws"]
    rng = np.random.default_rng(protocol["inference"]["bootstrap_seed"])
    probabilities = np.full(replications, 1 / replications)
    # Reuse a single within-environment resample across all paired horizons.
    bootstrap = np.stack([
        rng.multinomial(replications, probabilities, size=draws) @ cell / replications
        for cell in difference
    ])
    ratio_rows = []
    for ratio in np.unique(rho):
        subset = rho == ratio
        assert subset.sum() == 9
        means = difference[subset].mean(axis=(0, 1))
        lows, highs = np.quantile(bootstrap[subset].mean(axis=0), (0.025, 0.975), axis=0)
        for horizon, mean, low, high in zip((3, 5, 10), means, lows, highs, strict=True):
            ratio_rows.append(dict(rho=ratio, horizon=horizon, mean=mean, ci_low=low, ci_high=high))

    audit = pd.read_csv(DEPTH / "analysis/first_switch_episodes.csv.gz")
    saved = audit.set_index(["environment", "replication"]).difference
    keys = pd.MultiIndex.from_product([environments, np.arange(replications)])
    assert saved.index.is_unique and len(saved) == len(keys)
    np.testing.assert_allclose(saved.loc[keys], difference[:, :, -1].ravel(), atol=1e-12)
    new_arm = audit["switch"].eq(True) & audit.new_first_arm.eq(True)  # Missing for no switch.
    optimal = new_arm & audit.deeper_pulls_optimal.eq(True)
    inferior_leader = new_arm & audit.deeper_pulls_optimal.eq(False) & audit.wrong_at_switch.eq(True)
    groups = (optimal, inferior_leader, ~(optimal | inferior_leader))
    rows = []
    comparisons = pd.read_csv(DEPTH / "analysis/region_comparisons.csv").set_index(
        ["region", "policy", "comparator"]
    )
    audit_masks = (audit.rho < 1, audit.rho == 1, audit.rho > 1)
    grid_masks = (rho < 1, rho == 1, rho > 1)
    for label, mask, grid_mask in zip(REGIONS, audit_masks, grid_masks, strict=True):
        totals = [audit.loc[mask & group, "difference"].sum() / mask.sum() for group in groups]
        row = comparisons.loc[(label.replace("ρ", "rho").replace(" ", ""), "MPB_N10", "MPB_N2")]
        np.testing.assert_allclose(np.sum(totals), row.mean_difference)
        np.testing.assert_allclose(
            np.quantile(bootstrap[grid_mask, :, -1].mean(axis=0), [0.025, 0.975]),
            [row.ci_low, row.ci_high],
        )
        rows.append(totals)
    return pd.DataFrame(ratio_rows), np.array(rows)


def plot_depth():
    data, contributions = depth_data()
    fig, (left, right) = canvas(258, ncols=2, gridspec_kw={"width_ratios": [1.04, 1]})
    fig.subplots_adjust(left=0.104, right=0.987, bottom=0.168, top=0.75, wspace=0.34)
    for (_, rows), (offset, style) in zip(
        data.groupby("horizon"), zip((-0.24, 0, 0.24), DEPTH_STYLES.values()), strict=True
    ):
        errorbars(left, np.arange(9) + offset, rows, REGRET, style, horizontal=True)
    left.set(
        ylim=(-0.55, 8.55), yticks=np.arange(9),
        yticklabels=["1/9", "0.192", "1/3", "0.577", "1", "1.73", "3", "5.20", "9"],
        ylabel=r"Variance ratio $\rho$", xlabel=r"Mean $R_T(N)-R_T(2)$",
    )
    for y in (3.5, 4.5):
        left.axhline(y, color=GRID, lw=0.65)
    left.set_title("(a)  Effect of increasing the horizon", loc="left", pad=7)
    left.legend(
        handles=legend_items(DEPTH_STYLES), loc="lower left", bbox_to_anchor=(-0.025, 1.154),
        ncols=3, handletextpad=0.15, columnspacing=0.7, borderaxespad=0,
    )

    switch_styles = {
        "Optimal arm": (BLUE, "o"), "Inferior posterior leader": (VERMILION, "^"),
        "Other pairs": (GRAY, "s"),
    }
    for series, (offset, (color, marker)) in enumerate(
        zip((-0.23, 0, 0.23), switch_styles.values(), strict=True)
    ):
        y = np.arange(3) + offset
        value = contributions[:, series]
        right.hlines(y, np.minimum(0, value), np.maximum(0, value), color=color, lw=1.25, zorder=2)
        right.plot(value, y, color=color, marker=marker, ms=3.6, ls="none", zorder=3)
    right.set(ylim=(-0.55, 2.55), yticks=np.arange(3), yticklabels=REGIONS,
              xlabel=r"Contribution to mean $R_T(10)-R_T(2)$")
    right.set_title("(b)  First differing action", loc="left", pad=7)
    right.legend(
        handles=legend_items(switch_styles), loc="lower left", bbox_to_anchor=(-0.03, 1.154),
        ncols=2, handletextpad=0.15, columnspacing=0.57, borderaxespad=0,
    )
    for ax in (left, right):
        tone(ax, "x")
        ax.set_xticks([-0.5, 0, 0.5, 1, 1.5, 2, 2.5])
        ax.set_xlim(min(-0.6, data.ci_low.min() - 0.07), max(2.5, data.ci_high.max() + 0.07))
        ax.axvline(0, color=GRAY, lw=0.75, zorder=1)
    return fig


def plot_depth_regimes():
    studies = (DEPTH3, DEPTH)
    saved = pd.concat([
        pd.read_csv(study / "analysis/region_comparisons.csv") for study in studies
    ]).set_index(["policy", "comparator", "region"])
    regions = ["rho<1", "rho=1", "rho>1"]
    labels = [
        "$\\rho < 1$\nOptimal arm noisier",
        "$\\rho = 1$\nEqual variances",
        "$\\rho > 1$\nInferior arm noisier",
    ]
    with np.load(DEPTH / "analysis/regret_checkpoints.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["policies"], DEPTH_POLICIES)
        assert data["checkpoints"][-1] == 20_000
        final = data["regret"][:, :, :, -1]
        rho = data["rho"]
    masks = (rho < 1, rho == 1, rho > 1)
    assert final.shape == (81, 1024, 5)

    fig, ax = canvas(202)
    fig.subplots_adjust(left=0.195, right=0.988, bottom=0.205, top=0.815)
    for policy_index, (offset, style) in enumerate(
        zip((-0.22, 0, 0.22), DEPTH_STYLES.values(), strict=True), start=1
    ):
        policy = DEPTH_POLICIES[policy_index]
        rows = saved.loc[[(policy, "MPB_N2", region) for region in regions]]
        np.testing.assert_array_equal(rows.cells, [36, 9, 36])
        difference = final[:, :, policy_index] - final[:, :, 0]
        np.testing.assert_allclose(rows.mean_difference, [difference[mask].mean() for mask in masks])
        assert ((rows.ci_low <= rows.mean_difference) & (rows.mean_difference <= rows.ci_high)).all()
        errorbars(
            ax, np.arange(3) + offset, rows, ("mean_difference", "ci_low", "ci_high"),
            style, horizontal=True,
        )

    tone(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.axvline(0, color=GRAY, lw=0.9, zorder=1)
    for y in (0.5, 1.5):
        ax.axhline(y, color=GRID, lw=0.65)
    ax.set(
        xlim=(-0.4, 1.74), xticks=np.arange(-0.25, 1.51, 0.25),
        ylim=(2.53, -0.53), yticks=np.arange(3), yticklabels=labels,
        xlabel=r"Mean difference in final pseudo-regret, $R_T(N)-R_T(2)$",
    )
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:g}".replace("-", "−"))
    fig.legend(
        handles=legend_items(DEPTH_STYLES), loc="upper center", bbox_to_anchor=(0.59, 0.986),
        ncols=3, handletextpad=0.35, columnspacing=1.75,
    )
    return fig


def plot_depth_boxes(data=None):
    if data is None:
        data = pd.read_csv(DEPTH_EFFECTS)
    sizes = data.groupby(["regime", "N"]).size()
    np.testing.assert_array_equal(sizes.to_numpy(), np.full(9, 36))
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.65,
        "legend.frameon": False, "pdf.fonttype": 42,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    })
    fig, ax = plt.subplots(figsize=(6.5, 3.28))
    fig.subplots_adjust(left=0.14, right=0.982, bottom=0.185, top=0.845)
    groups = data.groupby(["regime", "N"])
    for center, regime in enumerate(DEPTH_REGIME_LABELS):
        for N, offset, (color, marker) in zip(
            (3, 5, 10), (-0.235, 0, 0.235), DEPTH_STYLES.values(), strict=True
        ):
            values = groups.get_group((regime, N)).sort_values("environment").mean_paired_regret_difference
            x = center + offset
            ax.boxplot(
                values, positions=[x], widths=0.154, manage_ticks=False, patch_artist=True, showfliers=False,
                boxprops={"facecolor": to_rgba(color, 0.16), "edgecolor": color, "linewidth": 0.8},
                medianprops={"color": color, "linewidth": 1.25},
                whiskerprops={"color": color, "linewidth": 0.7},
                capprops={"color": color, "linewidth": 0.7},
            )
            jitter = np.random.default_rng(617 + center).uniform(-0.066, 0.066, len(values))
            ax.scatter(x + jitter, values, c=color, marker=marker, s=7.5, alpha=0.47, linewidths=0, zorder=3)
    ax.set_yscale("asinh", linear_width=0.4)
    extent = np.arcsinh(data.mean_paired_regret_difference / 0.4)
    ax.set_ylim(0.4 * np.sinh(extent.min() - 0.19), 0.4 * np.sinh(extent.max() + 0.14))
    ax.yaxis.set_major_locator(FixedLocator([-1, -0.5, 0, 0.5, 1, 2, 4, 8]))
    ax.yaxis.set_major_formatter(lambda t, _: f"{t:g}".replace("-", "−"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set(
        xlim=(-0.46, 2.46), xticks=[0, 1, 2],
        xticklabels=[f"$\\rho {s} 1$\n{r}" for s, r in zip("<=>", DEPTH_REGIME_LABELS, strict=True)],
        ylabel=r"Difference in final pseudo-regret, $R_T(N)-R_T(2)$" + "\n(asinh scale)",
    )
    ax.tick_params(axis="x", length=0, pad=6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    ax.axhline(0, color=GRAY, linewidth=0.85)
    for x in (0.5, 1.5):
        ax.axvline(x, color=GRID, linewidth=0.55)
    fig.legend(handles=legend_items(DEPTH_STYLES), loc="upper center", ncol=3,
               bbox_to_anchor=(0.552, 0.996), handletextpad=0.35, columnspacing=1.65)
    fig.canvas.draw()
    bounds = fig.get_tightbbox(fig.canvas.get_renderer())
    assert bounds.x0 > 0 and bounds.x1 < fig.get_figwidth(), bounds
    assert bounds.y0 > 0 and bounds.y1 < fig.get_figheight(), bounds
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/pdf/mpb_appendix_figures/fig")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--planning-horizon-regimes", action="store_true",
                           help="Build only Figure 10 grouped by the three variance regimes.")
    selection.add_argument("--prior-box-strips", action="store_true",
                           help="Build box-and-strip versions of Figures 8 and 11.")
    selection.add_argument("--point-interval-figures", action="store_true",
                           help="Reproduce the earlier appendix with point estimates and intervals.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "legend.fontsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.edgecolor": GRAY, "axes.linewidth": 0.65, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.major.size": 2.75, "ytick.major.size": 2.75,
        "legend.frameon": False, "pdf.fonttype": 42,
    })
    box_strip = not args.point_interval_figures
    figures = (
        ("nig_multiarm_regret", plot_multiarm),
        ("nig_planning_horizon_effect", plot_depth_boxes if box_strip else plot_depth),
        ("nig_sufficient_exploration", lambda: plot_nig_prior(box_strip=box_strip)),
    )
    if args.planning_horizon_regimes:
        figures = (("nig_planning_horizon_regimes", plot_depth_regimes),)
    elif args.prior_box_strips:
        figures = (
            ("nig_sufficient_exploration_box_strip", lambda: plot_nig_prior(box_strip=True)),
        )
    if args.point_interval_figures:
        figures = (("bb_sufficient_exploration", lambda: plot_bb(box_strip=False)), *figures)
    elif not args.planning_horizon_regimes:
        study = ROOT / "empirical_study/BB/BB_prior/results/recovery_200k"
        recovery_png = study / "bb-recovery-box-strip-mass75.png"
        shutil.copyfile(recovery_png, args.output / recovery_png.name)
    for filename, plot in figures:
        with plt.rc_context():
            fig = plot()
            path = args.output / f"{filename}.pdf"
            fig.savefig(path)
            print(path, flush=True)
            plt.close(fig)


if __name__ == "__main__":
    main()
