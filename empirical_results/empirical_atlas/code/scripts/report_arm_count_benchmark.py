"""Build fixed-horizon arm-count figures and notebooks from saved BB or NIG draws."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import nbformat
import numpy as np
import pandas as pd
from report_nig_appendix import execute_notebook
from run_arm_count_benchmark import bb, nig, stacks


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/arm_count_benchmark/20261125_T20000"
JOURNAL_FIGURES = ROOT / "outputs/journal_empirical_figures"
COLORS = ("#186786", "#993d28", "#57515a", "#658536")
MARKERS = ("o", "s", "^", "D")
STYLES = ("-", "--", "-.", ":")
BOOTSTRAPS = 2000


def load_samples(run, config):
    fields = ("counts", "regret", "leader", "seconds", "mpb_mechanism")
    merged = {field: [] for field in fields}
    hashes = {}
    for environment in config["environments"]:
        blocks = {field: [] for field in fields}
        for start in range(0, config["replications"], config["block_size"]):
            stop = min(start + config["block_size"], config["replications"])
            path = run / "raw" / f"env{environment['id']:02d}_{start:04d}_{stop:04d}.npz"
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path, allow_pickle=False) as value:
                np.testing.assert_array_equal(value["reps"], np.arange(start, stop))
                for field in fields:
                    blocks[field].append(value[field])
        for field in fields:
            merged[field].append(np.concatenate(blocks[field]))
    samples = {field: np.stack(values) for field, values in merged.items()}
    counts = samples["counts"]
    assert np.all(counts.sum(axis=-1) == config["checkpoints"])
    assert np.all(np.diff(counts, axis=-2) >= 0)
    theta = np.array([env["theta"] for env in config["environments"]])
    gaps = theta[:, :1] - theta
    np.testing.assert_allclose(samples["regret"], np.einsum("ermpta,ea->ermpt", counts, gaps), rtol=0, atol=1e-10)
    for j, arms in enumerate(config["arm_counts"]):
        assert not counts[:, :, j, ..., arms:].any()
        assert (samples["leader"][:, :, j] < arms).all()
    return samples, gaps, hashes


def calculate(config, samples, gaps, destination):
    policies, sizes, times = config["policies"], config["arm_counts"], config["checkpoints"]
    regret = samples["regret"]
    final = regret[..., -1]
    env_count, replications, _, _ = final.shape
    bootstrap_seed = config["seed_base"] + (41 if config["family"] == "BB" else 73)
    rng = np.random.default_rng(bootstrap_seed)
    boot = np.zeros((BOOTSTRAPS, *final.shape[2:]))
    for environment in final:
        draws = rng.integers(replications, size=(BOOTSTRAPS, replications))
        boot += environment[draws].mean(axis=1) / env_count
    boot_diff = boot[:, :, :1] - boot[:, :, 1:]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    dlo, dhi = np.quantile(boot_diff, [0.025, 0.975], axis=0)
    slo, shi = np.quantile(boot_diff - boot_diff[:, :1], [0.025, 0.975], axis=0)

    late_index = times.index(config["T"] - 2_000)
    optimal = samples["counts"][..., 0]
    late_fraction = (optimal[..., -1] - optimal[..., late_index]) / 2_000
    final_leader = samples["leader"][..., -1] == 0
    warm_pulls = np.array(config["initialization_pulls_per_arm"])
    q = np.quantile(final, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95], axis=1)
    es = np.sort(final, axis=1)[:, -int(np.ceil(0.10 * replications)):].mean(axis=1)
    point = final.mean(axis=(0, 1))
    summary, comparisons, profile, effects, mechanism = [], [], [], [], []
    for j, arms in enumerate(sizes):
        warm = gaps[:, :arms].sum(axis=1)[:, None] * warm_pulls
        for p, policy in enumerate(policies):
            q10, q25, q50, q75, q90, q95 = q[:, :, j, p].mean(axis=1)
            summary.append(dict(
                M=arms, policy=policy, mean_regret=point[j, p], ci_low=lo[j, p], ci_high=hi[j, p],
                sd=final[:, :, j, p].std(ddof=1), q10=q10, q25=q25, median=q50, q75=q75, q90=q90, q95=q95,
                ES90=es[:, j, p].mean(), initial_pulls=arms * warm_pulls[p], initial_regret=warm[:, p].mean(),
                post_initial_regret=point[j, p] - warm[:, p].mean(),
                optimal_pull_fraction=optimal[:, :, j, p, -1].mean() / config["T"],
                late_optimal_fraction=late_fraction[:, :, j, p].mean(),
                late_failure_probability=(late_fraction[:, :, j, p] <= 0.1).mean(),
                final_best_arm_identification=final_leader[:, :, j, p].mean(),
                mean_episode_seconds=samples["seconds"][:, :, j, p].mean(),
                mean_microseconds_per_decision=1e6 * samples["seconds"][:, :, j, p].mean() / config["T"],
                sd_episode_seconds=samples["seconds"][:, :, j, p].std(ddof=1),
                total_episode_seconds=samples["seconds"][:, :, j, p].sum(),
            ))
            for checkpoint, time in enumerate(times):
                profile.append(dict(
                    M=arms, policy=policy, T=time, mean_regret=regret[:, :, j, p, checkpoint].mean(),
                    leader_correct=(samples["leader"][:, :, j, p, checkpoint] == 0).mean(),
                ))
        for p, policy in enumerate(policies[1:]):
            delta = final[:, :, j, 0] - final[:, :, j, p + 1]
            starting_delta = final[:, :, 0, 0] - final[:, :, 0, p + 1]
            warm_delta = warm[:, 0] - warm[:, p + 1]
            comparisons.append(dict(
                M=arms, comparator=policy, difference=delta.mean(), ci_low=dlo[j, p], ci_high=dhi[j, p],
                median_paired_difference=np.median(delta),
                mean_cell_median_difference=(q[2, :, j, 0] - q[2, :, j, p + 1]).mean(),
                win=(delta < 0).mean(), tie=(delta == 0).mean(), warmup_difference=warm_delta.mean(),
                post_initial_difference=delta.mean() - warm_delta.mean(),
                change_from_m2=(delta - starting_delta).mean(), change_ci_low=slo[j, p], change_ci_high=shi[j, p],
            ))
            for e, environment in enumerate(config["environments"]):
                effects.append(dict(environment=e, M=arms, comparator=policy, gap=environment["gap"],
                                    level=environment["level"], mean_difference=delta[e].mean(),
                                    warmup_difference=warm_delta[e], mpb_ES90=es[e, j, 0],
                                    comparator_ES90=es[e, j, p + 1], mpb_late_failure=(late_fraction[e, :, j, 0] <= .1).mean()))
        decisions = config["T"] - arms * warm_pulls[0]
        fractional, ties = samples["mpb_mechanism"][:, :, j].mean(axis=(0, 1)) / decisions
        mechanism.append(dict(M=arms, fractional_first_allocation=fractional, exact_first_allocation_tie=ties))
    for name, rows in (("policy_summary", summary), ("paired_differences", comparisons),
                       ("trajectories", profile), ("environment_effects", effects), ("mpb_mechanism", mechanism)):
        pd.DataFrame(rows).to_csv(destination / f"{name}.csv", index=False)
    return pd.DataFrame(summary), pd.DataFrame(comparisons), pd.DataFrame(profile), pd.DataFrame(effects), bootstrap_seed


def finish(fig, destination, name, vector=False):
    for suffix in (("png", "svg") if vector else ("png",)):
        fig.savefig(destination / f"{name}.{suffix}", dpi=210, facecolor="white")
    plt.close(fig)


def draw_mean_regret(ax, config, summary, colors=COLORS):
    sizes = config["arm_counts"]
    for p, policy in enumerate(config["policies"]):
        rows = summary[summary.policy == policy].set_index("M").loc[sizes]
        ax.plot(sizes, rows.mean_regret, STYLES[p], color=colors[p], marker=MARKERS[p], label=policy)
        ax.vlines(sizes, rows.ci_low, rows.ci_high, color=colors[p], lw=1.2)


def combined_figure(output, destination):
    studies = []
    for family in ("BB", "NIG"):
        run = output / family
        config = json.loads((run / "protocol.json").read_text())
        completion = json.loads((run / "analysis/completion.json").read_text())
        if config["family"] != family or completion["status"] != "complete":
            raise ValueError(f"A completed {family} analysis is required.")
        studies.append((config, pd.read_csv(run / "analysis/policy_summary.csv")))

    bb_config, nig_config = (config for config, _ in studies)
    for key in ("N", "T", "arm_counts", "replications"):
        if bb_config[key] != nig_config[key]:
            raise ValueError(f"The BB and NIG results must share {key}.")
    environment_count = len(bb_config["environments"])
    if environment_count != len(nig_config["environments"]):
        raise ValueError("The BB and NIG results must share the environment count.")

    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.35), layout="constrained", sharex=True)
        titles = ("Beta–Bernoulli", "Normal–Inverse-Gamma")
        palettes = (COLORS, (COLORS[0], "#8e4f92", "#a76b12"))
        for ax, (config, summary), title, colors in zip(axes, studies, titles, palettes):
            draw_mean_regret(ax, config, summary, colors)
            ax.set(xlabel="Number of arms", xticks=config["arm_counts"], ylim=(0, None))
            ax.set_title(title, fontweight="bold")
            ax.legend(loc="upper left", frameon=False, fontsize=9)
        fig.supylabel("Mean final cumulative regret", fontsize=11)
        fig.suptitle(
            f"Regret by number of arms, N = {bb_config['N']}, T = {bb_config['T']:,}\n"
            f"{bb_config['replications']:,} paired replications per environment",
            fontsize=11,
        )
        fig.supxlabel(
            f"Equal weight over {environment_count} environments per model. "
            "Bars show pointwise 95% bootstrap intervals stratified by environment.",
            fontsize=8.3,
        )
        destination.mkdir(parents=True, exist_ok=True)
        finish(fig, destination, "bb_nig_arm_count_regret", vector=True)


def draw(config, samples, summary, differences, profiles, dest):
    sizes, policies = config["arm_counts"], config["policies"]
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.35), layout="constrained")
        draw_mean_regret(axes[0], config, summary)
        for p, policy in enumerate(policies[1:], start=1):
            rows = differences[differences.comparator == policy]
            axes[1].plot(sizes, rows.difference, STYLES[p], color=COLORS[p], marker=MARKERS[p], label=policy)
            axes[1].vlines(sizes, rows.ci_low, rows.ci_high, color=COLORS[p], lw=1.2)
        axes[1].axhline(0, color="#777777", lw=0.9, zorder=0)
        axes[0].set(title="Mean final pseudo-regret", ylabel="Cumulative pseudo-regret")
        axes[1].set(title="MPB minus each baseline", ylabel="Paired difference in pseudo-regret")
        for ax in axes:
            ax.set(xlabel="Number of arms", xticks=sizes)
            ax.legend(frameon=False, fontsize=9)
        fig.suptitle(f"{config['family']} arm-count benchmark   ·   T = {config['T']:,}", fontweight="bold")
        fig.supxlabel(f"{len(config['environments'])} nested environments · {config['replications']} paired replications each · 95% intervals", fontsize=9)
        finish(fig, dest, "arm_count_regret", vector=True)

        fig, axes = plt.subplots(2, 2, figsize=(10.7, 6.5), layout="constrained")
        for ax, arms in zip(axes.flat, sizes):
            for p, policy in enumerate(policies):
                rows = profiles[(profiles.M == arms) & (profiles.policy == policy)]
                ax.plot(rows['T'], rows.mean_regret, STYLES[p], color=COLORS[p], label=policy)
            ax.set(title=f"{arms} arms", xlabel="Decisions", ylabel="Mean cumulative pseudo-regret")
        axes[0, 0].legend(frameon=False, fontsize=8)
        finish(fig, dest, "regret_trajectories")

        fig, axes = plt.subplots(2, 2, figsize=(10.7, 6.5), layout="constrained")
        for j, (ax, arms) in enumerate(zip(axes.flat, sizes)):
            for p, policy in enumerate(policies):
                values = np.sort(samples["regret"][:, :, j, p, -1].ravel())
                y = np.arange(1, values.size + 1) / values.size
                ax.step(values, y, where="post", linestyle=STYLES[p], color=COLORS[p], label=policy)
            ax.set(title=f"{arms} arms", xlabel="Final cumulative pseudo-regret", ylabel="Empirical CDF")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        axes[0, 0].legend(frameon=False, fontsize=8)
        finish(fig, dest, "outcome_distributions")


def replay_example(run, config, samples, effects, dest):
    family = config["family"]
    arms = config["arm_counts"][-1]
    largest = effects[effects.M == arms]
    worst = largest.loc[largest.mean_difference.idxmax()]
    env = config["environments"][int(worst.environment)]
    policy = config["policies"].index(worst.comparator)
    values = samples["regret"][env["id"], :, -1, :, -1]
    pairs = values[:, 0] - values[:, policy]
    rep = int(np.argmin(np.abs(pairs - np.quantile(pairs, 0.95))))
    bank, order, mpb_seed, ts_seed = stacks(family, env, rep, phase=3)
    order = np.ascontiguousarray(order, dtype=np.int32)
    horizon = config["T"]
    spec = config["settings"][config["policies"][0]]
    start = arms * spec["G"]
    cp = np.unique(np.r_[config["checkpoints"], np.geomspace(start, horizon, 75).astype(int)]).astype(np.int32)
    library = run / "native/mpb.dylib"
    if family == "BB":
        prior = np.ones(arms)
        data = bb.episode(library, prior, prior, bank, order, cp, spec["cv"], spec["G"], mpb_seed, ts_seed)
        actions, counts = data["actions"][0], data["counts"][0]
        a, b = data["state_alpha"][0], data["state_beta"][0]
        mean = a / (a + b)
        std = np.sqrt(mean * (1 - mean) / (a + b + 1))
        gamma = np.broadcast_to(data["coefficient"][:, None], mean.shape)
        bonus = gamma / np.sqrt(a + b + 1)
    else:
        prior = np.broadcast_to(np.array(spec["prior"], dtype=float)[:, None], (4, arms))
        data = nig.episode(library, prior, bank, order, cp, spec["c"], spec["sigma_floor"], spec["G"], mpb_seed)
        actions, counts = data["actions"], data["counts"]
        mean, kappa, a, b = data["states"].transpose(1, 0, 2)
        sigma = np.sqrt(b / (a - 1))
        std = sigma / np.sqrt(kappa)
        gamma = data["coefficient"][:, None] / sigma
        bonus = data["coefficient"][:, None] / np.sqrt(kappa)
    np.testing.assert_array_equal(counts[np.searchsorted(cp, config["checkpoints"])],
                                  samples["counts"][env["id"], rep, -1, 0])
    records = []
    for i, checkpoint in enumerate(cp):
        for arm in range(arms):
            records.append(dict(completed_decisions=checkpoint, arm=arm + 1, posterior_mean=mean[i, arm],
                                posterior_sd=std[i, arm], gamma=gamma[i, arm], bonus=bonus[i, arm],
                                pulls=counts[i, arm], q0=data["q"][i, 0, arm],
                                next_arm=actions[checkpoint] + 1 if checkpoint < horizon else None))
    pd.DataFrame(records).to_csv(dest / "mpb_replay.csv", index=False)
    extra = 2 + np.argmax(counts[-1, 2:])
    highlight = (0, 1, extra)
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 6.1), layout="constrained")
    for ax, series, title in zip(axes.flat, (mean, std, gamma, bonus),
                                 ("Posterior mean", "Posterior standard deviation", "Exploration coefficient γ", "Exploration bonus")):
        ax.plot(cp[1:], series[1:], color="#aaaaaa", alpha=0.32, lw=0.65)
        for i, arm in enumerate(highlight):
            label = ("Optimal arm", "Runner-up", "Most-pulled extra arm")[i]
            ax.plot(cp[1:], series[1:, arm], color=COLORS[i], label=label, lw=1.2)
        ax.axvline(start, color="#999999", lw=0.75, linestyle=":")
        ax.set(xscale="log", xlabel="Completed decisions", title=title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"MPB replay · {arms} arms · environment {env['id']} · replication {rep}")
    finish(fig, dest, "mpb_replay")
    recovered = cp[(cp >= start) & (np.argmax(mean[:, order], axis=1) == np.flatnonzero(order == 0)[0])]
    leader_note = (f"The optimal arm first led at saved checkpoint {int(recovered[0]):,} after initialization."
                   if recovered.size else "The optimal arm did not lead at any saved checkpoint after initialization.")
    return (f"In the most adverse 20-arm environment, a seed near the 95th percentile of the paired "
            f"difference against {worst.comparator} allocated {counts[-1, 0]:,} pulls to the best arm, "
            f"{counts[-1, 1]:,} to the runner-up and {counts[-1, extra]:,} to the most-pulled extra arm. "
            f"{leader_note} The vertical line marks the end of initialization. The replay exactly matches "
            "the saved MPB checkpoint counts.")


def notebook(config, comparisons, effects, example, dest):
    family = config["family"]
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    prior = "Beta(1,1) for MPB and Beta TS" if family == "BB" else "NIG(0,1,3,2) for MPB and the Honda–Takemura prior with α = −1/2 for TS"
    sources = (
        "[KL-UCB](https://proceedings.mlr.press/v19/garivier11a.html), "
        "[KL-UCB-Switch](https://jmlr.org/papers/v23/20-717.html)." if family == "BB" else
        "[Honda–Takemura TS](https://proceedings.mlr.press/v33/honda14.html), "
        "[CHK](https://jmlr.org/papers/v18/15-154.html)."
    )
    prior_note = (" The Honda–Takemura comparison includes its own prior and warm-up."
                  if family == "NIG" else "")
    estimates = comparisons[comparisons.M == config["arm_counts"][-1]]
    outcomes = [f"- Against {r.comparator}, the paired mean difference at M = {r.M} was {r.difference:+.2f} "
                f"(95% interval {r.ci_low:+.2f} to {r.ci_high:+.2f}). Its change from two arms was "
                f"{r.change_from_m2:+.2f} ({r.change_ci_low:+.2f} to {r.change_ci_high:+.2f}). "
                f"The initial-pull contribution to the {r.M}-arm difference was {r.warmup_difference:+.2f}."
                for r in estimates.itertuples()]
    extreme = effects.loc[effects.mean_difference.idxmax()]
    extreme_text = (
        f"The largest cell-average MPB-minus-baseline difference was {extreme.mean_difference:+.2f} at M = {int(extreme.M)}, "
        f"gap {extreme.gap:g}, and {'optimal mean' if family == 'BB' else 'runner-up variance ratio'} {extreme.level:.3g} "
        f"against {extreme.comparator}. MPB's mean regret in the worst tenth of those runs was "
        f"{extreme.mpb_ES90:.2f}, and its late failure rate was {extreme.mpb_late_failure:.1%}. "
        "This is a retrospectively selected example."
    )
    heading = (f"# {family} arm-count benchmark\n\n"
               f"{config['question']}\n\n{config['hypothesis']}\n\n"
               f"{len(config['environments'])} environments with {config['replications']} paired repetitions, "
               f"T = {config['T']:,}, N = {config['N']}, and M in {config['arm_counts']}. "
               f"{config['environment_law']} Each cell preserves its best and runner-up arms as M grows.\n\n"
               f"Priors: {prior}. Settings and initialization below. All initialization decisions count in T and regret. "
               f"{config['planning']} {config['selection']}\n\n"
               f"Seed base {config['seed_base']}. {config['seed_scheme']}\n\n{sources}")
    cells = [md(heading), code(
        "from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import Image, display\n"
        "A = Path('.')\nprotocol = json.loads((A/'../protocol.json').read_text())\n"
        "display(pd.DataFrame.from_dict(protocol['settings'], orient='index'))\n"
        "display(pd.DataFrame(protocol['environments']))"
    ), md("## Performance\n\nThe lines give equally weighted means across the fixed environment suite. "
          "The 95% pointwise percentile intervals use 2,000 bootstrap samples of paired replicates "
          "within each environment, preserving pairings across both arm counts and policies."),
        code("display(Image(filename='arm_count_regret.png'))\ndisplay(Image(filename='regret_trajectories.png'))"),
        md("## Distributions and paired comparisons\n\nQuantiles and ES90 are averaged across environments. "
           "ES90 is the mean of the worst tenth of replications within each environment. The ECDF gives equal weight to each environment. "
           "Negative paired differences favor MPB. The change from two arms uses the same matched replications."),
        code("display(Image(filename='outcome_distributions.png'))\n"
             "S = pd.read_csv(A/'policy_summary.csv')\nC = pd.read_csv(A/'paired_differences.csv')\n"
             "display(S.iloc[:, :13].round(3))\ndisplay(C.round(3))"),
        md("## Learning, initialization and computational cost\n\nLate failure means at most 10% optimal pulls in "
           "the final 2,000 decisions. The leader statistic uses posterior means for MPB and Beta TS and sample means for CHK, "
           "Honda–Takemura TS, and both KL policies, as applicable. The numerical leader for TS is a belief diagnostic. "
           "Episode timings measure the local native implementations and are descriptive. The replay below shows the "
           "posterior and exploration mechanism for one adverse replication. The experiment holds planning depth fixed."),
        code("display(S[['M', 'policy', *S.columns[13:]]].round(4))\n"
             "display(pd.read_csv(A/'trajectories.csv').query('T in [500, 5000, 20000]')\n"
             "        .pivot(index=['M', 'T'], columns='policy', values='leader_correct').round(3))\n"
             "display(pd.read_csv(A/'mpb_mechanism.csv').round(4))\n"
             "display(pd.read_csv(A/'environment_effects.csv').nlargest(5, 'mean_difference').round(3))\n"
             "display(Image(filename='mpb_replay.png'))"),
        md(example),
        md("## Interpretation\n\n" + "\n".join(outcomes) + "\n\n" + extreme_text + "\n\n"
           "The comparisons describe adding strictly inferior arms while preserving the nearest-rival gap. "
           "The uncertainty intervals describe Monte Carlo variation in this fixed suite. The within-policy "
           "split at the end of initialization is an accounting decomposition. It does not isolate the causal effect "
           "of changing a policy's initialization." + prior_note),
    ]
    nb = nbformat.v4.new_notebook(cells=cells)
    path = dest / "report.ipynb"
    execute_notebook(nb, dest)
    nbformat.write(nb, path)


def report(run):
    config = json.loads((run / "protocol.json").read_text())
    progress = json.loads((run / "progress.json").read_text())
    if config["phase"] != "evaluation" or progress["status"] != "complete":
        raise ValueError(f"A completed evaluation is required for {run}.")
    for source, expected in config["source_sha256"].items():
        if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != expected:
            raise ValueError(f"The frozen simulation source changed: {source}")
    dest = run / "analysis"
    dest.mkdir(exist_ok=True)
    samples, gaps, hashes = load_samples(run, config)
    summary, comparisons, profiles, effects, seed = calculate(config, samples, gaps, dest)
    draw(config, samples, summary, comparisons, profiles, dest)
    example = replay_example(run, config, samples, effects, dest)
    notebook(config, comparisons, effects, example, dest)
    record = dict(status="complete", raw_blocks=hashes, bootstrap_draws=BOOTSTRAPS, bootstrap_seed=seed,
                  protocol_sha256=hashlib.sha256((run / "protocol.json").read_bytes()).hexdigest(),
                  native_library_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                         for path in sorted((run / "native").glob("*.dylib"))},
                  analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (dest / "completion.json").write_text(json.dumps(record, indent=2) + "\n")
    print(dest / "arm_count_regret.png", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("BB", "NIG", "both"), default="both")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--combined", action="store_true", help="Plot both completed summaries side by side.")
    args = parser.parse_args()
    if args.combined:
        combined_figure(args.output.resolve(), JOURNAL_FIGURES)
    else:
        for family in ("BB", "NIG") if args.family == "both" else (args.family,):
            report(args.output.resolve() / family)
