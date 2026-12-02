"""Analyze the completed N=3 grid extension and render the thesis figure."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/nig-depth3-grid81-mpl")

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
from scipy.stats import norm

from mpb.investigation.nig_article_study import atomic_json, digest, fingerprint
from mpb.investigation.nig_depth_variance_report import es90, holm, mean_interval
from mpb.investigation.nig_fine_floor import unpack_arrays
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.investigation.nig_map81_report import paired_summary
from report_nig_appendix import execute_notebook
from run_nig_depth3_grid81 import OUTPUT, PARENT, checkpoints, open_raw


NAMES = ("MPB_N2", "MPB_N3", "MPB_N5", "TS")
PAIRS = [(1, 0), (1, 2), (1, 3), (2, 0), (0, 3), (2, 3)]
REGIONS = {"all": lambda rho: np.ones(len(rho), dtype=bool),
           "rho>1": lambda rho: rho > 1, "rho=1": lambda rho: rho == 1, "rho<1": lambda rho: rho < 1}
FIGURE = Path(__file__).resolve().parents[1] / "outputs/nig_planning_horizon_appendix/fig/nig_depth3_regime.png"


def matched_blocks(out, eid, protocol_hash):
    for raw in sorted((out / "evaluation/raw" / eid).glob("*.npz.zst")):
        baseline = PARENT / "evaluation/raw" / eid / raw.name
        receipt = receipt_read(raw.with_suffix(".json.gz"))
        assert receipt["protocol_sha256"] == protocol_hash and receipt["pairing_verified"]
        assert receipt["raw_sha256"] == digest(raw) and receipt["parent_raw_sha256"] == digest(baseline)
        with open_raw(raw) as z, open_raw(baseline) as b:
            new, old = unpack_arrays(z), unpack_arrays(b)
        for key in ("observations", "replication_ids", "permutations"):
            np.testing.assert_array_equal(new[key], old[key])
        yield new, old


def block_diagnostics(new, cp):
    mu, kappa, alpha, beta = new["states"].transpose(2, 0, 1, 3)
    sigma = np.sqrt(beta / (alpha - 1))
    order = new["permutations"]
    leader = np.take_along_axis(order, np.take_along_axis(mu, order[:, None, :], axis=2).argmax(axis=2), axis=1)
    actions = np.unpackbits(new["action_bits"], count=int(cp[-1]), axis=1, bitorder="little")
    next_opt = np.full(leader.shape, np.nan)
    next_opt[:, :-1] = actions[:, cp[:-1]] == 0
    gamma = new["coefficient"][..., None] / sigma
    bonus = new["coefficient"][..., None] / np.sqrt(kappa)
    return dict(optimal_pulls=new["counts"][:, :, 0], inferior_pulls=new["counts"][:, :, 1],
                optimal_mean=mu[:, :, 0], inferior_mean=mu[:, :, 1],
                optimal_uncertainty=(sigma / np.sqrt(kappa))[:, :, 0],
                inferior_uncertainty=(sigma / np.sqrt(kappa))[:, :, 1],
                leader_accuracy=leader == 0, next_optimal_probability=next_opt,
                optimal_gamma=gamma[:, :, 0], inferior_gamma=gamma[:, :, 1],
                optimal_bonus=bonus[:, :, 0], inferior_bonus=bonus[:, :, 1],
                Z=new["Z"])


def summarize_context(payload):
    out, env, cfg = payload
    eid, gap = env["id"], env["gap"]
    horizon, R = cfg["T"], cfg["evaluation"]["replications"]
    cp = checkpoints(horizon)
    values, diagnostics, runtime, reps = [], [], [], []
    for new, old in matched_blocks(out, eid, fingerprint(cfg)):
        reps.extend(new["replication_ids"])
        counts = np.stack([old["p0_counts"], new["counts"], old["p1_counts"], old["p2_counts"]], axis=1)
        value = gap * counts[..., 1]
        expected = np.column_stack([old["final_regret"][:, 0], new["final_regret"], old["final_regret"][:, 1:]])
        np.testing.assert_allclose(value[:, :, -1], expected, rtol=0, atol=1e-10)
        values.append(value)
        diagnostics.append(block_diagnostics(new, cp))
        runtime.append(pd.DataFrame({key: new[key] for key in (
            "replication_ids", "decision_seconds", "simulation_seconds", "decision_calls", "solver_fallbacks"
        )}))
    np.testing.assert_array_equal(reps, np.arange(R))
    value = np.concatenate(values)
    arm = {key: np.concatenate([part[key] for part in diagnostics]) for key in diagnostics[0]}
    duration = pd.concat(runtime, ignore_index=True)
    final = value[:, 1, -1]
    mean, lo, hi = mean_interval(final)
    late_opt = (value[:, 1, cp == horizon - 2000].ravel() - final) / gap + 2000
    np.testing.assert_allclose(late_opt, np.rint(late_opt), atol=1e-8)
    summary = dict(environment=eid, policy="MPB_N3", T=horizon, n=R,
                   mean_regret=mean, mean_ci_low=lo, mean_ci_high=hi, std=final.std(ddof=1),
                   median_regret=np.median(final), ES90=es90(final),
                   **{f"q{q}": np.quantile(final, q / 100) for q in (10, 25, 50, 75, 90, 95)},
                   late_failure_probability=np.mean(np.rint(late_opt) <= 200),
                   optimal_pull_fraction=arm["optimal_pulls"][:, -1].mean() / horizon,
                   final_identification=arm["leader_accuracy"][:, -1].mean(),
                   final_action_optimal=arm["next_optimal_probability"][:, -2].mean(),
                   optimal_uncertainty=arm["optimal_uncertainty"][:, -1].mean(),
                   inferior_uncertainty=arm["inferior_uncertainty"][:, -1].mean(),
                   mean_native_seconds=duration.simulation_seconds.mean(),
                   native_seconds_std=duration.simulation_seconds.std(),
                   total_native_seconds=duration.simulation_seconds.sum(),
                   mean_decision_seconds=duration.decision_seconds.sum() / duration.decision_calls.sum(),
                   solver_fallbacks=duration.solver_fallbacks.sum())
    rows = {key: np.divide(np.nansum(v, axis=0), np.isfinite(v).sum(axis=0),
                           out=np.full(len(cp), np.nan), where=np.isfinite(v).any(axis=0))
            for key, v in arm.items()}
    curves = pd.DataFrame(dict(environment=eid, policy="MPB_N3", t=cp, **rows))
    return value, summary, curves


def comparisons(value, metadata, cfg):
    result = []
    rng = np.random.default_rng(cfg["inference"]["bootstrap_seed"])
    B, R = cfg["inference"]["bootstrap_draws"], value.shape[1]
    # Use the same resample for every policy within each cell.
    weights = np.full(R, 1 / R)
    boot = np.stack([rng.multinomial(R, weights, size=B) @ cell / R for cell in value])
    for p, q in PAIRS:
        for name, select in REGIONS.items():
            mask = select(metadata.rho.to_numpy())
            d = value[mask, :, p] - value[mask, :, q]
            delta = (boot[mask, :, p] - boot[mask, :, q]).mean(axis=0)
            lo, hi, simultaneous_lo, simultaneous_hi = np.quantile(delta, [.025, .975, .0125, .9875])
            result.append(dict(policy=NAMES[p], comparator=NAMES[q], region=name, cells=int(mask.sum()),
                               mean_difference=d.mean(), ci_low=lo, ci_high=hi,
                               simultaneous_ci_low=simultaneous_lo, simultaneous_ci_high=simultaneous_hi,
                               lower_mean_cells=int((d.mean(axis=1) < 0).sum()),
                               paired_win_probability=np.mean(d < 0), paired_tie_probability=np.mean(d == 0)))
    return pd.DataFrame(result), boot


def render_figure(value, boot, metadata, cp, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained")
    ratios = np.sort(metadata.rho.unique())
    names = ["1/9", "0.192", "1/3", "0.577", "1", "1.73", "3", "5.20", "9"]
    colors = ("#6951a3", "#1b6293")
    for p, color, label, offset in zip([1, 2], colors, ["N=3", "N=5"], [-.12, .12]):
        means, ci = [], []
        for rho in ratios:
            mask = metadata.rho == rho
            means.append((value[mask, :, p, -1] - value[mask, :, 0, -1]).mean())
            ci.append(np.quantile((boot[mask, :, p] - boot[mask, :, 0]).mean(axis=0), [.025, .975]))
        mean, bounds = np.array(means), np.array(ci)
        axes[0].errorbar(mean, np.arange(len(ratios)) + offset, xerr=np.abs(bounds.T - mean),
                         fmt="o", color=color, label=label, ms=3.8, capsize=2)
    axes[0].set(yticks=np.arange(len(ratios)), yticklabels=names, ylabel=r"Variance ratio $\rho$",
                xlabel=r"Mean $R_T(N)-R_T(2)$")
    axes[0].axvline(0, color="#758291", lw=.8)
    axes[0].axhline(4.5, color="#c2cad0", lw=.7)
    axes[0].set_title("A   Final regret by variance ratio", loc="left", fontweight="bold")
    axes[0].legend(frameon=False)

    mask = metadata.rho > 1
    for q, label, color in [(0, "N=3 minus N=2", colors[0]), (2, "N=3 minus N=5", colors[1])]:
        d = value[mask, :, 1] - value[mask, :, q]
        mean = d.mean(axis=(0, 1))
        half = norm.ppf(.975) * np.sqrt(d.var(axis=1, ddof=1).sum(axis=0) / d.shape[1]) / d.shape[0]
        axes[1].plot(cp, mean, color=color, label=label)
        axes[1].fill_between(cp, mean - half, mean + half, color=color, alpha=.16, linewidth=0)
    axes[1].axhline(0, color="#758291", lw=.8)
    axes[1].set(xlabel="Completed pulls", ylabel="Mean paired regret difference", xlim=(0, cp[-1]))
    axes[1].set_xticks([0, 5000, 10000, 15000, 20000], ["0", "5,000", "10,000", "15,000", "20,000"])
    axes[1].set_title(r"B   Noisier inferior arm ($\rho>1$)", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(output, dpi=300)
    plt.close(fig)


def extract_extremes(value, meta, out, cfg):
    mask = np.flatnonzero(meta.rho.to_numpy() > 1)
    delta = value[mask, :, 1, -1] - value[mask, :, 0, -1]
    examples, paths = [], []
    size = cfg["evaluation"]["block_size"]
    for label, select in [("Largest N3 gain", np.argmin), ("Largest N3 loss", np.argmax)]:
        cell, rep = np.unravel_index(select(delta), delta.shape)
        eid, gap, rho = meta.iloc[mask[cell]][["id", "gap", "rho"]]
        filename = f"{rep // size * size:04d}.npz.zst"
        with open_raw(out / "evaluation/raw" / eid / filename) as z:
            new = unpack_arrays(z)
        with open_raw(PARENT / "evaluation/raw" / eid / filename) as z:
            old = unpack_arrays(z)
        index = np.flatnonzero(new["replication_ids"] == rep).item()
        horizon = cfg["T"]
        arrays = (old["p0_action_bits"], new["action_bits"], old["p1_action_bits"], old["p2_action_bits"])
        actions = [np.unpackbits(v[index], count=horizon, bitorder="little") for v in arrays]
        first = np.flatnonzero(actions[0] != actions[1]).min().item()
        states = [old["p0_states"][index], new["states"][index]]
        cp = new["observations"]
        before = np.searchsorted(cp, first, side="right") - 1
        examples.append(dict(case=label, environment=eid, gap=gap, rho=rho, replication=int(rep),
                             first_divergent_pull=first + 1, N2_arm=int(actions[0][first]) + 1,
                             N3_arm=int(actions[1][first]) + 1, earlier_checkpoint=int(cp[before]),
                             N2_means=states[0][before, 0].tolist(), N3_means=states[1][before, 0].tolist(),
                             final_difference=float(delta[cell, rep]),
                             late_optimal_fractions=[float(np.mean(a[-2000:] == 0)) for a in actions]))
        for i, name in enumerate(NAMES):
            paths.append(pd.DataFrame(dict(case=label, policy=name, t=np.arange(horizon + 1),
                                           regret=np.r_[0., gap * actions[i].cumsum()])))
    atomic_json(out / "analysis/examples.json", examples)
    pd.concat(paths, ignore_index=True).to_csv(out / "analysis/example_paths.csv.gz", index=False)
    return examples


def build_notebook(analysis, region, examples):
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [
        md("# NIG planning depth with a matched N=3 extension\n\n"
           "All 81 two-arm cells, 1,024 replications per cell, 20,000 pulls. True means are "
           "$(+\\Delta/2,-\\Delta/2)$ and variances $(1,\\rho)$. The frozen protocol below records "
           "the environments, prior and shared seeds. MPB retains $c=1.125$, floor 0.625, 50 initial "
           "observations per arm and the fully relaxed objective. TS uses the same prior and begins "
           "without forced pulls. We reuse the parent evaluation draws and compare paired outcomes."),
        code("import json\nfrom io import BytesIO\nfrom pathlib import Path\nimport numpy as np\nimport pandas as pd\n"
             "from IPython.display import Image, display\nimport matplotlib.pyplot as plt\n"
             "def show_figure(fig):\n"
             "    with BytesIO() as buffer:\n"
             "        fig.savefig(buffer, format='png', dpi=110)\n"
             "        display(Image(data=buffer.getvalue()))\n"
             "    plt.close(fig)\n"
             "cfg = json.loads(Path('../protocol.json').read_text())\n"
             "display({k: v for k, v in cfg.items() if k != 'environments'})\n"
             "display(pd.DataFrame(cfg['environments'])[['id', 'theta', 'variances', 'prior']])"),
        md("## Paired effects and final distributions\n\n"
           "Region averages weight environments equally. The primary family is N=3 versus N=2 "
           "and N=5 in the noisier-inferior region. The regional file includes both pointwise "
           "95% intervals and 97.5% Bonferroni intervals for that family. Cell tests adjust across "
           "81 environments per contrast."),
        code("display(pd.read_csv('region_comparisons.csv').round(5))\n"
             "display(Image(filename='nig_depth3_regime.png'))\n"
             "samples = np.load('regret_checkpoints.npz')\n"
             "vals, rho, names = samples['regret'], samples['rho'], samples['policies']\n"
             "region = rho > 1\nfig, ax = plt.subplots(1, 2, figsize=(11, 3.6), layout='constrained')\n"
             "for j, name in enumerate(names):\n"
             "    v = np.sort(vals[region, :, j, -1].ravel())\n"
             "    ax[0].step(v, np.arange(1, len(v)+1)/len(v), label=name)\n"
             "for j in (0, 2, 3):\n"
             "    d = np.sort((vals[region, :, 1, -1] - vals[region, :, j, -1]).ravel())\n"
             "    ax[1].step(d, np.arange(1, len(d)+1)/len(d), label=f'N3 minus {names[j]}')\n"
             "ax[0].set(xlabel='Final pseudo-regret', ylabel='ECDF')\n"
             "ax[1].set(xlabel='Paired final pseudo-regret difference', ylabel='ECDF')\n"
             "ax[1].axvline(0, color='gray', ls=':')\n"
             "for a in ax: a.legend()\nshow_figure(fig)"),
        md("## Regret, allocations and posterior beliefs\n\n"
           "Curves average across the 36 noisier-inferior cells. Posterior means are plotted "
           "relative to the true mean of the corresponding arm before averaging. Bands for regret "
           "and N=3 minus TS are pointwise normal intervals with within-cell sampling variance. "
           "Arm-selection probabilities are measured at the saved checkpoints."),
        code("c = pd.read_csv('region_curves.csv').query(\"region == 'rho>1'\")\n"
             "fig, axes = plt.subplots(3, 3, figsize=(13, 9), layout='constrained')\n"
             "keys = [('mean_regret',), ('next_optimal_probability', 'leader_accuracy'), "
             "('optimal_pulls','inferior_pulls'), ('optimal_mean_error','inferior_mean_error'), "
             "('optimal_uncertainty','inferior_uncertainty'), ('optimal_gamma','inferior_gamma'), "
             "('optimal_bonus','inferior_bonus'), ('Z',), ('N3_minus_TS',)]\n"
             "titles = ['Cumulative pseudo-regret', 'Optimal pull probability / leader accuracy', "
             "'Cumulative pulls by arm', 'Posterior mean error', 'Posterior SD of arm mean', "
             "'Adaptive exploration coefficient', 'Exploration bonus', 'Shared scale', 'N=3 minus TS']\n"
             "for ax, fields, title in zip(axes.flat, keys, titles):\n"
             "    for j, (policy, group) in enumerate(c.groupby('policy')):\n"
             "        for i, field in enumerate(fields):\n"
             "            if group[field].isna().all(): continue\n"
             "            ax.plot(group.t, group[field], ['-', '--'][i], color=f'C{j}', label=policy if i==0 else None)\n"
             "            if field in ('mean_regret','N3_minus_TS'):\n"
             "                ax.fill_between(group.t, group[field+'_lo'], group[field+'_hi'], color=f'C{j}', alpha=.15)\n"
             "    ax.set(title=title, xlabel='Completed pulls')\n"
             "axes.flat[0].legend(fontsize=8)\nshow_figure(fig)"),
        md("## Illustrative gains and losses\n\n"
           "These are the paired extremes for N=3 versus N=2 in the noisier-inferior region. "
           "The earlier checkpoint shows the common state before the first different pull. "
           "Solid/dashed lines in the arm-level panels above denote optimal/inferior arms, "
           "except the selection panel, where dashed denotes posterior-leader accuracy."),
        code("display(pd.DataFrame(json.loads(Path('examples.json').read_text())))\n"
             "paths = pd.read_csv('example_paths.csv.gz')\n"
             "fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout='constrained')\n"
             "for ax, (case, group) in zip(axes, paths.groupby('case')):\n"
             "    for policy, line in group.groupby('policy'): ax.plot(line.t, line.regret, label=policy)\n"
             "    ax.set(title=case, xlabel='Completed pulls', ylabel='Pseudo-regret'); ax.legend()\n"
             "show_figure(fig)"),
        md("## Final summary\n\n"
           "Regret, quantiles, final allocation, posterior identification, tail failure and solver "
           "timings are listed per cell. Times reflect native episode timings recorded in separate "
           "campaigns on the same machine."),
        code("display(pd.read_csv('region_policy_summary.csv').round(5))\n"
             "display(pd.read_csv('policy_summary.csv').round(5))\n"
             "display(pd.read_csv('cell_comparisons.csv').round(5))"),
    ]
    main = region.query("region == 'rho>1' and policy == 'MPB_N3'").set_index("comparator")
    statements = [
        f"Compared with {q}, the noisy-inferior average changes by {r.mean_difference:+.3f} "
        f"(95% paired bootstrap interval [{r.ci_low:.3f}, {r.ci_high:.3f}]), and the sample mean "
        f"is lower in {r.lower_mean_cells}/{r.cells} cells."
        for q, r in main.iterrows()
    ]
    cells.append(md("## Interpretation\n\n" + " ".join(statements) +
                    "\n\nThe two extremes illustrate how a first-pull difference can later change "
                    "which arm is sampled. " + " ".join(
                        f"{e['case']} first switches from arm {e['N2_arm']} to {e['N3_arm']} "
                        f"at pull {e['first_divergent_pull']:,}, ending at a paired difference "
                        f"of {e['final_difference']:+.2f}." for e in examples
                    ) + "\n\nThese effects are conditional on the transferred N=2 calibration and the fixed grid."))
    book = nbformat.v4.new_notebook(cells=cells)
    execute_notebook(book, analysis)
    nbformat.write(book, analysis / "NIG_planning_depth_N3.ipynb")


def report(out=OUTPUT):
    cfg = json.loads((out / "protocol.json").read_text())
    assert json.loads((out / "progress.json").read_text())["status"] == "complete"
    metadata = pd.DataFrame(cfg["environments"])
    analysis = out / "analysis"
    analysis.mkdir(exist_ok=True)
    payloads = [(out, env, cfg) for env in cfg["environments"]]
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(summarize_context, payloads))
    value = np.stack([r[0] for r in results])
    cp = checkpoints(cfg["T"])
    with np.load(PARENT / "analysis/regret_samples.npz", allow_pickle=False) as old:
        positions = np.searchsorted(cp, old["times"])
        np.testing.assert_array_equal(metadata.id, old["environment_ids"])
        np.testing.assert_array_equal(value[:, :, [0, 2, 3]][..., positions], old["regret"])
    np.savez_compressed(analysis / "regret_checkpoints.npz", regret=value, checkpoints=cp,
                        rho=metadata.rho, gap=metadata.gap, environments=metadata.id.to_numpy(dtype=str), policies=NAMES)
    region, boot = comparisons(value[..., -1], metadata, cfg)
    region.to_csv(analysis / "region_comparisons.csv", index=False)
    pairs = pd.DataFrame([
        dict(environment=env.id, gap=env.gap, rho=env.rho, policy=NAMES[p], comparator=NAMES[q],
             **paired_summary(value[i, :, p, -1], value[i, :, q, -1]))
        for i, env in metadata.iterrows() for p, q in PAIRS
    ])
    for _, group in pairs.groupby(["policy", "comparator"]):
        pairs.loc[group.index, "p_holm"] = holm(group.p)
    pairs.to_csv(analysis / "cell_comparisons.csv", index=False)
    prior_summary = pd.read_csv(PARENT / "analysis/summary.csv").query("T == @cfg['T']")
    summary = pd.concat([prior_summary, pd.DataFrame([r[1] for r in results])], ignore_index=True)
    summary = summary.merge(metadata[["id", "gap", "rho"]], left_on="environment", right_on="id").drop(columns="id")
    summary.to_csv(analysis / "policy_summary.csv", index=False)
    metrics = ["mean_regret", "median_regret", "std", "q10", "q25", "q50", "q75", "q90", "q95", "ES90",
               "late_failure_probability", "optimal_pull_fraction", "final_identification", "final_action_optimal",
               "optimal_uncertainty", "inferior_uncertainty", "mean_native_seconds", "native_seconds_std",
               "mean_decision_seconds"]
    pd.concat([summary[select(summary.rho.to_numpy())].groupby("policy")[metrics].mean().assign(region=name)
               for name, select in REGIONS.items()]).to_csv(analysis / "region_policy_summary.csv")
    curves = pd.concat([pd.read_csv(PARENT / "analysis/curves.csv"), *(r[2] for r in results)], ignore_index=True)
    curves = curves.merge(metadata[["id", "gap", "rho"]], left_on="environment", right_on="id")
    curves["optimal_mean_error"] = curves.optimal_mean - curves.gap / 2
    curves["inferior_mean_error"] = curves.inferior_mean + curves.gap / 2
    regional_curves = []
    for region_name, select in REGIONS.items():
        mask = select(metadata.rho.to_numpy())
        for j, policy in enumerate(NAMES):
            part = curves[(curves.policy == policy) & select(curves.rho.to_numpy())].groupby("t").mean(numeric_only=True)
            for key, x in [("mean_regret", value[mask, :, j]),
                           ("N3_minus_TS", value[mask, :, j] - value[mask, :, 3])]:
                if key == "N3_minus_TS" and j != 1:
                    continue
                mean = x.mean(axis=(0, 1))
                half = norm.ppf(.975) * np.sqrt(x.var(axis=1, ddof=1).sum(axis=0) / x.shape[1]) / x.shape[0]
                part[key], part[key + "_lo"], part[key + "_hi"] = mean, mean - half, mean + half
            regional_curves.append(part.assign(region=region_name, policy=policy))
    pd.concat(regional_curves).to_csv(analysis / "region_curves.csv")
    render_figure(value, boot, metadata, cp, analysis / FIGURE.name)
    examples = extract_extremes(value, metadata, out, cfg)
    build_notebook(analysis, region, examples)
    shutil.copy2(analysis / FIGURE.name, FIGURE)
    shutil.copy2(Path(__file__), analysis / "analysis_source.py")
    atomic_json(analysis / "completion.json", dict(status="complete", environments=len(metadata),
                paired_replications_per_cell=value.shape[1], archived_endpoints_verified=True,
                n3_solver_fallbacks=int(summary.loc[summary.policy == "MPB_N3", "solver_fallbacks"].sum()),
                notebook_executed=True))
    print(region.query("region == 'rho>1'").to_string(index=False))


if __name__ == "__main__":
    report()
