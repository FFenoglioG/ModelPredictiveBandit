"""Analyze the paired N=10 depth extension and render its appendix figure."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import shutil
from pathlib import Path

from run_nig_depth10_grid81 import OUTPUT, PARENT, episode
from report_nig_depth3_grid81 import (
    OUTPUT as N3_STUDY, REGIONS, block_diagnostics,
)
from report_nig_appendix import execute_notebook

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
from scipy.stats import norm

from mpb.investigation.nig_article_study import atomic_json, digest, fingerprint
from mpb.investigation.nig_depth5_grid81 import checkpoints, open_raw
from mpb.investigation.nig_depth_variance_report import es90, holm, mean_interval
from mpb.investigation.nig_fine_floor import unpack_arrays
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.investigation.nig_map81_report import paired_summary


POLICIES = ("MPB_N2", "MPB_N3", "MPB_N5", "MPB_N10", "TS")
LABELS = ("N=2", "N=3", "N=5", "N=10", "TS")
COLORS = ("#455364", "#6951a3", "#1b6293", "#087963", "#b24c32")
PAIRS = ((3, 2), (3, 0), (3, 1), (3, 4))
FIGURE = Path(__file__).resolve().parents[1] / "outputs/nig_planning_horizon_appendix/fig/nig_depth10_regime.png"


def read_cell(payload):
    out, cfg, env = payload
    eid, gap = env["id"], env["gap"]
    cp = checkpoints(cfg["T"])
    h = cfg["T"]
    reps, parts, arms, timers, late = [], [], [], [], []
    protocol_hash = fingerprint(cfg)
    for raw in sorted((out / "evaluation/raw" / eid).glob("*.npz.zst")):
        receipt = receipt_read(raw.with_suffix(".json.gz"))
        assert receipt["protocol_sha256"] == protocol_hash and receipt["pairing_verified"]
        assert receipt["episode_replay_verified"] and receipt["raw_sha256"] == digest(raw)
        with open_raw(raw) as stored:
            new = unpack_arrays(stored)
        np.testing.assert_array_equal(cp, new["observations"])
        reps.extend(new["replication_ids"])
        regret = gap * new["counts"][:, :, 1]
        np.testing.assert_allclose(regret[:, -1], new["final_regret"], rtol=0, atol=1e-10)
        parts.append(regret)
        arms.append(block_diagnostics(new, cp))
        late.extend(new["counts"][:, -1, 0] - new["counts"][:, cp == h - 2000, 0].ravel())
        timers.append(pd.DataFrame({key: new[key] for key in (
            "decision_seconds", "simulation_seconds", "decision_calls", "solver_fallbacks"
        )}))
    R = cfg["evaluation"]["replications"]
    np.testing.assert_array_equal(reps, np.arange(R))
    values = np.concatenate(parts)
    diagnostics = {key: np.concatenate([block[key] for block in arms]) for key in arms[0]}
    timing = pd.concat(timers)
    final = values[:, -1]
    mean, lo, hi = mean_interval(final)
    summary = dict(
        environment=eid, gap=gap, rho=env["rho"], policy="MPB_N10", T=h, n=R,
        mean_regret=mean, mean_ci_low=lo, mean_ci_high=hi, std=final.std(ddof=1),
        median_regret=np.median(final), ES90=es90(final),
        **{f"q{q}": np.quantile(final, q / 100) for q in (10, 25, 50, 75, 90, 95)},
        late_failure_probability=np.mean(np.asarray(late) <= 200),
        optimal_pull_fraction=diagnostics["optimal_pulls"][:, -1].mean() / h,
        final_identification=diagnostics["leader_accuracy"][:, -1].mean(),
        final_action_optimal=diagnostics["next_optimal_probability"][:, -2].mean(),
        optimal_uncertainty=diagnostics["optimal_uncertainty"][:, -1].mean(),
        inferior_uncertainty=diagnostics["inferior_uncertainty"][:, -1].mean(),
        mean_native_seconds=timing.simulation_seconds.mean(),
        native_seconds_std=timing.simulation_seconds.std(),
        total_native_seconds=timing.simulation_seconds.sum(),
        mean_decision_seconds=timing.decision_seconds.sum() / timing.decision_calls.sum(),
        solver_fallbacks=timing.solver_fallbacks.sum(),
    )
    curves = {}
    for key, data in diagnostics.items():
        count = np.isfinite(data).sum(axis=0)
        curves[key] = np.divide(np.nansum(data, axis=0), count,
                                out=np.full(len(cp), np.nan), where=count > 0)
    curves["optimal_mean_error"] = curves["optimal_mean"] - gap / 2
    curves["inferior_mean_error"] = curves["inferior_mean"] + gap / 2
    return values, summary, pd.DataFrame(dict(environment=eid, rho=env["rho"], t=cp, **curves))


def bootstrap_means(final, cfg):
    rng = np.random.default_rng(cfg["inference"]["bootstrap_seed"])
    R = final.shape[1]
    return np.stack([rng.multinomial(R, np.full(R, 1 / R), size=cfg["inference"]["bootstrap_draws"]) @ cell / R
                     for cell in final])


def regional_comparisons(final, boot, meta):
    rows = []
    for p, q in PAIRS:
        for region, select in REGIONS.items():
            mask = select(meta.rho.to_numpy())
            d = final[mask, :, p] - final[mask, :, q]
            b = (boot[mask, :, p] - boot[mask, :, q]).mean(axis=0)
            lo, hi = np.quantile(b, [.025, .975])
            rows.append(dict(region=region, policy=POLICIES[p], comparator=POLICIES[q],
                             cells=int(mask.sum()), mean_difference=d.mean(), ci_low=lo, ci_high=hi,
                             lower_mean_cells=int((d.mean(axis=1) < 0).sum()),
                             paired_win_probability=(d < 0).mean(), paired_tie_probability=(d == 0).mean()))
    return pd.DataFrame(rows)


def band(values):
    # Independent within-cell sampling, with fixed and equally weighted cells.
    center = values.mean(axis=(0, 1))
    half = norm.ppf(.975) * np.sqrt(values.var(axis=1, ddof=1).sum(axis=0) / values.shape[1]) / values.shape[0]
    return center, center - half, center + half


def curve(ax, cp, value, label, color):
    mean, lo, hi = band(value)
    ax.plot(cp, mean, label=label, color=color)
    ax.fill_between(cp, lo, hi, color=color, alpha=.15, linewidth=0)


def figures(value, boot, meta, cp, n10_curves, analysis):
    mask = meta.rho > 1
    final = value[..., -1]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.65), layout="constrained")
    ratios = np.sort(meta.rho.unique())
    for p, offset in zip((1, 2, 3), (-.18, 0, .18)):
        means, intervals = [], []
        for ratio in ratios:
            m = meta.rho == ratio
            means.append((final[m, :, p] - final[m, :, 0]).mean())
            intervals.append(np.quantile((boot[m, :, p] - boot[m, :, 0]).mean(axis=0), [.025, .975]))
        means = np.array(means)
        axes[0].errorbar(means, np.arange(len(ratios)) + offset,
                         xerr=np.abs(np.asarray(intervals).T - means), fmt="o", capsize=2,
                         color=COLORS[p], label=LABELS[p], ms=3.7)
    axes[0].set(yticks=np.arange(len(ratios)), yticklabels=["1/9", "0.192", "1/3", "0.577", "1", "1.73", "3", "5.20", "9"],
                ylabel=r"Variance ratio $\rho$", xlabel=r"Mean $R_T(N)-R_T(2)$")
    axes[0].set_title("A   Final regret by variance ratio", loc="left", fontweight="bold")
    axes[0].axvline(0, color="#7a8793", lw=.8)
    axes[0].axhline(4.5, color="#c2cad0", lw=.65)
    axes[0].legend(frameon=False)
    curve(axes[1], cp, value[mask, :, 3] - value[mask, :, 2], "N=10 minus N=5", COLORS[3])
    axes[1].axhline(0, color="#7a8793", lw=.8)
    axes[1].set(xlabel="Completed pulls", ylabel="Mean paired regret difference", xlim=(0, cp[-1]))
    axes[1].set_xticks([0, 5000, 10000, 15000, 20000], ["0", "5,000", "10,000", "15,000", "20,000"])
    axes[1].set_title(r"B   Noisier inferior arm ($\rho>1$)", loc="left", fontweight="bold")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(analysis / FIGURE.name, dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for p, label in enumerate(LABELS):
        curve(axes[0], cp, value[mask, :, p], label, COLORS[p])
        regret = np.sort(final[mask, :, p].ravel())
        axes[1].step(regret, np.arange(1, len(regret) + 1) / len(regret), color=COLORS[p], label=label)
    curve(axes[2], cp, value[mask, :, 3] - value[mask, :, 4], "N=10 minus TS", COLORS[3])
    axes[0].set(xlabel="Completed pulls", ylabel="Mean cumulative pseudo-regret")
    axes[1].set(xlabel="Final pseudo-regret", ylabel="ECDF")
    axes[2].set(xlabel="Completed pulls", ylabel="Mean paired N=10 minus TS")
    axes[2].axhline(0, color="#7a8793", lw=.8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(analysis / "regret_diagnostics.png", dpi=140)
    plt.close(fig)

    older = pd.read_csv(N3_STUDY / "analysis/region_curves.csv").query("region == 'rho>1'")
    new = n10_curves[n10_curves.rho > 1].groupby("t").mean(numeric_only=True).reset_index().assign(policy="MPB_N10")
    combined = pd.concat([older, new], ignore_index=True)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.3), layout="constrained")
    fields = [
        ("Optimal action / leader accuracy", "next_optimal_probability", "leader_accuracy"),
        ("Cumulative arm pulls", "optimal_pulls", "inferior_pulls"),
        ("Posterior mean error", "optimal_mean_error", "inferior_mean_error"),
        ("Posterior SD of arm mean", "optimal_uncertainty", "inferior_uncertainty"),
        ("Adaptive exploration coefficient", "optimal_gamma", "inferior_gamma"),
        ("Exploration bonus", "optimal_bonus", "inferior_bonus"),
        ("Shared scale", "Z"),
    ]
    for ax, (title, *metrics) in zip(axes.flat, fields):
        for p, policy in enumerate(POLICIES):
            data = combined[combined.policy == policy]
            for j, metric in enumerate(metrics):
                ax.plot(data.t, data[metric], ["-", "--"][j], color=COLORS[p])
        ax.set(title=title, xlabel="Completed pulls")
    ax = axes.flat[-1]
    for q in (2, 4):
        diff = np.sort((final[mask, :, 3] - final[mask, :, q]).ravel())
        ax.step(diff, np.arange(1, len(diff) + 1) / len(diff), color=COLORS[q], label=f"N=10 minus {LABELS[q]}")
    ax.set(title="Paired final differences", xlabel="Pseudo-regret difference", ylabel="ECDF")
    ax.axvline(0, color="#7a8793", lw=.8)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(analysis / "mechanism_diagnostics.png", dpi=140)
    plt.close(fig)


def examples(value, cfg, out, analysis):
    ids = np.array([i for i, e in enumerate(cfg["environments"]) if e["rho"] > 1])
    d = value[ids, :, 3, -1] - value[ids, :, 2, -1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained", sharey=True)
    details = []
    for ax, title, selector in zip(axes, ("Largest gain", "Largest loss"), (np.argmin, np.argmax)):
        cell, rep = np.unravel_index(selector(d), d.shape)
        rep = int(rep)
        env = cfg["environments"][ids[cell]]
        size = cfg["evaluation"]["block_size"]
        rel = Path("evaluation/raw") / env["id"] / f"{rep // size * size:04d}.npz.zst"
        with open_raw(out / rel) as z, open_raw(PARENT / rel) as z_old:
            new, old = unpack_arrays(z), unpack_arrays(z_old)
        index = np.flatnonzero(new["replication_ids"] == rep).item()
        np.testing.assert_array_equal(new["replication_ids"], old["replication_ids"])
        paths = [np.unpackbits(b[index], count=cfg["T"], bitorder="little")
                 for b in (old["p1_action_bits"], new["action_bits"], old["p2_action_bits"])]
        first = int(np.flatnonzero(paths[0] != paths[1])[0])
        cp = np.array(sorted({0, 100, first, cfg["T"]}), dtype=np.int32)
        at = int(np.searchsorted(cp, first))
        specs = [dict(cfg["policy"], name="MPB_N5", N=5), cfg["policy"]]
        replay = [episode(out / "native/nig.dylib", cfg, env, rep, "evaluation", cp, spec) for spec in specs]
        for r, path in zip(replay, paths[:2], strict=True):
            np.testing.assert_array_equal(r["actions"], path)
        np.testing.assert_array_equal(replay[0]["states"][at], replay[1]["states"][at])
        state = replay[0]["states"][at]
        for path, p in zip(paths, (2, 3, 4)):
            ax.plot(np.r_[0., env["gap"] * path.cumsum()], label=LABELS[p], color=COLORS[p])
        ax.axvline(first + 1, color="#81919a", lw=.9, ls=":")
        ax.set(title=title, xlabel="Completed pulls")
        details.append(dict(case=title, environment=env["id"], gap=env["gap"], rho=env["rho"], replication=rep,
                            first_divergent_pull=first + 1, common_posterior_means=state[0].tolist(),
                            common_exploration_bonus=(replay[0]["coefficient"][at] / np.sqrt(state[1])).tolist(),
                            shared_scale=replay[0]["Z"][at],
                            N5_plan=(1 + replay[0]["q"][at].argmax(axis=1)).tolist(),
                            N10_plan=(1 + replay[1]["q"][at].argmax(axis=1)).tolist(),
                            final_N10_minus_N5=float(d[cell, rep]),
                            late_optimal_fractions=[float((a[-2000:] == 0).mean()) for a in paths]))
    axes[0].legend(frameon=False)
    axes[0].set_ylabel("Cumulative pseudo-regret")
    fig.savefig(analysis / "paired_examples.png", dpi=160)
    plt.close(fig)
    atomic_json(analysis / "examples.json", details)
    return details


def notebook(analysis, region, details):
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    main = region.query("region == 'rho>1' and comparator == 'MPB_N5'").iloc[0]
    cells = [
        md("# NIG planning horizon N=10 on the matched grid\n\n"
           "There are 81 two-arm environments with means $(+\\Delta/2,-\\Delta/2)$, variances $(1,\\rho)$, "
           "1,024 paired draws per cell, and 20,000 pulls. All MPB depths use the same NIG prior, "
           "adaptive exploration, $c=1.125$, floor 0.625, and 50 warm-up pulls per arm. TS uses the "
           "same prior and starts sampling immediately. Each new episode regenerates and verifies "
           "the archived reward stacks, label permutation and MPB execution seed."),
        code("import json\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\n"
             "cfg = json.loads(Path('../protocol.json').read_text())\n"
             "display({k: v for k, v in cfg.items() if k != 'environments'})\n"
             "display(pd.DataFrame(cfg['environments'])[['id','theta','variances','prior']])"),
        md("## Regret and paired comparisons\n\nThe primary endpoint is N=10 minus N=5 in the 36 cells "
           "with a noisier inferior arm. Region averages weight environments equally. Final region "
           "intervals use 4,000 paired within-cell bootstrap draws. Bands at saved checkpoints are "
           "pointwise stratified normal intervals."),
        code("display(pd.read_csv('region_comparisons.csv').round(5))\n"
             "display(Image(filename='nig_depth10_regime.png'))\n"
             "display(Image(filename='regret_diagnostics.png'))"),
        md("## Allocations, beliefs and exploration\n\nCurves summarize the noisier-inferior cells. Dashed "
           "lines mark the inferior arm in arm-level panels and posterior leader accuracy in the "
           "first panel. Policy colors follow the legend in the regret diagnostics."),
        code("display(Image(filename='mechanism_diagnostics.png'))"),
        md("## Matched examples\n\nThe most extreme gain and loss within the primary regime illustrate "
           "how a different first pull can change subsequent beliefs. Both depths replay the same "
           "posterior at the first divergent pull. Plans use physical arm labels, with arm 1 optimal. "
           "These runs were selected after evaluation."),
        code("display(pd.DataFrame(json.loads(Path('examples.json').read_text())))\n"
             "display(Image(filename='paired_examples.png'))"),
        md("## Final summary\n\nTimes reflect separate native campaigns and solver implementations. "
           "The N=10 backend keeps the historical plan selector and computes its optimum by dynamic programming. "
           "Holm adjustment applies within each 81-cell contrast family."),
        code("display(pd.read_csv('region_policy_summary.csv').round(6))\n"
             "display(pd.read_csv('policy_summary.csv').round(6))\n"
             "display(pd.read_csv('cell_comparisons.csv').round(6))"),
        md("## Interpretation\n\n"
           f"Where the inferior arm is noisier, the mean N=10 minus N=5 difference is "
           f"{main.mean_difference:+.3f} with a 95% interval of [{main.ci_low:.3f}, {main.ci_high:.3f}]. "
           f"N=10 has lower sample mean regret in {main.lower_mean_cells} of {main.cells} cells, "
           f"and {main.paired_tie_probability:.1%} of matched replications tie. "
           + " ".join(f"In the {e['case'].lower()} example the plans first choose different arms "
                      f"on pull {e['first_divergent_pull']:,}, and the final paired difference "
                      f"is {e['final_N10_minus_N5']:+.2f}." for e in details)
           + " The comparison uses the fixed grid and the original N=2 calibration."),
    ]
    book = nbformat.v4.new_notebook(cells=cells)
    execute_notebook(book, analysis)
    assert sum("image/png" in o.get("data", {}) for c in book.cells if c.cell_type == "code" for o in c.outputs) == 4
    nbformat.write(book, analysis / "NIG_planning_depth_N10.ipynb")


def report(out=OUTPUT):
    cfg = json.loads((out / "protocol.json").read_text())
    assert json.loads((out / "progress.json").read_text())["status"] == "complete"
    n3_protocol = json.loads((N3_STUDY / "protocol.json").read_text())
    assert n3_protocol["parent_sha256"] == cfg["parent_sha256"]
    assert n3_protocol["randomness"] == cfg["randomness"] and n3_protocol["environments"] == cfg["environments"]
    meta = pd.DataFrame(cfg["environments"])
    analysis = out / "analysis"
    analysis.mkdir(exist_ok=True)
    cp = checkpoints(cfg["T"])
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("spawn")) as pool:
        parts = list(pool.map(read_cell, [(out, cfg, env) for env in cfg["environments"]]))
    new = np.stack([p[0] for p in parts])
    reference = N3_STUDY / "analysis/regret_checkpoints.npz"
    with np.load(reference, allow_pickle=False) as source:
        np.testing.assert_array_equal(meta.id, source["environments"])
        np.testing.assert_array_equal(POLICIES[:3] + POLICIES[4:], source["policies"])
        np.testing.assert_array_equal(cp, source["checkpoints"])
        old = source["regret"]
    value = np.concatenate([old[:, :, :3], new[:, :, None], old[:, :, 3:]], axis=2)
    np.savez_compressed(analysis / "regret_checkpoints.npz", regret=value, checkpoints=cp,
                        environments=meta.id.to_numpy(dtype=str), rho=meta.rho, gap=meta.gap, policies=POLICIES)
    final = value[..., -1]
    boot = bootstrap_means(final, cfg)
    region = regional_comparisons(final, boot, meta)
    region.to_csv(analysis / "region_comparisons.csv", index=False)
    cells = pd.DataFrame([
        dict(environment=env.id, gap=env.gap, rho=env.rho, comparator=POLICIES[q],
             **paired_summary(final[i, :, p], final[i, :, q]))
        for i, env in meta.iterrows() for p, q in PAIRS
    ])
    for _, group in cells.groupby("comparator"):
        cells.loc[group.index, "p_holm"] = holm(group.p)
    cells.to_csv(analysis / "cell_comparisons.csv", index=False)
    summary = pd.concat([pd.read_csv(N3_STUDY / "analysis/policy_summary.csv"),
                         pd.DataFrame([p[1] for p in parts])], ignore_index=True)
    summary.to_csv(analysis / "policy_summary.csv", index=False)
    metrics = ["mean_regret", "median_regret", "std", "q10", "q25", "q50", "q75", "q90", "q95", "ES90",
               "late_failure_probability", "optimal_pull_fraction", "final_identification", "final_action_optimal",
               "optimal_uncertainty", "inferior_uncertainty", "mean_native_seconds", "native_seconds_std",
               "mean_decision_seconds"]
    pd.concat([summary[select(summary.rho.to_numpy())].groupby("policy")[metrics].mean().assign(region=region_name)
               for region_name, select in REGIONS.items()]).to_csv(analysis / "region_policy_summary.csv")
    curves = pd.concat([p[2] for p in parts], ignore_index=True)
    curves.to_csv(analysis / "n10_curves.csv", index=False)
    figures(value, boot, meta, cp, curves, analysis)
    details = examples(value, cfg, out, analysis)
    notebook(analysis, region, details)
    shutil.copy2(analysis / FIGURE.name, FIGURE)
    shutil.copy2(Path(__file__), analysis / "analysis_source.py")
    atomic_json(analysis / "completion.json", dict(
        status="complete", environments=len(meta), paired_replications_per_cell=new.shape[1],
        n10_solver_fallbacks=int(summary.loc[summary.policy == "MPB_N10", "solver_fallbacks"].sum()),
        reference_checkpoints_sha256=digest(reference), notebook_executed=True))
    print(region.to_string(index=False))


if __name__ == "__main__":
    report()
