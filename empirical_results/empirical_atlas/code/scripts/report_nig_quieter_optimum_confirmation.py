"""Summarize the confirmation from verified evaluation blocks only."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import nbformat
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from mpb.investigation.nig_article_study import atomic_json, digest, fingerprint
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.investigation.nig_quieter_optimum_20arms_report import es90, hierarchical_interval
from report_nig_appendix import execute_notebook

POLICIES = ("MPB", "TS")


def read_environment(cfg, out, env):
    source = out / "evaluation/raw" / env["id"]
    names = ("actions", "counts", "states", "mechanism", "Z", "coefficient",
             "decision_calls", "decision_seconds", "simulation_seconds")
    pieces = {}
    for file in sorted(source.glob("*.json.gz")):
        row = receipt_read(file)
        raw = out / row["raw"]
        assert row["environment"] == env["id"] and row["phase"] == "evaluation"
        assert row["protocol_sha256"] == fingerprint(cfg) and row["raw_sha256"] == digest(raw)
        assert row["replay_verified"] and row["saved_array_bytes_verified"]
        with np.load(raw, allow_pickle=False) as data:
            cp = data["observations"].copy()
            keys = ("final_regret", "replication_ids", "permutations")
            for key in (*keys, *(f"p{p}_{name}" for p in range(2) for name in names)):
                pieces.setdefault(key, []).append(data[key])
    arrays = {key: np.concatenate(values) for key, values in pieces.items()}
    np.testing.assert_array_equal(arrays["replication_ids"], np.arange(cfg["evaluation"]["replications"]))
    return cp, arrays


def report(cfg, out):
    total = len(cfg["environments"]) * cfg["evaluation"]["replications"]
    progress = json.loads((out / "evaluation/progress.json").read_text())
    assert progress["status"] == "complete" and progress["completed"] == progress["total"] == total
    analysis = out / "analysis"
    analysis.mkdir(exist_ok=True)
    seeds, curves, diagnostics, finals, floors, environment_rows = [], [], [], [], [], []
    for env in cfg["environments"]:
        cp, data = read_environment(cfg, out, env)
        eid, optimum = env["id"], env["optimal_arm"]
        gaps = max(env["theta"]) - np.array(env["theta"])
        warm = env["M"] * cfg["G"]
        j = int(np.searchsorted(cp, warm))
        assert cp[j] == warm
        decisions = cfg["diagnostics"]["late_window"]
        perm = data["permutations"]
        endpoints = data["final_regret"]
        finals.append(endpoints)
        delta = endpoints[:, 0] - endpoints[:, 1]
        environment_rows.append(dict(
            environment=eid, index=env["index"], gap=env["top_gap"],
            ratio_second=env["runner_up_to_optimal_variance_ratio"],
            ratio_third=env["third_to_optimal_variance_ratio"],
            mpb_mean=endpoints[:, 0].mean(), ts_mean=endpoints[:, 1].mean(),
            mean_difference=delta.mean(), median_paired_difference=np.median(delta),
            paired_win_rate=(delta < 0).mean(),
        ))
        paths = []
        for p, name in enumerate(POLICIES):
            def read(key):
                return data[f"p{p}_{key}"]
            counts, state = read("counts"), read("states")
            trajectory = counts @ gaps
            np.testing.assert_allclose(trajectory[:, -1], endpoints[:, p], rtol=1e-12)
            paths.append(trajectory.mean(axis=0))
            mu = state[:, :, 0, :]
            posterior_leader = np.take_along_axis(
                perm, np.take_along_axis(mu, perm[:, None, :], axis=2).argmax(axis=2), axis=1)
            late = (read("actions")[:, -decisions:] == optimum).mean(axis=1)
            wrong = posterior_leader[:, j] != optimum
            correct_after = posterior_leader[:, j:] == optimum
            recovered = correct_after.any(axis=1)
            recovered_at = np.where(wrong & recovered, cp[j + correct_after.argmax(axis=1)], np.nan)
            seeds.append(pd.DataFrame(dict(
                environment=eid, policy=name, replication=data["replication_ids"], regret=endpoints[:, p],
                late_optimal_fraction=late, late_failure=late <= .1,
                optimal_pull_fraction=counts[:, -1, optimum] / cfg["T"],
                final_correct_leader=posterior_leader[:, -1] == optimum,
                wrong_leader_at_reference=wrong, first_recovery_checkpoint=recovered_at,
                recovery_censored=wrong & ~recovered, native_seconds=read("simulation_seconds"),
                decision_seconds=read("decision_seconds"), decision_calls=read("decision_calls"),
            )))
            sigma = np.sqrt(state[:, :, 3] / (state[:, :, 2] - 1))
            uncertainty = sigma / np.sqrt(state[:, :, 1])
            c = read("coefficient")[:, :, None]
            fractions = np.diff(counts, axis=1, prepend=counts[:, :1]) / np.maximum(1, np.diff(cp, prepend=0))[None, :, None]
            diagnostics.append(pd.DataFrame(dict(
                environment=eid, policy=name, decisions=np.repeat(cp, env["M"]),
                arm=np.tile(np.arange(env["M"]), len(cp)), mean_pulls=counts.mean(axis=0).ravel(),
                interval_selection_fraction=fractions.mean(axis=0).ravel(),
                posterior_mean=mu.mean(axis=0).ravel(), posterior_std=uncertainty.mean(axis=0).ravel(),
                exploration_bonus=(c / np.sqrt(state[:, :, 1])).mean(axis=0).ravel(),
                gamma=(c / sigma).mean(axis=0).ravel(),
                correct_leader_rate=np.repeat((posterior_leader == optimum).mean(axis=0), env["M"]),
            )))
            if p == 0:
                m = read("mechanism")
                span = np.ptp(read("Z")[:, (cp >= warm) & (cp < cfg["T"])], axis=1)
                floors.append(dict(environment=eid, index=env["index"],
                                   decisions=int(m[:, 0].sum()), bound=int(m[:, 1].sum()),
                                   late_decisions=int(m[:, 4].sum()), late_bound=int(m[:, 5].sum()),
                                   fully_bound_runs=int(np.count_nonzero(m[:, 0] == m[:, 1])),
                                   varying_Z_runs=int(np.count_nonzero(span > 0)), mean_Z=float(m[:, 8].mean())))
        curves.append(np.stack((*paths, paths[0] - paths[1]), axis=1))

    final = np.stack(finals)
    diff = final[:, :, 0] - final[:, :, 1]
    draw_seed = cfg["inference"]["bootstrap_seed"]
    draws = cfg["inference"]["bootstrap_draws"]
    ci = hierarchical_interval(diff, draw_seed, draws)
    per_env = diff.mean(axis=1)
    half = student_t.ppf(.975, len(per_env) - 1) * per_env.std(ddof=1) / np.sqrt(len(per_env))
    seeds = pd.concat(seeds, ignore_index=True)
    seeds.to_csv(analysis / "seed_level.csv.gz", index=False)
    pd.concat(diagnostics, ignore_index=True).to_csv(analysis / "arm_diagnostics.csv.gz", index=False)
    pd.DataFrame(environment_rows).to_csv(analysis / "environment_comparisons.csv", index=False)
    floor = pd.DataFrame(floors)
    floor["binding_fraction"] = floor["bound"] / floor["decisions"]
    floor["late_binding_fraction"] = floor["late_bound"] / floor["late_decisions"]
    floor.to_csv(analysis / "floor_diagnostics.csv", index=False)
    summary = []
    for i, name in enumerate(POLICIES):
        values = final[:, :, i]
        rows = seeds[seeds["policy"] == name]
        summary.append(dict(
            policy=name, expected_cumulative_regret=values.mean(), sd=values.std(ddof=1),
            mean_cell_ES90=np.mean([es90(cell) for cell in values]),
            **{f"mean_cell_q{q}": np.percentile(values, q, axis=1).mean() for q in (10, 25, 50, 75, 90, 95)},
            late_failure_count=int(rows["late_failure"].sum()), late_failure_rate=rows["late_failure"].mean(),
            final_correct_leader_rate=rows["final_correct_leader"].mean(),
            optimal_pull_fraction=rows["optimal_pull_fraction"].mean(),
            mean_native_seconds=rows["native_seconds"].mean(),
        ))
    pd.DataFrame(summary).to_csv(analysis / "policy_summary.csv", index=False)
    result = dict(
        status="complete", verified_pairs=total, environments=len(final), notebook_executed=True,
        expected_cumulative_regret={row["policy"]: row["expected_cumulative_regret"] for row in summary},
        mean_difference=float(diff.mean()), hierarchical_95_ci=ci,
        environment_t_95_ci=[float(diff.mean() - half), float(diff.mean() + half)],
        paired_win_rate=float((diff < 0).mean()), lower_mpb_mean_environments=int((per_env < 0).sum()),
        floor_binding=float(floor["bound"].sum() / floor["decisions"].sum()),
        late_floor_binding=float(floor["late_bound"].sum() / floor["late_decisions"].sum()),
        fully_bound_runs=int(floor["fully_bound_runs"].sum()),
        varying_Z_runs=int(floor["varying_Z_runs"].sum()),
        late_failures={row["policy"]: row["late_failure_count"] for row in summary},
    )

    curves = np.stack(curves)
    mean = curves.mean(axis=0)
    half = student_t.ppf(.975, len(curves) - 1) * curves.std(axis=0, ddof=1) / np.sqrt(len(curves))
    pd.DataFrame(dict(decisions=cp, mpb=mean[:, 0], ts=mean[:, 1], difference=mean[:, 2],
                      mpb_half_width=half[:, 0], ts_half_width=half[:, 1],
                      difference_half_width=half[:, 2])).to_csv(analysis / "curves.csv", index=False)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7.6), sharex=True, layout="constrained")
    for i, (ax, color, name) in enumerate(((top, "#1f77b4", "MPB"), (top, "#e87512", "TS"),
                                         (bottom, "#7541a5", None))):
        ax.plot(cp, mean[:, i], color=color, label=name)
        ax.fill_between(cp, mean[:, i] - half[:, i], mean[:, i] + half[:, i], color=color, alpha=.17)
    fig.suptitle(f"20-arm NIG confirmation with {len(final)} fresh environments")
    top.set(title="Both closest competitors have higher observation variance\nPointwise 95% environment-level t intervals",
            ylabel="Expected cumulative regret")
    top.legend()
    bottom.axhline(0, color="black", lw=.8)
    bottom.set(ylabel="MPB minus TS regret", xlabel="Completed decisions")
    bottom.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.savefig(analysis / "regret_trajectories.png", dpi=240)
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    ranks = np.arange(1, total + 1) / total
    for i, name in enumerate(POLICIES):
        panels[0].step(np.sort(final[:, :, i], axis=None), ranks, where="post", label=name)
    panels[0].legend()
    panels[0].set(xlabel="Final cumulative regret", ylabel="Cumulative fraction")
    panels[1].step(np.sort(diff, axis=None), ranks, where="post", color="#7541a5")
    panels[1].axvline(0, color="black", lw=.8)
    panels[1].set(xlabel="Paired MPB minus TS regret")
    fig.savefig(analysis / "outcome_distributions.png", dpi=200)
    plt.close(fig)

    favored = "MPB" if ci[1] < 0 else "TS" if ci[0] > 0 else None
    conclusion = f"The hierarchical interval favors {favored}." if favored else "The hierarchical interval spans zero."
    interpretation = (f"The mean paired difference was {diff.mean():.2f}, with a 95% hierarchical interval "
                      f"of [{ci[0]:.2f}, {ci[1]:.2f}]. {conclusion} MPB had lower regret in "
                      f"{100 * result['paired_win_rate']:.1f}% of pairs. Late failures numbered "
                      f"{result['late_failures']['MPB']} for MPB and {result['late_failures']['TS']} for TS. "
                      f"The floor bound on {100 * result['floor_binding']:.2f}% of post-warm-up decisions.")
    cells = [
        nbformat.v4.new_markdown_cell("# Twenty-arm NIG confirmation\n\n" + cfg["question"]),
        nbformat.v4.new_code_cell("import json\nimport pandas as pd\nfrom pathlib import Path\n"
                                 "from IPython.display import Image, display\n"
                                 "cfg = json.loads(Path('../protocol.json').read_text())\n"
                                 "display(cfg['generation'], cfg['policies'], cfg['inference'])"),
        nbformat.v4.new_markdown_cell("## Expected cumulative regret and outcome distributions\n\n"
                                     "The analysis gives each environment equal weight. Figure bands use "
                                     "pointwise environment-level t intervals."),
        nbformat.v4.new_code_cell("display(pd.read_csv('policy_summary.csv'))\n"
                                 "display(Image(filename='regret_trajectories.png'))\n"
                                 "display(Image(filename='outcome_distributions.png'))"),
        nbformat.v4.new_markdown_cell("## Action, belief and floor diagnostics\n\nLate failure means at most "
                                     "10% optimal-arm pulls in the last 2,000 decisions. Recovery is measured "
                                     "at saved checkpoints after decision 400. TS has sampled freely since decision 1."),
        nbformat.v4.new_code_cell("display(pd.read_csv('environment_comparisons.csv'))\n"
                                 "display(pd.read_csv('floor_diagnostics.csv'))\n"
                                 "display(pd.read_csv('arm_diagnostics.csv.gz', nrows=12))"),
        nbformat.v4.new_markdown_cell("## Interpretation\n\n" + interpretation +
                                     " These results apply to the prespecified quieter-optimum population."),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata=dict(
        kernelspec=dict(name="python3", language="python", display_name="Python 3")))
    execute_notebook(notebook, analysis)
    nbformat.write(notebook, analysis / "report.ipynb")
    atomic_json(analysis / "completion.json", result)
    return result
