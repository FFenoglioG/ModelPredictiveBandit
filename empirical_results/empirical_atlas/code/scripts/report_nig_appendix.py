"""Analyze the held-out NIG multi-arm study from verified saved blocks."""
from contextlib import chdir

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from mpb.investigation.nig_article_study import atomic_json
from mpb.investigation.nig_random_environments_report import es90, hierarchical_interval
from mpb.investigation.nig_random_tuning import specs
from run_nig_appendix import blocks


def execute_notebook(notebook, analysis):
    """Execute cells in a fresh Jupyter kernel without binding a local socket."""
    kernel = InProcessKernelManager()
    kernel.start_kernel()
    client = kernel.client()
    client.start_channels()
    try:
        with chdir(analysis):
            for cell in notebook.cells:
                if cell.cell_type != "code":
                    continue
                client.execute(cell.source)
                reply = client.get_shell_msg(timeout=120)["content"]
                if reply["status"] != "ok":
                    raise RuntimeError("\n".join(reply["traceback"]))
                cell.execution_count = reply["execution_count"]
                while True:
                    msg = client.get_iopub_msg(timeout=120)
                    if msg["msg_type"] == "status" and msg["content"]["execution_state"] == "idle":
                        break
                    if msg["msg_type"] in {"stream", "display_data", "execute_result"}:
                        cell.outputs.append(nbformat.v4.output_from_msg(msg))
    finally:
        client.stop_channels()
        kernel.shutdown_kernel()


def report(study, cfg, folder):
    analysis = folder / "analysis"
    analysis.mkdir(exist_ok=True)
    policies = specs(cfg, folder, "evaluation")
    horizons = np.array(study["horizons"])
    late_window = study["late_window"]
    seed_rows, path_rows, arm_frames = [], [], []
    for env in cfg["environments"]:
        eid, arms, optimum = env["id"], env["M"], env["optimal_arm"]
        gaps = max(env["theta"]) - np.array(env["theta"])
        raw = {p["name"]: [] for p in policies}
        arm_totals = {}
        for arrays in blocks(cfg, folder, "evaluation", env):
            cp = arrays["observations"]
            h = np.searchsorted(cp, horizons)
            l = np.searchsorted(cp, horizons - late_window)
            np.testing.assert_array_equal(cp[h], horizons)
            np.testing.assert_array_equal(cp[l], horizons - late_window)
            reps = arrays["replication_ids"]
            perm = arrays["permutations"]
            for i, spec in enumerate(policies):
                name = spec["name"]
                prefix = f"p{i}_"
                counts, state = arrays[prefix + "counts"], arrays[prefix + "states"]
                trajectory = counts @ gaps
                np.testing.assert_allclose(trajectory[:, -1], arrays["final_regret"][:, i])
                raw[name].append(trajectory)
                mu = state[:, :, 0, :]
                leaders = np.take_along_axis(perm, np.take_along_axis(mu, perm[:, None, :], axis=2).argmax(axis=2), axis=1)
                uncertainty = np.sqrt(state[:, :, 3] / (state[:, :, 1] * (state[:, :, 2] - 1)))
                warm = arms * spec["G"] if name != "TS" else arms * policies[0]["G"]
                warm_index = int(np.searchsorted(cp, warm))
                assert cp[warm_index] == warm
                late_optimal = (counts[:, h, optimum] - counts[:, l, optimum]) / late_window
                mechanism = arrays[prefix + "mechanism"]
                scales = arrays[prefix + "Z"]
                for row, replication in enumerate(reps):
                    for col, horizon in enumerate(horizons):
                        correct = np.flatnonzero(leaders[row, warm_index:h[col] + 1] == optimum)
                        wrong = leaders[row, warm_index] != optimum
                        final = horizon == cfg["T"]
                        seed_rows.append(dict(
                            environment=eid, M=arms, replication=replication, horizon=horizon, policy=name,
                            regret=trajectory[row, h[col]], late_optimal_fraction=late_optimal[row, col],
                            late_failure=late_optimal[row, col] <= .1,
                            optimal_pull_fraction=counts[row, h[col], optimum] / horizon,
                            final_correct_leader=leaders[row, h[col]] == optimum,
                            wrong_leader_at_reference=wrong,
                            recovered_by_horizon=bool(len(correct)) if wrong else np.nan,
                            recovery_checkpoint=cp[warm_index + correct[0]] if wrong and len(correct) else np.nan,
                            floor_binding=mechanism[row, 1] / mechanism[row, 0] if final and name != "TS" else np.nan,
                            late_floor_binding=mechanism[row, 5] / mechanism[row, 4] if final and name != "TS" else np.nan,
                            checkpoint_Z_span=np.ptp(scales[row, np.isfinite(scales[row])]) if final and name != "TS" else np.nan,
                            native_seconds=arrays[prefix + "simulation_seconds"][row] if final else np.nan,
                        ))
                intervals = np.diff(counts, axis=1, prepend=counts[:, :1])
                bonus = arrays[prefix + "coefficient"][:, :, None] / np.sqrt(state[:, :, 1])
                gamma = arrays[prefix + "coefficient"][:, :, None] / np.sqrt(state[:, :, 3] / (state[:, :, 2] - 1))
                metrics = np.stack([
                    counts.sum(axis=0),
                    intervals.sum(axis=0) / np.maximum(1, np.diff(cp, prepend=0))[:, None],
                    mu.sum(axis=0), uncertainty.sum(axis=0), bonus.sum(axis=0), gamma.sum(axis=0),
                ])
                if name in arm_totals:
                    arm_totals[name] += metrics
                else:
                    arm_totals[name] = metrics
        paths = {name: np.concatenate(values) for name, values in raw.items()}
        for name, trajectory in paths.items():
            mean_pulls, action_fraction, mean_mu, mean_std, mean_bonus, mean_gamma = (
                arm_totals[name].reshape(6, -1) / len(trajectory))
            arm_frames.append(pd.DataFrame(dict(
                    environment=eid, M=arms, policy=name, t=np.repeat(cp, arms),
                    arm=np.tile(np.arange(arms), len(cp)), optimum=np.tile(np.arange(arms) == optimum, len(cp)),
                    mean_pulls=mean_pulls, interval_action_fraction=action_fraction,
                    posterior_mean=mean_mu, posterior_std=mean_std, bonus=mean_bonus, gamma=mean_gamma,
            )))
            comparison = trajectory - paths["TS"]
            for index, t in enumerate(cp):
                path_rows.append(dict(environment=eid, M=arms, policy=name, t=t,
                                      mean_regret=trajectory[:, index].mean(),
                                      mean_difference=comparison[:, index].mean()))

    seeds = pd.DataFrame(seed_rows)
    paths = pd.DataFrame(path_rows)
    seeds.to_csv(analysis / "seed_level.csv.gz", index=False)
    paths.to_csv(analysis / "curves.csv.gz", index=False)
    pd.concat(arm_frames, ignore_index=True).to_csv(analysis / "arm_diagnostics.csv.gz", index=False)

    summary = []
    for (M, horizon, name), cell in seeds.groupby(["M", "horizon", "policy"], sort=False):
        regret = cell.pivot(index="environment", columns="replication", values="regret").to_numpy()
        mean_ci = hierarchical_interval(regret, study["inference"]["bootstrap_seed"],
                                        study["inference"]["bootstrap_draws"])
        row = dict(M=M, horizon=horizon, policy=name, environments=len(regret),
                   replications_per_environment=regret.shape[1], expected_cumulative_regret=regret.mean(),
                   ci_low=mean_ci[0], ci_high=mean_ci[1], sd=regret.std(ddof=1),
                   mean_cell_ES90=np.mean([es90(values) for values in regret]),
                   late_failure_rate=cell["late_failure"].mean(), optimal_pull_fraction=cell["optimal_pull_fraction"].mean(),
                   correct_final_leader_rate=cell["final_correct_leader"].mean(),
                   mean_native_seconds=cell["native_seconds"].mean())
        row.update({f"mean_cell_q{q}": np.percentile(regret, q, axis=1).mean()
                    for q in (10, 25, 50, 75, 90, 95)})
        summary.append(row)
    pd.DataFrame(summary).to_csv(analysis / "policy_summary.csv", index=False)

    paired = seeds.pivot(index=["M", "horizon", "environment", "replication"], columns="policy", values="regret")
    contrasts = []
    for (M, horizon), cell in paired.groupby(level=["M", "horizon"]):
        for spec in policies[:-1]:
            name = spec["name"]
            values = (cell[name] - cell["TS"]).unstack("replication").to_numpy()
            seed = study["inference"]["bootstrap_seed"]
            draws = study["inference"]["bootstrap_draws"]
            low, high = hierarchical_interval(values, seed, draws)
            contrasts.append(dict(M=M, horizon=horizon, policy=name, mean_difference=values.mean(),
                                  ci_low=low, ci_high=high, paired_win_probability=(values < 0).mean()))
    pd.DataFrame(contrasts).to_csv(analysis / "paired_comparisons.csv", index=False)

    final = seeds[(seeds["policy"] != "TS") & (seeds["horizon"] == cfg["T"])].copy()
    final["fully_floor_bound"] = final["floor_binding"] == 1
    floor = final.groupby(["policy", "M", "environment"], as_index=False)[[
        "floor_binding", "late_floor_binding", "fully_floor_bound", "checkpoint_Z_span"]].mean()
    floor["exceeds_gate"] = floor[["floor_binding", "late_floor_binding"]].max(axis=1) > study["maximum_floor_binding"]
    floor.to_csv(analysis / "floor_diagnostics.csv", index=False)

    fig, panels = plt.subplots(2, 2, figsize=(10, 7), sharex="col", sharey="row", layout="constrained")
    for M, (top, bottom) in zip((10, 20), panels.T, strict=True):
        for ax, metric in ((top, "mean_regret"), (bottom, "mean_difference")):
            for spec in policies if ax is top else policies[:-1]:
                rows = paths[(paths["M"] == M) & (paths["policy"] == spec["name"])]
                means = rows.groupby("t")[metric]
                mean, se = means.mean(), means.sem()
                half = student_t.ppf(.975, means.size().iloc[0] - 1) * se
                ax.plot(mean.index, mean, label=spec["name"])
                ax.fill_between(mean.index, mean - half, mean + half, alpha=.15)
        top.set_title(f"{M} arms")
        top.legend(fontsize=8)
        bottom.axhline(0, color="black", lw=.8)
        bottom.set_xlabel("Decisions")
    panels[0, 0].set_ylabel("Expected cumulative regret")
    panels[1, 0].set_ylabel("Difference vs TS")
    fig.savefig(analysis / "paired_trajectories.png", dpi=180)
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, layout="constrained")
    for M, ax in zip((10, 20), panels, strict=True):
        outcomes = seeds[(seeds["M"] == M) & (seeds["horizon"] == cfg["T"])]
        for name, values in outcomes.groupby("policy")["regret"]:
            ordered = np.sort(values)
            ax.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered), where="post", label=name)
        ax.set(title=f"{M} arms", xlabel="Final cumulative regret")
        ax.legend(fontsize=8)
    panels[0].set_ylabel("Cumulative fraction of replications")
    fig.savefig(analysis / "final_regret_ecdf.png", dpi=180)
    plt.close(fig)

    violations = int(floor.loc[floor["policy"] == "MPB_selected", "exceeds_gate"].sum())
    interpretation = []
    for row in contrasts:
        if row["policy"] != "MPB_selected" or row["horizon"] != cfg["T"]:
            continue
        conclusion = ("favors MPB" if row["ci_high"] < 0 else
                      "favors TS" if row["ci_low"] > 0 else "is inconclusive")
        interpretation.append(f'{row["M"]} arms: the final mean contrast {conclusion}. '
                              f'MPB minus TS is {row["mean_difference"]:.2f}, '
                              f'with a 95% interval of [{row["ci_low"]:.2f}, {row["ci_high"]:.2f}].')
    cells = [
        nbformat.v4.new_markdown_cell("# NIG multi-arm appendix\n\n" + study["question"]),
        nbformat.v4.new_code_cell("import json\nfrom pathlib import Path\nimport pandas as pd\n"
                                   "from IPython.display import Image, display\n"
                                   "study = json.loads(Path('../../protocol.json').read_text())\n"
                                   "selection = json.loads(Path('../selection.json').read_text())\n"
                                   "display(study['generation'], study['formulation'], selection['selected'])"),
        nbformat.v4.new_markdown_cell("## Held-out outcomes\n\nTable intervals use hierarchical resampling of environments and paired replications. Curve bands are pointwise environment-level t intervals. Earlier horizons are prefixes of the same episodes."),
        nbformat.v4.new_code_cell("display(pd.read_csv('paired_comparisons.csv'))\n"
                                   "display(pd.read_csv('policy_summary.csv'))\n"
                                   "display(Image(filename='paired_trajectories.png'))\n"
                                   "display(Image(filename='final_regret_ecdf.png'))"),
        nbformat.v4.new_markdown_cell("## Allocation, belief and scale diagnostics\n\nRecovery times resolve to saved checkpoints. At each policy's reference checkpoint, TS has already been sampling freely."),
        nbformat.v4.new_code_cell("display(pd.read_csv('floor_diagnostics.csv'))\n"
                                   "display(pd.read_csv('arm_diagnostics.csv.gz').head(20))"),
        nbformat.v4.new_markdown_cell("## Interpretation\n\n" + "\n\n".join(interpretation) +
            f"\n\nThe tuned setting exceeded the floor-binding gate in {violations} held-out environments. "
            "Arm counts have separate iid draws and different induced gap distributions. The two-arm transfer policy is a frozen reference."),
    ]
    nb = nbformat.v4.new_notebook(cells=cells, metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3")))
    execute_notebook(nb, analysis)
    nbformat.write(nb, analysis / "report.ipynb")
    result = dict(status="complete", verified_pairs=len(cfg["environments"]) * cfg["evaluation"]["replications"],
                  selected_policy_gate_violations=violations, notebook_executed=True)
    atomic_json(analysis / "completion.json", result)
    return result
