"""Validate and report the densified equal-variance planning-horizon slice."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
import numpy as np
import pandas as pd

from build_paper_appendix_figures import DEPTH_POLICIES, DEPTH_REGIME_LABELS, plot_depth_boxes
from report_nig_appendix import execute_notebook
from run_nig_equal_variance_extension import HORIZONS, N10, OUT, ROOT, digest, fingerprint

FIGURE = ROOT / "output/pdf/nig_planning_horizon_box_strip.pdf"


def effects(ids, gaps, rho, regret, source):
    differences = (regret[:, :, 1:] - regret[:, :, :1]).mean(axis=1)
    return pd.DataFrame({
        "environment": np.repeat(ids, 3),
        "gap": np.repeat(gaps, 3),
        "rho": np.repeat(rho, 3),
        "N": np.tile(HORIZONS[1:], len(ids)),
        "mean_paired_regret_difference": differences.ravel(),
        "source": source,
    })


def extension_data(out, config):
    protocol_hash = fingerprint(config)
    progress = json.loads((out / "progress.json").read_text())
    envs = config["environments"]
    reps, T = config["replications"], config["T"]
    assert progress["status"] == "complete" and progress["paired_replications"] == len(envs) * reps
    assert sorted(progress["environments"]) == sorted(env["id"] for env in envs)
    endpoint_rows, policy_rows = [], []
    for env in envs:
        folder = out / "evaluation" / env["id"]
        path = folder / "episodes.npz"
        receipt = json.loads((folder / "complete.json").read_text())
        assert (receipt["environment"], receipt["replications"], receipt["T"]) == (env["id"], reps, T)
        assert receipt["protocol_sha256"] == protocol_hash and receipt["sha256"] == digest(path)
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["replication_ids"], np.arange(reps))
            np.testing.assert_array_equal(data["horizons"], HORIZONS)
            y, cp, states = data["final_regret"], data["checkpoints"], data["states"]
            counts = data["counts"]
            np.testing.assert_allclose(counts[:, :, -1, 1] * env["gap"], y, atol=1e-10, rtol=0)
            assert (T % 8, config["diagnostics"]["late_window"] % 8) == (0, 0)
            nbytes = config["diagnostics"]["late_window"] // 8
            late = 1 - np.unpackbits(data["action_bits"][:, :, -nbytes:], axis=-1, bitorder="little").mean(axis=-1)
            warmup = np.flatnonzero(cp == 100).item()
            means = states[:, :, warmup:, 0, :]
            leader = (means[..., 0] > means[..., 1]) | (
                (means[..., 0] == means[..., 1]) & (data["permutations"][:, 0, None, None] == 0)
            )
            timing, calls = data["simulation_seconds"], data["decision_calls"]
            decision_timing = data["decision_seconds"]
            fallbacks = data["solver_fallbacks"]
            for p, N in enumerate(HORIZONS):
                r = y[:, p]
                k = int(np.ceil(0.10 * len(r)))
                delta = r - y[:, 0]
                wrong = ~leader[:, p, 0]
                recovered = leader[:, p, 1:].any(axis=1)
                policy_rows.append(dict(
                    environment=env["id"], gap=env["gap"], gap_stratum=env["gap_stratum"], N=N,
                    mean_regret=r.mean(), median_regret=np.median(r), p90_regret=np.quantile(r, 0.90),
                    mean_worst_decile=np.partition(r, -k)[-k:].mean(),
                    mean_paired_regret_difference=delta.mean(), paired_win_rate=(delta < 0).mean(),
                    paired_tie_rate=(delta == 0).mean(),
                    late_failure_rate=(late[:, p] <= 0.10).mean(),
                    optimal_pull_fraction=counts[:, p, -1, 0].mean() / T,
                    correct_final_leader_rate=leader[:, p, -1].mean(),
                    recovered_after_wrong_warmup=int((wrong & recovered).sum()),
                    wrong_warmup_runs=int(wrong.sum()),
                    native_seconds_mean=timing[:, p].mean(), native_seconds_sd=timing[:, p].std(ddof=1),
                    native_seconds_total=timing[:, p].sum(),
                    mean_seconds_per_solve=decision_timing[:, p].sum() / calls[:, p].sum(),
                    solver_fallbacks=int(fallbacks[:, p].sum()),
                ))
            endpoint_rows.append(y)
    newer = effects([e["id"] for e in envs], [e["gap"] for e in envs], np.ones(len(envs)),
                    np.stack(endpoint_rows), "equal-variance extension")
    original_path = N10 / "analysis/regret_checkpoints.npz"
    assert digest(original_path) == config["original_checkpoints_sha256"]
    with np.load(original_path, allow_pickle=False) as old:
        np.testing.assert_array_equal(old["policies"], DEPTH_POLICIES)
        assert old["checkpoints"][-1] == T and old["regret"].shape[1] == reps
        original = effects(old["environments"], old["gap"], old["rho"], old["regret"][:, :, :4, -1], "original grid")
    combined = pd.concat([original, newer], ignore_index=True)
    combined["regime"] = np.select([combined.rho < 1, combined.rho == 1], DEPTH_REGIME_LABELS[:2], DEPTH_REGIME_LABELS[2])
    assert not combined.duplicated(["environment", "N"]).any()
    np.testing.assert_array_equal(combined.groupby(["regime", "N"]).size().to_numpy(), np.full(9, 36))
    return combined, pd.DataFrame(policy_rows)


def notebook(out, data, figure):
    delta = data.query("N == 10").groupby(["regime", "source"]).mean_paired_regret_difference.mean()
    original = delta.loc[("Equal variances", "original grid")]
    added = delta.loc[("Equal variances", "equal-variance extension")]
    combined = data.query("N == 10").groupby("regime").mean_paired_regret_difference.mean()
    cells = [
        nbf.v4.new_markdown_cell(
            "# NIG planning horizons at equal observation variances\n\n"
            "Does the distribution of planning-horizon effects at equal variances persist on a finer reward-gap grid? "
            "The 27 new conditions use centered true means and common unit observation variances. The original nine "
            "equal-variance environments and the 72 unequal-variance environments reuse their saved endpoints. "
            "This is a descriptive comparison of fixed grids. Each original gap stratum has four environments "
            "per regime. Equal-variance strata vary the gap within a narrow range and unequal-variance strata vary "
            "the variance ratio at the original gap. All 27 added gaps were set before evaluation."
        ),
        nbf.v4.new_code_cell(
            "import json\nfrom pathlib import Path\nimport pandas as pd\n"
            "protocol = json.loads(Path('protocol.json').read_text())\n"
            "display({k: protocol[k] for k in ['hypothesis', 'design', 'T', 'replications', 'policies', 'randomness']})\n"
            "display(pd.DataFrame(protocol['environments'])[['id', 'gap_stratum', 'theta', 'variances', 'prior']])"
        ),
        nbf.v4.new_markdown_cell(
            "## Distribution of environment-level effects\n\n"
            "Each environment contributes its mean paired final pseudo-regret difference from N=2. "
            "Boxes enclose the middle 50%, center lines are medians, and whiskers extend to the most extreme "
            "points within 1.5 interquartile ranges of the box. Each plotted point represents an environment."
        ),
        nbf.v4.new_code_cell(
            "data = pd.read_csv('environment_depth_effects.csv')\n"
            "effects = data.groupby(['regime', 'N']).mean_paired_regret_difference\n"
            "display(effects.agg(['count', 'mean', 'median', 'min', 'max']).round(4))\n"
            f"from IPython.display import FileLink\ndisplay(FileLink({str(figure)!r}))"
        ),
        nbf.v4.new_markdown_cell(
            "## Endpoints, belief and action diagnostics, and runtime\n\n"
            "These summaries describe the 27 new environments. Late failure means at most 10% optimal-arm choices "
            "in the last 2,000 decisions. Recovery is the first correct posterior leader at a saved checkpoint "
            "after an incorrect leader at the end of warm-up. Native times include solver calls."
        ),
        nbf.v4.new_code_cell(
            "summary = pd.read_csv('extension_policy_summary.csv')\n"
            "display(summary.groupby('N')[['mean_regret', 'median_regret', 'p90_regret', 'mean_worst_decile', "
            "'paired_win_rate', 'paired_tie_rate', 'late_failure_rate', 'optimal_pull_fraction', "
            "'correct_final_leader_rate', 'native_seconds_mean', 'native_seconds_sd', 'mean_seconds_per_solve']].mean().round(5))\n"
            "display(summary.groupby('N')[['wrong_warmup_runs', 'recovered_after_wrong_warmup', "
            "'native_seconds_total', 'solver_fallbacks']].sum().round(4))"
        ),
        nbf.v4.new_markdown_cell(
            "## Interpretation\n\n"
            f"For N=10 relative to N=2, the equal-variance mean difference is {original:+.3f} on the nine original "
            f"environments and {added:+.3f} on the 27 added environments. The combined equal-variance mean is "
            f"{combined['Equal variances']:+.3f}, versus {combined['Optimal arm noisier']:+.3f} when the optimal arm "
            f"is noisier and {combined['Inferior arm noisier']:+.3f} when the inferior arm is noisier. "
            "The figure describes heterogeneity in the evaluated environments under exploration settings calibrated for N=2."
        ),
    ]
    book = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3",
                                                                  "language": "python", "name": "python3"}})
    execute_notebook(book, out)
    nbf.write(book, out / "equal_variance_depth_extension.ipynb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=OUT)
    parser.add_argument("--figure", type=Path, default=FIGURE)
    args = parser.parse_args()
    config = json.loads((args.study / "protocol.json").read_text())
    data, summary = extension_data(args.study, config)
    data.to_csv(args.study / "environment_depth_effects.csv", index=False)
    summary.to_csv(args.study / "extension_policy_summary.csv", index=False)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_depth_boxes(data)
    fig.savefig(args.figure)
    plt.close(fig)
    notebook(args.study.resolve(), data, args.figure.resolve())
    print(data.groupby(["regime", "N"]).mean_paired_regret_difference.agg(["count", "mean", "median"]))
    print(args.figure.resolve())


if __name__ == "__main__":
    main()
