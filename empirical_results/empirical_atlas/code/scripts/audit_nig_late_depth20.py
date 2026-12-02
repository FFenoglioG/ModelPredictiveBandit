"""Compare fully relaxed N=2 and N=20 plans on saved NIG checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from mpb.investigation.nig_article_study import ROOT, atomic_json, digest, fingerprint, make_bank
from mpb.investigation.nig_grid81_retuning import open_raw
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.nig.convex_depth_dp_native import solve_plan as native_depth_plan
from mpb.nig.late_depth_audit import (
    check_convexity, conditioned_values, indices_at, rounded_first_values, rounded_plan,
)


PROTOCOL = ROOT / "configs/nig_late_depth20/protocol.json"
OUTPUT = ROOT / "empirical_study/NIG/NIG_plan_h/results/nig_late_depth20/20261125"
TOL = 1e-10
ARMS = ("optimal", "inferior")


def read_json(path):
    return json.loads(path.read_text())


def read_cell(study, cfg, env, selection_hash, runs, checkpoints):
    """Verify the saved blocks and recover each empirical mean from its reward stack."""
    source = study / "evaluation/raw" / env["id"]
    block_size = cfg["evaluation"]["block_size"]
    randomness = {"randomness": cfg["randomness_by_group"][env["source_group"]]}
    source_fingerprint = fingerprint(cfg)
    input_hashes = {}
    parts = []
    for first in range(0, runs, block_size):
        raw = source / f"{first:04d}.npz.zst"
        receipt_path = raw.with_suffix(".json.gz")
        receipt = receipt_read(receipt_path)
        raw_hash = digest(raw)
        assert (receipt["raw_sha256"], receipt["protocol_sha256"], receipt["selection_sha256"]) == (
            raw_hash, source_fingerprint, selection_hash,
        )
        assert receipt["first_replication"] == first and receipt["replications"] == block_size
        assert receipt["T"] == cfg["T"] and receipt["specs"] == cfg["policies"]
        assert all(receipt[key] for key in ("prefix_verified", "replay_verified", "bytes_verified", "action_pack_verified"))
        input_hashes[str(raw.relative_to(study))] = raw_hash
        input_hashes[str(receipt_path.relative_to(study))] = digest(receipt_path)
        with open_raw(raw) as packed:
            refs = dict(zip(packed["_names"].tolist(), packed["_references"].tolist()))

            def get(name):
                return packed[f"a{refs[name]}"]

            reps, permutations = get("replication_ids"), get("permutations")
            np.testing.assert_array_equal(reps, np.arange(first, first + block_size))
            obs = get("observations")
            loc = np.searchsorted(obs, checkpoints)
            np.testing.assert_array_equal(obs[loc], checkpoints)
            saved = {name: get(f"p0_{name}")[:, loc] for name in (
                "states", "counts", "q", "objective", "coefficient", "Z", "fallback_at_checkpoint",
            )}
            actions = np.unpackbits(get("p0_action_bits"), axis=1, count=max(checkpoints) + 1, bitorder="little")

        means = np.empty_like(saved["counts"], dtype=float)
        for row, rep in enumerate(reps.tolist()):
            bank, perm, recipe = make_bank(randomness, "evaluation", env, rep, cfg["T"])
            assert receipt["recipes"][row]["replication"] == rep
            assert recipe == receipt["recipes"][row]["bank"]
            np.testing.assert_array_equal(perm, permutations[row])
            for col, t in enumerate(checkpoints):
                counts = np.bincount(actions[row, :t], minlength=2)
                np.testing.assert_array_equal(counts, saved["counts"][row, col])
                for arm, n in enumerate(counts):
                    means[row, col, arm] = np.cumsum(bank[:n, arm])[-1] / n
        saved.update(empirical=means, archived_first_arm=actions[:, checkpoints],
                     rep=np.broadcast_to(reps[:, None], means.shape[:2]),
                     completed_pulls=np.broadcast_to(checkpoints, means.shape[:2]),
                     perm=np.broadcast_to(permutations[:, None, :], means.shape))
        parts.append({name: value.reshape((-1, *value.shape[2:])) for name, value in saved.items()})
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}, input_hashes


def solve_horizon(data, horizon, empirical=None):
    mu, kappa = data["states"][:, 0], data["states"][:, 1]
    rhat = data["empirical"] if empirical is None else empirical
    start = perf_counter()
    values, indices = conditioned_values(mu, kappa, rhat, data["coefficient"], horizon)
    permuted = np.take_along_axis(indices, data["perm"][:, :, None], axis=1)
    rounded = rounded_first_values(permuted)
    solve_seconds = perf_counter() - start
    np.testing.assert_allclose(rounded.max(axis=1), values.max(axis=1), rtol=0, atol=TOL)
    first = data["perm"][np.arange(len(mu)), rounded.argmax(axis=1)]
    difference = values[:, 0] - values[:, 1]
    preference = np.where(difference > TOL, 0, np.where(difference < -TOL, 1, -1))
    assert np.all((preference == -1) | (preference == first))
    return first, preference, values, permuted, solve_seconds


def audit_cell(data, env, spec, smoke_library=None):
    mu, kappa, alpha, beta = data["states"].transpose(1, 0, 2)
    rhat, coefficient, perm = data["empirical"], data["coefficient"], data["perm"]
    counts = data["counts"]
    prior = env["prior"]
    np.testing.assert_array_equal(kappa, counts + np.array(prior["kappa_0"]))
    np.testing.assert_array_equal(alpha, counts / 2 + np.array(prior["alpha_0"]))
    reconstructed_mu = (np.array(prior["kappa_0"]) * prior["mu_0"] + counts * rhat) / kappa
    np.testing.assert_allclose(mu, reconstructed_mu, rtol=0, atol=1e-12)
    physical_leader = perm[np.arange(len(mu)), np.take_along_axis(mu, perm, axis=1).argmax(axis=1)]
    sigma = np.sqrt(beta / (alpha - 1))
    expected_scale = np.maximum(spec["sigma_floor"], sigma[np.arange(len(mu)), physical_leader])
    np.testing.assert_allclose(data["Z"], expected_scale, rtol=0, atol=1e-13)
    np.testing.assert_allclose(coefficient, spec["c"] * expected_scale * np.sqrt(np.log(data["completed_pulls"] + 2)),
                               rtol=0, atol=1e-13)
    assert not data["fallback_at_checkpoint"].any()
    margin = check_convexity(mu, kappa, rhat, coefficient)
    shallow, preference2, values2, indices2, seconds2 = solve_horizon(data, 2)
    deep, preference20, values20, indices20, seconds20 = solve_horizon(data, 20)
    np.testing.assert_array_equal(shallow, data["archived_first_arm"])
    np.testing.assert_allclose(data["objective"], values2.max(axis=1), rtol=0, atol=TOL)
    for row, indices in enumerate(indices2):
        np.testing.assert_array_equal(perm[row, rounded_plan(indices)], data["q"][row].argmax(axis=1))

    if smoke_library is not None:
        first10, _, values10, indices10, _ = solve_horizon(data, 10)
        for row, p in enumerate(perm):
            result = native_depth_plan(smoke_library, 10, mu[row, p], kappa[row, p], rhat[row, p], coefficient[row])
            assert not result["used_fallback"]
            np.testing.assert_array_equal(result["allocations"].argmax(axis=1), rounded_plan(indices10[row]))
            np.testing.assert_equal(first10[row], p[result["allocations"][0].argmax()])
            np.testing.assert_allclose(result["objective"], values10[row].max(), rtol=0, atol=TOL)

    posterior, bonus = indices_at(mu, kappa, rhat, coefficient, np.array([0, 19]))
    initial_index = posterior[:, :, 0] + bonus[:, :, 0]
    switch = shallow != deep
    strict = (preference2 >= 0) & (preference20 >= 0) & (preference2 != preference20)
    data_no_drift = {name: value[switch] for name, value in data.items()}
    frozen2 = np.full(len(mu), -1)
    frozen20 = frozen2.copy()
    if switch.any():
        frozen2[switch] = solve_horizon(data_no_drift, 2, empirical=mu[switch])[0]
        frozen20[switch] = solve_horizon(data_no_drift, 20, empirical=mu[switch])[0]
    assert np.all(switch | ~strict)
    frame = pd.DataFrame(dict(
        environment=env["id"], rho=env["rho"], replication=data["rep"], completed_pulls=data["completed_pulls"],
        initial_label0_physical_arm=perm[:, 0] + 1, same_state_action_changed=switch,
        strict_preference_reversal=strict, first_arm_N2=shallow + 1, first_arm_N20=deep + 1,
        strict_first_arm_N2=preference2 + 1, strict_first_arm_N20=preference20 + 1,
        Tied_N2=preference2 == -1, Tied_N20=preference20 == -1,
        frozen_means_first_arm_N2=np.where(switch, frozen2 + 1, np.nan),
        frozen_means_first_arm_N20=np.where(switch, frozen20 + 1, np.nan),
        same_change_with_frozen_means=switch & (frozen2 == shallow) & (frozen20 == deep),
        pseudo_regret_difference=(deep - shallow) * env["gap"], posterior_leader=physical_leader + 1,
        Z=data["Z"], coefficient=coefficient, convexity_margin=margin.min(axis=1),
        immediate_index_gap=initial_index[:, 0] - initial_index[:, 1],
    ))
    for i, arm in enumerate(ARMS):
        frame[f"pulls_{arm}"] = counts[:, i]
        frame[f"theta_{arm}"] = env["theta"][i]
        frame[f"empirical_mean_{arm}"] = rhat[:, i]
        frame[f"absolute_error_over_gap_{arm}"] = np.abs(rhat[:, i] - env["theta"][i]) / env["gap"]
        frame[f"mu_{arm}"] = mu[:, i]
        frame[f"kappa_{arm}"] = kappa[:, i]
        frame[f"alpha_{arm}"] = alpha[:, i]
        frame[f"beta_{arm}"] = beta[:, i]
        frame[f"index_{arm}"] = initial_index[:, i]
        frame[f"predicted_mean_change_at_19_{arm}"] = posterior[:, i, 1] - posterior[:, i, 0]
        frame[f"predicted_bonus_change_at_19_{arm}"] = bonus[:, i, 1] - bonus[:, i, 0]
        frame[f"first_dominance_value_N2_{arm}"] = values2[:, i]
        frame[f"first_dominance_value_N20_{arm}"] = values20[:, i]
    return frame, {2: indices2, 20: indices20}, {"N2_seconds": seconds2, "N20_seconds": seconds20}


def summarize(states):
    rows = []
    for (rho, t), data in states.groupby(["rho", "completed_pulls"], sort=True):
        n = len(data)
        changes = data[data.same_state_action_changed]
        row = dict(rho=rho, completed_pulls=int(t), states=n, mean_one_step_pseudo_regret_difference=float(data.pseudo_regret_difference.mean()),
                   changes_to_optimal=int((changes.first_arm_N20 == 1).sum()),
                   changes_to_inferior=int((changes.first_arm_N20 == 2).sum()),
                   changes_N2_tie_only=int((changes.Tied_N2 & ~changes.Tied_N20).sum()),
                   changes_N20_tie_only=int((~changes.Tied_N2 & changes.Tied_N20).sum()),
                   changes_both_tied=int((changes.Tied_N2 & changes.Tied_N20).sum()),
                   changes_same_with_frozen_means=int(changes.same_change_with_frozen_means.sum()),
                   median_abs_initial_index_gap=float(data.immediate_index_gap.abs().median()))
        for name in ("same_state_action_changed", "strict_preference_reversal"):
            count = int(data[name].sum())
            ci = binomtest(count, n).proportion_ci(method="wilson")
            row.update({name: count, f"{name}_rate": count / n, f"{name}_lo": ci.low, f"{name}_hi": ci.high})
        for arm in ARMS:
            for field in ("pulls", "absolute_error_over_gap", "predicted_mean_change_at_19", "predicted_bonus_change_at_19"):
                values = data[f"{field}_{arm}"].abs()
                row[f"median_{field}_{arm}"] = float(values.median())
                row[f"p90_{field}_{arm}"] = float(values.quantile(0.9))
        rows.append(row)
    return pd.DataFrame(rows)


def example_plans(state, indices):
    mu, kappa, rhat, alpha, beta = (
        np.array([[state[f"{key}_{arm}"] for arm in ARMS]])
        for key in ("mu", "kappa", "empirical_mean", "alpha", "beta")
    )
    coefficient = np.array([state.coefficient])
    perm = np.array([state.initial_label0_physical_arm - 1, 2 - state.initial_label0_physical_arm])
    rows = []
    for horizon, table in indices.items():
        arms = perm[rounded_plan(table)]
        assert arms[0] + 1 == state[f"first_arm_N{horizon}"]
        allocation = np.eye(2)[arms]
        previous = np.cumsum(allocation, axis=0) - allocation
        posterior, bonus = indices_at(mu, kappa, rhat, coefficient, previous.T[None, :, :])
        alpha_predicted = alpha + previous / 2
        beta_predicted = beta + kappa * previous * (rhat - mu) ** 2 / (2 * (kappa + previous))
        sigma = np.sqrt(beta_predicted / (alpha_predicted - 1))
        gamma = state.coefficient / sigma
        for stage in range(horizon):
            for arm in range(2):
                rows.append(dict(horizon=horizon, stage=stage, arm=arm + 1, allocation=allocation[stage, arm],
                                 posterior_mean=posterior[0, arm, stage], exploration_bonus=bonus[0, arm, stage],
                                 index=posterior[0, arm, stage] + bonus[0, arm, stage],
                                 posterior_sd=sigma[stage, arm] / np.sqrt(kappa[0, arm] + previous[stage, arm]),
                                 gamma=gamma[stage, arm]))
    return pd.DataFrame(rows)


def main(output, smoke, workers):
    start = perf_counter()
    protocol = read_json(PROTOCOL)
    study = ROOT / protocol["source"]
    source_protocol = study / "protocol.json"
    cfg = read_json(source_protocol)
    selection_hash = digest(study / "selection.json")
    assert digest(source_protocol) == digest(ROOT / "empirical_atlas/assets/NIG_plan_h/protocol.json")
    assert read_json(study / "evaluation/progress.json")["status"] == "complete"
    spec = cfg["policies"][0]
    assert spec == dict(name=protocol["source_policy"], N=2, c=1.125, sigma_floor=0.625, G=50)
    checkpoints = protocol["completed_pulls"]
    runs = cfg["evaluation"]["block_size"] if smoke else protocol["replications_per_cell"]
    assert smoke or runs == cfg["evaluation"]["replications"]
    cells = [next(e for e in cfg["environments"] if e["gap"] == protocol["gap"] and e["rho"] == rho)
             for rho in protocol["variance_ratios"]]
    native = study / "native/depth10.dylib" if smoke else None
    if smoke:
        assert digest(native) == cfg["library_sha256"]["depth10"]

    def run(env):
        data, hashes = read_cell(study, cfg, env, selection_hash, runs, checkpoints)
        frame, plan_indices, timings = audit_cell(data, env, spec, native)
        print(f"Verified and solved {len(frame):,} states at rho={env['rho']:.6g}", flush=True)
        return frame, plan_indices, timings, hashes

    with ThreadPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(run, cells))
    states = pd.concat([batch[0] for batch in batches], ignore_index=True)
    summary = summarize(states)
    assert len(states) == 3 * len(checkpoints) * runs
    switches = states[states.same_state_action_changed].sort_values(["rho", "completed_pulls", "replication"])
    indices = {N: np.concatenate([batch[1][N] for batch in batches]) for N in (2, 20)}
    if len(switches):
        example = switches.iloc[0]
    else:
        margin = (states.first_dominance_value_N20_optimal - states.first_dominance_value_N20_inferior).abs()
        example = states.assign(margin=margin).sort_values(["margin", "rho", "completed_pulls", "replication"]).iloc[0]
    plans = example_plans(example, {N: by_state[example.name] for N, by_state in indices.items()})
    output.mkdir(parents=True, exist_ok=True)
    states.to_csv(output / "checkpoint_states.csv.gz", index=False)
    switches.to_csv(output / "switches.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    plans.to_csv(output / "example_plans.csv", index=False)
    atomic_json(output / "example_state.json", json.loads(example.to_json(double_precision=15)))
    hashes = {name: value for batch in batches for name, value in batch[3].items()}
    timings = {key: sum(batch[2][key] for batch in batches) for key in batches[0][2]}
    atomic_json(output / "audit_receipt.json", dict(
        status="complete", smoke=smoke, environments=cells, source_policy=spec, checkpoints=checkpoints,
        states=len(states), switches=len(switches), strict_reversals=int(states.strict_preference_reversal.sum()),
        raw_blocks=len(hashes) // 2, source_protocol_sha256=digest(source_protocol), source_selection_sha256=selection_hash,
        audit_protocol=protocol, audit_protocol_sha256=digest(PROTOCOL), objective_tolerance=TOL,
        protocol_source_sha256=digest(Path(__file__)), solver_source_sha256=digest(ROOT / "src/mpb/nig/late_depth_audit.py"),
        numpy=np.__version__, archived_input_sha256=hashes,
        output_sha256={name: digest(output / name) for name in (
            "checkpoint_states.csv.gz", "switches.csv", "summary.csv", "example_plans.csv", "example_state.json",
        )}, solve_batch_seconds=timings, audit_wall_seconds=perf_counter() - start,
    ))
    print(summary[["rho", "completed_pulls", "states", "same_state_action_changed", "strict_preference_reversal"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.smoke and args.output == OUTPUT:
        parser.error("Pass a separate --output for the smoke audit")
    main(args.output, args.smoke, args.workers)
