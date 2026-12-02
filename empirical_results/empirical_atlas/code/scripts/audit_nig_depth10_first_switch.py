"""Diagnose the first N2/N10 action difference from archived matched runs."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

from run_nig_depth10_grid81 import OUTPUT, PARENT

import numpy as np
import pandas as pd

from mpb.investigation.nig_article_study import digest, make_bank, seed_words
from mpb.investigation.nig_depth5_grid81 import open_raw
from mpb.investigation.nig_fine_floor import unpack_arrays
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.nig.convex_depth_dp_native import episode, solve_plan


def audit_cell(payload):
    cfg, env = payload
    library = OUTPUT / "native/nig.dylib"
    eid, horizon, gap = env["id"], cfg["T"], env["gap"]
    prior = np.array([env["prior"][key] for key in ("mu_0", "kappa_0", "alpha_0", "beta_0")])
    policy = cfg["policy"]
    c, floor, G = policy["c"], policy["sigma_floor"], policy["G"]
    warm = env["M"] * G
    results = []
    for raw in sorted((OUTPUT / "evaluation/raw" / eid).glob("*.npz.zst")):
        old_path = PARENT / "evaluation/raw" / eid / raw.name
        receipt = receipt_read(raw.with_suffix(".json.gz"))
        assert receipt["pairing_verified"] and receipt["raw_sha256"] == digest(raw)
        assert receipt["parent_raw_sha256"] == digest(old_path)
        with open_raw(raw) as z, open_raw(old_path) as old_z:
            new, old = unpack_arrays(z), unpack_arrays(old_z)
        for key in ("replication_ids", "permutations", "observations"):
            np.testing.assert_array_equal(new[key], old[key])
        t_warm = np.searchsorted(old["observations"], warm)
        np.testing.assert_array_equal(new["states"][:, t_warm], old["p0_states"][:, t_warm])
        a2 = np.unpackbits(old["p0_action_bits"], axis=1, count=horizon, bitorder="little")
        a10 = np.unpackbits(new["action_bits"], axis=1, count=horizon, bitorder="little")
        changed = a2 != a10
        first = changed.argmax(axis=1)
        gaps = gap * (a10.sum(axis=1, dtype=int) - a2.sum(axis=1, dtype=int))
        np.testing.assert_allclose(gaps, new["final_regret"] - old["final_regret"][:, 0], atol=1e-10)
        for row, rep in enumerate(new["replication_ids"]):
            perm = new["permutations"][row]
            state = new["states"][row, t_warm]
            leader = perm[np.argmax(state[0, perm])]
            leader_sigma = np.sqrt(state[3, leader] / (state[2, leader] - 1))
            data = dict(environment=eid, gap=gap, rho=env["rho"], replication=int(rep),
                        difference=gaps[row], wrong_after_warmup=leader == 1, warmup_Z=max(floor, leader_sigma),
                        warmup_floor=leader_sigma <= floor, switch=False)
            if changed[row].any():
                t = int(first[row])
                assert t >= warm
                bank, labels, _ = make_bank(cfg, "evaluation", env, int(rep), t + 1)
                np.testing.assert_array_equal(labels, perm)
                seed = int(np.random.SeedSequence(seed_words(cfg, "evaluation", env, int(rep), 100))
                           .generate_state(1, np.uint64)[0])
                replay = episode(library, prior, bank, perm, [0, t, t + 1], c, floor, G, seed, N=2)
                np.testing.assert_array_equal(replay["actions"], a2[row, :t + 1])
                mu, kappa = replay["states"][1, :2]
                counts = replay["counts"][1]
                empirical = np.array([np.cumsum(bank[:n, i])[-1] / n for i, n in enumerate(counts)])
                C = replay["coefficient"][1]
                deep = solve_plan(library, 10, mu[perm], kappa[perm], empirical[perm], C)
                assert not deep["used_fallback"]
                q2 = replay["q"][1].argmax(axis=1)
                q10 = perm[deep["allocations"].argmax(axis=1)]
                assert q2[0] == a2[row, t] and q10[0] == a10[row, t]
                leader = perm[np.argmax(mu[perm])]
                data.update(switch=True, pull=t + 1, deeper_pulls_optimal=q10[0] == 0,
                            new_first_arm=q10[0] not in q2, wrong_at_switch=leader == 1,
                            Z_at_switch=replay["Z"][1], optimal_mean=mu[0], inferior_mean=mu[1],
                            N2_optimal_plan_pulls=np.count_nonzero(q2 == 0),
                            N10_optimal_plan_pulls=np.count_nonzero(q10 == 0),
                            N2_late_optimal=np.mean(a2[row, -2000:] == 0),
                            N10_late_optimal=np.mean(a10[row, -2000:] == 0))
            results.append(data)
    assert len(results) == cfg["evaluation"]["replications"]
    return results


def main():
    cfg = json.loads((OUTPUT / "protocol.json").read_text())
    assert json.loads((OUTPUT / "progress.json").read_text())["status"] == "complete"
    with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("spawn")) as pool:
        parts = pool.map(audit_cell, [(cfg, env) for env in cfg["environments"]])
        rows = pd.DataFrame(row for part in parts for row in part)
    analysis = OUTPUT / "analysis"
    rows.to_csv(analysis / "first_switch_episodes.csv.gz", index=False)
    groups = []
    for region, mask in (("rho>1", rows.rho > 1), ("rho=1", rows.rho == 1), ("rho<1", rows.rho < 1)):
        region_rows = rows[mask]
        switches = region_rows[region_rows.switch]
        wrong_warm = region_rows[region_rows.wrong_after_warmup]
        for first_optimal in (True, False):
            for wrong_leader in (True, False):
                selected = switches[(switches.deeper_pulls_optimal == first_optimal)
                                    & (switches.wrong_at_switch == wrong_leader)]
                groups.append(dict(
                    region=region, runs=len(region_rows), switched=len(switches),
                    wrong_after_warmup=len(wrong_warm), wrong_warm_mean_Z=wrong_warm.warmup_Z.mean(),
                    wrong_warm_floor_fraction=wrong_warm.warmup_floor.mean(),
                    first_switch_to_optimal=first_optimal, wrong_leader_at_switch=wrong_leader,
                    count=len(selected), first_arm_absent_in_shallow_plan=int(selected.new_first_arm.eq(True).sum()),
                    median_first_switch=selected.pull.median(), mean_final_difference=selected.difference.mean(),
                    contribution_to_region=selected.difference.sum() / len(region_rows),
                ))
    pd.DataFrame(groups).to_csv(analysis / "first_switch_summary.csv", index=False)
    print(pd.DataFrame(groups).to_string(index=False))


if __name__ == "__main__":
    main()
