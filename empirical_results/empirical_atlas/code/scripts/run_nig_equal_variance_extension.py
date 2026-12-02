"""Densify the equal-variance slice of the NIG planning-horizon study."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from mpb.investigation.nig_article_study import (
    FIELDS, ROOT, atomic_json, digest, fingerprint, make_bank, seed_words, validate_episode,
)
from mpb.investigation.nig_depth5_grid81 import DEFAULT as PARENT, checkpoints
from mpb.nig.convex_depth5_native import episode as depth5
from mpb.nig.convex_depth_dp_native import episode as depth10
from mpb.nig.convex_depth_native import episode as depth3

HORIZONS = (2, 3, 5, 10)
N3 = ROOT / "results/nig_depth3_grid81/20261109_paired_N3"
N10 = ROOT / "results/nig_depth10_grid81/20261109_paired_N10"
OUT = ROOT / "empirical_study/NIG/NIG_plan_h/results/nig_equal_variance_extension/20261117"
LIBRARIES = {
    2: PARENT / "native/nig.dylib",
    3: PARENT / "native/nig_N2_reference.dylib",
    5: PARENT / "native/nig.dylib",
    10: N10 / "native/nig.dylib",
}
BACKENDS = {2: depth5, 3: depth3, 5: depth5, 10: depth10}


def design():
    parent, n3, n10 = (json.loads((source / "protocol.json").read_text())
                      for source in (PARENT, N3, N10))
    assert n3["parent_sha256"] == n10["parent_sha256"] == fingerprint(parent)
    assert n3["numpy_version"] == n10["numpy_version"] == np.__version__
    specs = (parent["policies"][0], n3["policy"], parent["policies"][1], n10["policy"])
    for horizon, spec in zip(HORIZONS, specs, strict=True):
        assert (spec["N"], spec["c"], spec["sigma_floor"], spec["G"]) == (horizon, 1.125, 0.625, 50)
    hashes = (parent["library_sha256"], n3["library_sha256"],
              parent["library_sha256"], n10["library_sha256"])
    for library, expected in zip(LIBRARIES.values(), hashes, strict=True):
        assert digest(library) == expected

    anchor_envs = sorted((e for e in parent["environments"] if e["rho"] == 1), key=lambda e: e["gap"])
    anchors = np.log([env["gap"] for env in anchor_envs])
    assert len(anchors) == 9
    bounds = np.r_[anchors[0], (anchors[:-1] + anchors[1:]) / 2, anchors[-1]]
    environments = []
    for i, anchor in enumerate(anchor_envs):
        assert (anchor["M"], anchor["variances"]) == (2, [1.0, 1.0])
        for fraction in (0.25, 0.5, 0.75):
            gap = float(np.exp(bounds[i] + fraction * (bounds[i + 1] - bounds[i])))
            env = {key: anchor[key] for key in ("family", "M", "rho", "variances", "prior")}
            env.update(theta=[gap / 2, -gap / 2], gap=gap, gap_stratum=anchor["gap"])
            env["truth_id"] = fingerprint(dict(study=OUT.name, environment=env))[:16]
            env["id"] = "nig_" + env["truth_id"]
            environments.append(env)
    all_gaps = sorted([e["gap"] for e in anchor_envs + environments])
    assert len(all_gaps) == 36 and np.min(np.diff(all_gaps)) > 1e-8
    assert all_gaps[0] == anchor_envs[0]["gap"] and all_gaps[-1] == anchor_envs[-1]["gap"]
    return dict(
        schema="nig-equal-variance-depth-extension-v1",
        question="Does the distribution of depth effects at equal variances persist on a finer gap grid?",
        hypothesis="The equal-variance depth effects are small compared with the changes in the unequal-variance regimes.",
        classification="Descriptive extension of the frozen planning-horizon grid. All added gaps chosen geometrically before evaluation.",
        design="Keep all nine equal-variance anchors. Bound their strata by logarithmic midpoints, clipped to the existing gap range. "
               "In each stratum add the 25th, 50th and 75th percentile of its log-gap interval. "
               "The optimal and inferior arm both have variance one, and means remain centered at zero.",
        comparison="Four environments per original gap stratum in each regime. Unequal-variance strata vary the ratio; "
                   "equal-variance strata use more finely spaced gaps. Descriptive fixed grids.",
        parent_protocol_sha256=fingerprint(parent),
        original_checkpoints_sha256=digest(N10 / "analysis/regret_checkpoints.npz"),
        formulation=n10["formulation"], source_sha256=digest(Path(__file__)), numpy_version=np.__version__,
        T=parent["T"], policies=list(specs), replications=parent["evaluation"]["replications"],
        randomness=dict(seed_base=20261117361, phases={"smoke": 1, "pilot": 2, "evaluation": 3},
                        pairing="One independent Gaussian reward bank and randomized labels per environment and replication, "
                                "shared across all four MPB policies with the same execution seed."),
        library_sha256=dict(zip(map(str, HORIZONS), hashes, strict=True)),
        libraries={str(horizon): str(source.relative_to(ROOT)) for horizon, source in LIBRARIES.items()},
        environments=environments,
        diagnostics=dict(late_window=2000, late_failure="At most 10% optimal-arm choices in the last 2,000 decisions."),
    )


def run_cell(config, out, env, phase, replications, horizon):
    folder = out / phase / env["id"]
    folder.mkdir(parents=True, exist_ok=True)
    raw, receipt = folder / "episodes.npz", folder / "complete.json"
    protocol_hash = fingerprint(config)
    if receipt.exists():
        result = json.loads(receipt.read_text())
        assert result["protocol_sha256"] == protocol_hash and result["sha256"] == digest(raw)
        assert result["replications"] == replications and result["T"] == horizon
        return result

    started = perf_counter()
    cp = checkpoints(horizon)
    prior = np.array([env["prior"][key] for key in FIELDS])
    banks, permutations, seeds = [], [], []
    stored_keys = ("counts", "states", "q", "Z", "coefficient", "objective", "decision_seconds",
                   "simulation_seconds", "decision_calls", "solver_fallbacks")
    episodes = {key: [] for key in ("action_bits", "final_regret", *stored_keys)}
    for rep in range(replications):
        bank, perm, recipe = make_bank(config, phase, env, rep, horizon)
        words = seed_words(config, phase, env, rep, 100)
        seed = int(np.random.SeedSequence(words).generate_state(1, np.uint64)[0])
        banks.append(recipe["sha256"])
        permutations.append(perm)
        seeds.append(seed)
        paired = []
        for spec in config["policies"]:
            N = spec["N"]
            episode = BACKENDS[N](LIBRARIES[N], prior, bank, perm, cp, spec["c"], spec["sigma_floor"],
                                  spec["G"], seed, N=N)
            episode["final_regret"] = validate_episode(episode, env, bank, perm, spec, spec["G"])
            episode["action_bits"] = np.packbits(episode["actions"], bitorder="little")
            paired.append(episode)
        warm = int(np.searchsorted(cp, 100))
        for episode in paired[1:]:
            np.testing.assert_array_equal(paired[0]["states"][warm], episode["states"][warm])
        for key in episodes:
            episodes[key].append([e[key] for e in paired] if key != "q" else np.concatenate([e[key] for e in paired], axis=1))

    arrays = {key: np.asarray(value) for key, value in episodes.items()}
    arrays.update(T=horizon, checkpoints=cp, replication_ids=np.arange(replications), horizons=HORIZONS,
                  bank_sha256=np.asarray(banks), permutations=np.stack(permutations), native_seed=np.asarray(seeds, dtype=np.uint64))
    temp = raw.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    with np.load(temp, allow_pickle=False) as checked:
        for key, array in arrays.items():
            assert checked[key].dtype == np.asarray(array).dtype and checked[key].tobytes() == np.asarray(array).tobytes()
        actions = np.unpackbits(checked["action_bits"], count=horizon, axis=-1, bitorder="little")
        np.testing.assert_allclose(actions.sum(axis=-1) * env["gap"], checked["final_regret"], atol=1e-10, rtol=0)
    temp.replace(raw)
    result = dict(environment=env["id"], replications=replications, T=horizon, protocol_sha256=protocol_hash,
                  sha256=digest(raw), bytes=raw.stat().st_size, seconds=perf_counter() - started)
    atomic_json(receipt, result)
    return result


def bridge(config):
    parent = json.loads((PARENT / "protocol.json").read_text())
    horizon = config["T"]
    with np.load(N10 / "analysis/regret_checkpoints.npz", allow_pickle=False) as saved:
        envs, regret, cp = saved["environments"], saved["regret"], saved["checkpoints"]
        for index in (0, 4, 8):
            env = [e for e in parent["environments"] if e["rho"] == 1][index]
            cell = list(envs).index(env["id"])
            bank, perm, _ = make_bank(parent, "evaluation", env, 0, horizon)
            seed = int(np.random.SeedSequence(seed_words(parent, "evaluation", env, 0, 100))
                       .generate_state(1, np.uint64)[0])
            prior = np.array([env["prior"][key] for key in FIELDS])
            for i, spec in enumerate(config["policies"]):
                N = spec["N"]
                result = BACKENDS[N](LIBRARIES[N], prior, bank, perm, cp, spec["c"], spec["sigma_floor"],
                                     spec["G"], seed, N=N)
                np.testing.assert_allclose(env["gap"] * result["counts"][:, 1], regret[cell, 0, i], atol=1e-10, rtol=0)


def run(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = design()
        path = out / "protocol.json"
        if path.exists():
            assert json.loads(path.read_text()) == config
        else:
            atomic_json(path, config)
            shutil.copy2(__file__, out / "runner.py")
        gate = out / "preflight.json"
        environments = config["environments"]
        total = len(environments) * config["replications"]
        if not gate.exists():
            bridge(config)
            pilot = []
            for env in (environments[0], environments[len(environments)//2], environments[-1]):
                run_cell(config, out, env, "smoke", 2, 150)
                pilot.append(run_cell(config, out, env, "pilot", 8, config["T"]))
            space = int(1.5 * total * max(row["bytes"] for row in pilot) / 8)
            assert shutil.disk_usage(out).free > space + 512 * 1024**2
            minutes = 1.5 * total * np.mean([row["seconds"] for row in pilot]) / 8 / workers / 60
            atomic_json(gate, dict(old_grid_bridge="passed", smoke_and_pilot_roundtrip="passed",
                                   estimated_bytes=space, estimated_wall_minutes=minutes))
            print(gate.read_text(), flush=True)

        status = out / "progress.json"
        done = []
        started = perf_counter()
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(run_cell, config, out, env, "evaluation",
                                       config["replications"], config["T"]) for env in environments]
                for future in as_completed(futures):
                    done.append(future.result()["environment"])
                    atomic_json(status, dict(status="running", completed=len(done), total=len(environments), environments=done))
                    print(f"{len(done)}/{len(environments)} equal-variance environments", flush=True)
        except BaseException as error:
            atomic_json(status, dict(status="failed", completed=len(done), environments=done, error=repr(error)))
            raise
        atomic_json(status, dict(status="complete", completed=len(done), environments=done,
                                 paired_replications=total, elapsed_seconds=perf_counter() - started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.output.resolve(), args.workers)
