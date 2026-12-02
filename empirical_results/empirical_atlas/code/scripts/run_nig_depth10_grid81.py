"""Run the guarded NIG N=10 planner on all archived evaluation draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
from pathlib import Path
import shutil
from time import perf_counter

from run_nig_depth3_grid81 import (
    PARENT, atomic_json, checkpoints, digest, fingerprint, make_bank, np, open_raw,
    receipt_read, receipt_write, seed_words, unpack_arrays, validate_episode, verify, write_block,
)
from mpb.nig import convex_depth_dp_native as planner


OUTPUT = PARENT.parents[1] / "nig_depth10_grid81" / "20261109_paired_N10"
SCRIPT = Path(__file__).resolve()


def freeze(out, parent):
    files = [
        SCRIPT, SCRIPT.with_name("run_nig_depth3_grid81.py"), Path(planner.__file__), planner.SOURCE,
        planner.SOURCE.with_name("exact_n2_study.cpp"),
    ]
    snapshot = out / "source_snapshot"
    library = out / "native/nig.dylib"
    target = out / "protocol.json"
    if not target.exists():
        command = planner.compile_backend(library)
        snapshot.mkdir(exist_ok=True)
        for source in files:
            shutil.copy2(source, snapshot / source.name)
        atomic_json(out / "build.json", dict(command=command))
    cfg = dict(
        schema="nig-grid81-paired-n10-v1", parent=str(PARENT), parent_sha256=fingerprint(parent),
        parent_selection_sha256=digest(PARENT / "selection.json"), library_sha256=digest(library),
        sources={p.name: digest(p) for p in files}, numpy_version=np.__version__,
        T=parent["T"], evaluation=parent["evaluation"], randomness=parent["randomness"],
        environments=parent["environments"], policy=dict(parent["policies"][0], name="MPB_N10", N=10),
        formulation="Fully relaxed adaptive NIG with empirical reward predictions, frozen real-state leader scale, and largest-first-allocation execution.",
        solver="Convexity-guarded vertex optimization by rounded-value dynamic programming; same lexicographically first maximum as the ascending-mask selector. Original constrained multistart IPOPT fallback.",
        inference=dict(
            primary="Equal-cell mean paired N10 minus N5 at T=20000 among all cells with rho>1. Two-sided 95% stratified paired bootstrap interval.",
            hypothesis="N=10 may further lower final pseudo-regret relative to N=5 when the inferior arm is noisier.",
            secondary="Other variance regions and full grid, N10 versus N2, N3 and TS, with Holm adjustment across cells separately by comparison.",
            bootstrap_seed=20261109101, bootstrap_draws=4000,
            scope="Retrospective depth extension using the same saved evaluation draws and transferred N=2 tuning.",
        ),
    )
    for source in files:
        assert digest(snapshot / source.name) == cfg["sources"][source.name]
    if target.exists():
        assert json.loads(target.read_text()) == cfg
    else:
        atomic_json(target, cfg)
    return cfg


def episode(library, cfg, env, rep, phase, cp, spec, archived=None):
    bank, perm, recipe = make_bank(cfg, phase, env, rep, int(cp[-1]))
    words = seed_words(cfg, phase, env, rep, 100)
    seed = int(np.random.SeedSequence(words).generate_state(1, np.uint64)[0])
    if archived is not None:
        receipt, block, row = archived
        assert receipt["replication"] == rep and receipt["bank"] == recipe
        for policy in receipt["policies"][:2]:
            assert policy["seed_words"] == words and policy["native_seed"] == seed
        np.testing.assert_array_equal(block["permutations"][row], perm)
    prior = np.array([env["prior"][key] for key in ("mu_0", "kappa_0", "alpha_0", "beta_0")])
    result = planner.episode(library, prior, bank, perm, cp, spec["c"], spec["sigma_floor"],
                             spec["G"], seed, N=spec["N"])
    result["final_regret"] = validate_episode(result, env, bank, perm, spec, spec["G"])
    result["permutations"] = perm
    if archived is not None:
        warmup = np.searchsorted(cp, 2 * spec["G"])
        np.testing.assert_array_equal(result["states"][warmup], block["p1_states"][row, warmup])
    return result


def preflight(out, cfg, workers):
    start = perf_counter()
    library = out / "native/nig.dylib"
    T = cfg["T"]
    cp = checkpoints(T)
    pilot_sizes, times = [], []
    for env in cfg["environments"]:
        if env["gap"] != .1 or not np.isclose(env["rho"], [1 / 9, 1, 9]).any():
            continue
        original = PARENT / "evaluation/raw" / env["id"] / "0000.npz.zst"
        receipt = receipt_read(original.with_suffix(".json.gz"))
        assert digest(original) == receipt["raw_sha256"]
        with open_raw(original) as z:
            reference = unpack_arrays(z)
        bridge = episode(library, cfg, env, 0, "evaluation", cp, receipt["specs"][1],
                         (receipt["recipes"][0], reference, 0))
        for key, value in bridge.items():
            if key in ("decision_seconds", "simulation_seconds"):
                continue
            if key == "actions":
                expected = np.unpackbits(reference["p1_action_bits"][0], count=T, bitorder="little")
            elif key == "observations":
                expected = reference[key]
            elif key == "permutations":
                expected = reference[key][0]
            elif key == "final_regret":
                expected = reference[key][0, 1]
            else:
                expected = reference[f"p1_{key}"][0]
            np.testing.assert_array_equal(value, expected)

        smoke = episode(library, cfg, env, 0, "smoke", checkpoints(150), cfg["policy"])
        before = perf_counter()
        pilot = [episode(library, cfg, env, rep, "pilot", cp, cfg["policy"]) for rep in range(8)]
        times.append((perf_counter() - before) / len(pilot))
        for phase, episodes in [("smoke", [smoke]), ("pilot", pilot)]:
            raw = out / phase / "raw" / env["id"] / "0000.npz.zst"
            written = write_block(raw, episodes, range(len(episodes)))
            with open_raw(raw) as z:
                loaded = unpack_arrays(z)
            for key, array in written.items():
                assert loaded[key].dtype == array.dtype and loaded[key].tobytes() == array.tobytes()
            np.testing.assert_array_equal(np.unpackbits(loaded["action_bits"], count=len(episodes[0]["actions"]),
                                                       axis=1, bitorder="little"),
                                          np.stack([result["actions"] for result in episodes]))
            if phase == "pilot":
                pilot_sizes.append(raw.stat().st_size / len(episodes))
    assert len(times) == 3
    total = len(cfg["environments"]) * cfg["evaluation"]["replications"]
    required = int(total * max(pilot_sizes) * 1.5)
    available = shutil.disk_usage(out).free
    result = dict(status="passed" if available > required + 512 * 1024**2 else "insufficient_disk",
                  n5_bridge_exact=True, replay_and_roundtrip_verified=True, evaluation_bytes_estimate=required,
                  available_bytes=available, estimated_minutes=np.mean(times) * total / workers / 60 * 1.5,
                  preflight_seconds=perf_counter() - start)
    atomic_json(out / "preflight.json", result)
    print(json.dumps(result), flush=True)
    return result


def run_environment(out, cfg, env):
    eid = env["id"]
    cp = checkpoints(cfg["T"])
    library = out / "native/nig.dylib"
    size = cfg["evaluation"]["block_size"]
    protocol_hash = fingerprint(cfg)
    for first in range(0, cfg["evaluation"]["replications"], size):
        filename = f"{first:04d}.npz.zst"
        original = PARENT / "evaluation/raw" / eid / filename
        raw = out / "evaluation/raw" / eid / filename
        receipt = raw.with_suffix(".json.gz")
        archived = receipt_read(original.with_suffix(".json.gz"))
        assert archived["protocol_sha256"] == cfg["parent_sha256"]
        assert archived["selection_sha256"] == cfg["parent_selection_sha256"]
        assert archived["raw_sha256"] == digest(original)
        if receipt.exists():
            saved = receipt_read(receipt)
            assert saved["protocol_sha256"] == protocol_hash and saved["raw_sha256"] == digest(raw)
            assert saved["parent_raw_sha256"] == archived["raw_sha256"]
            continue
        with open_raw(original) as z:
            block = unpack_arrays(z)
        reps = block["replication_ids"]
        np.testing.assert_array_equal(reps, np.arange(first, first + size))
        np.testing.assert_array_equal(block["observations"], cp)
        results = [
            episode(library, cfg, env, int(rep), "evaluation", cp, cfg["policy"], (recipe, block, row))
            for row, (rep, recipe) in enumerate(zip(reps, archived["recipes"], strict=True))
        ]
        write_block(raw, results, reps)
        receipt_write(receipt, dict(environment=eid, first_replication=first, replications=len(results),
                                    protocol_sha256=protocol_hash, raw_sha256=digest(raw),
                                    parent_raw_sha256=archived["raw_sha256"], pairing_verified=True,
                                    episode_replay_verified=True))
    return eid


def run(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = freeze(out, verify(PARENT))
        gate_path = out / "preflight.json"
        gate = json.loads(gate_path.read_text()) if gate_path.exists() else preflight(out, cfg, workers)
        if gate["status"] != "passed":
            raise RuntimeError(f"Resource preflight failed: {gate}")
        started = perf_counter()
        progress = out / "progress.json"
        done = []
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                pending = [pool.submit(run_environment, out, cfg, env) for env in cfg["environments"]]
                for result in as_completed(pending):
                    done.append(result.result())
                    atomic_json(progress, dict(status="running", completed=len(done), environments=done))
                    if len(done) % 9 == 0:
                        print(f"Completed {len(done)}/{len(pending)} environments", flush=True)
        except BaseException as error:
            atomic_json(progress, dict(status="failed", completed=len(done), environments=done, error=repr(error)))
            raise
        atomic_json(progress, dict(status="complete", completed=len(done), environments=done,
                                   elapsed_seconds=perf_counter() - started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.output.resolve(), args.workers)
