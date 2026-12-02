"""Add N=3 to the frozen two-arm NIG grid on the original evaluation draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from mpb.investigation.nig_article_study import atomic_json, digest, fingerprint, make_bank, seed_words, validate_episode
from mpb.investigation.nig_depth5_grid81 import DEFAULT as PARENT, checkpoints, open_raw, verify
from mpb.investigation.nig_fine_floor import pack_arrays, unpack_arrays
from mpb.investigation.nig_joint_tuning import receipt_read, receipt_write
from mpb.nig.convex_depth_native import episode


OUTPUT = PARENT.parents[1] / "nig_depth3_grid81" / "20261109_paired_N3"
LIBRARY = PARENT / "native/nig_N2_reference.dylib"
SCRIPT = Path(__file__).resolve()


def protocol(parent):
    return dict(
        schema="nig-grid81-paired-n3-v1", parent=str(PARENT),
        parent_sha256=fingerprint(parent), parent_selection_sha256=digest(PARENT / "selection.json"),
        native_library=str(LIBRARY), library_sha256=digest(LIBRARY), runner_sha256=digest(SCRIPT),
        numpy_version=np.__version__, T=parent["T"], evaluation=parent["evaluation"],
        environments=parent["environments"], randomness=parent["randomness"],
        policy=dict(parent["policies"][0], name="MPB_N3", N=3),
        comparators=parent["policies"], formulation=parent["formulation"],
        solver="Existing N2/N3 backend in the parent source snapshot; guarded full 8-vertex enumeration with strict ascending-mask selector and original constrained IPOPT fallback.",
        inference=dict(
            hypothesis="N=3 may lower final pseudo-regret relative to N=2 and N=5 in the noisier-inferior regime.",
            primary="Equal-cell paired mean contrasts N3-N2 and N3-N5 at T=20000 for all rho>1 cells. Report pointwise 95% paired stratified bootstrap intervals and simultaneous Bonferroni intervals for these two contrasts.",
            secondary="N3-TS, full grid and remaining variance regions; final cell contrasts use Holm adjustment separately for each comparator. Include paired ties and wins, tails, action/belief and cost diagnostics.",
            bootstrap_seed=20261109031, bootstrap_draws=4000,
            scope="Retrospective extension of the complete existing grid on identical evaluation draws, fixed transferred N2 tuning.",
        ),
    )


def simulate(parent, env, rep, phase, spec, cp, archive=None):
    T = int(cp[-1])
    bank, perm, recipe = make_bank(parent, phase, env, rep, T)
    words = seed_words(parent, phase, env, rep, 100)
    seed = int(np.random.SeedSequence(words).generate_state(1, np.uint64)[0])
    if archive is not None:
        expected, expected_perm, _ = archive
        assert rep == expected["replication"] and recipe == expected["bank"]
        for policy in expected["policies"][:2]:
            assert words == policy["seed_words"] and seed == policy["native_seed"]
        np.testing.assert_array_equal(perm, expected_perm)
    prior = np.array([env["prior"][key] for key in ("mu_0", "kappa_0", "alpha_0", "beta_0")])
    result = episode(LIBRARY, prior, bank, perm, cp, spec["c"], spec["sigma_floor"],
                     spec["G"], seed, N=spec["N"])
    result["final_regret"] = validate_episode(result, env, bank, perm, spec, spec["G"])
    result["permutations"] = perm
    if archive is not None:
        warmup = np.searchsorted(cp, 2 * spec["G"])
        np.testing.assert_array_equal(result["states"][warmup], archive[2][warmup])
    return result


def write_block(raw, episodes, reps):
    arrays = dict(observations=episodes[0]["observations"], replication_ids=np.array(reps))
    for key in episodes[0]:
        if key == "observations":
            continue
        values = np.stack([run[key] for run in episodes])
        if key == "actions":
            arrays["action_bits"] = np.packbits(values, axis=1, bitorder="little")
        else:
            arrays[key] = values
    stream = io.BytesIO()
    np.savez(stream, **pack_arrays(arrays))
    body = subprocess.run(["zstd", "-q", "-3", "-c"], input=stream.getvalue(),
                          capture_output=True, check=True).stdout
    raw.parent.mkdir(parents=True, exist_ok=True)
    temporary = raw.with_suffix(".tmp")
    temporary.write_bytes(body)
    temporary.replace(raw)
    return arrays


def preflight(parent, cfg, out, workers):
    started = perf_counter()
    spec = cfg["policy"]
    cells = [env for env in cfg["environments"] if env["gap"] == .10
             and any(np.isclose(env["rho"], v) for v in (1 / 9, 1, 9))]
    saved = []
    for env in cells:
        cp = checkpoints(cfg["T"])
        # Verify the N=2 build against the archived implementation on identical full episodes.
        archive = PARENT / "evaluation/raw" / env["id"] / "0000.npz.zst"
        receipt = receipt_read(archive.with_suffix(".json.gz"))
        with open_raw(archive) as stored:
            reference = unpack_arrays(stored)
        paired = (receipt["recipes"][0], reference["permutations"][0], reference["p0_states"][0])
        bridge = simulate(parent, env, 0, "evaluation", parent["policies"][0], cp, paired)
        for key, value in bridge.items():
            if key == "actions":
                expected = np.unpackbits(reference["p0_action_bits"][0], count=cfg["T"], bitorder="little")
            elif key in ("observations", "permutations"):
                expected = reference[key] if key == "observations" else reference[key][0]
            elif key == "final_regret":
                expected = reference[key][0, 0]
            elif key in ("decision_seconds", "simulation_seconds"):
                continue
            else:
                expected = reference[f"p0_{key}"][0]
            np.testing.assert_array_equal(value, expected)
        smoke = simulate(parent, env, 0, "smoke", spec, checkpoints(150))
        pilot = [simulate(parent, env, rep, "pilot", spec, cp) for rep in range(8)]
        for label, episodes in [("smoke", [smoke]), ("pilot", pilot)]:
            raw = out / label / "raw" / env["id"] / "0000.npz.zst"
            arrays = write_block(raw, episodes, range(len(episodes)))
            with open_raw(raw) as stored:
                restored = unpack_arrays(stored)
            for key, value in arrays.items():
                assert restored[key].dtype == value.dtype and restored[key].tobytes() == value.tobytes()
            np.testing.assert_array_equal(
                np.unpackbits(restored["action_bits"], count=len(episodes[0]["actions"]),
                              axis=1, bitorder="little"),
                np.stack([run["actions"] for run in episodes]),
            )
            if label == "pilot":
                saved.append(raw.stat().st_size)
    count = len(cfg["environments"]) * cfg["evaluation"]["replications"]
    estimate = int(max(saved) / 8 * count * 1.5)
    free = shutil.disk_usage(out).free
    gate = dict(status="passed" if free > estimate + 512 * 1024**2 else "insufficient_disk",
                n2_bridge_exact=True, independent_smoke_and_pilot_replayed=True,
                estimated_bytes=estimate, free_bytes=free,
                estimated_minutes=(perf_counter() - started) / 24 * count / workers / 60 * 1.5)
    atomic_json(out / "preflight.json", gate)
    print(json.dumps(gate), flush=True)
    return gate


def run_environment(parent, cfg, out, env):
    eid = env["id"]
    cp = checkpoints(cfg["T"])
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
        with open_raw(original) as stored:
            base = unpack_arrays(stored)
        reps = base["replication_ids"]
        np.testing.assert_array_equal(reps, np.arange(first, first + size))
        np.testing.assert_array_equal(cp, base["observations"])
        episodes = [
            simulate(parent, env, int(rep), "evaluation", cfg["policy"], cp,
                     (recipe, base["permutations"][i], base["p0_states"][i]))
            for i, (rep, recipe) in enumerate(zip(reps, archived["recipes"], strict=True))
        ]
        write_block(raw, episodes, reps)
        receipt_write(receipt, dict(environment=eid, first_replication=first, replications=size,
                                    protocol_sha256=protocol_hash, raw_sha256=digest(raw),
                                    parent_raw_sha256=archived["raw_sha256"],
                                    pairing_verified=True, episode_replay_verified=True))
    return eid


def run(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        parent = verify(PARENT)
        cfg = protocol(parent)
        target = out / "protocol.json"
        if target.exists():
            assert json.loads(target.read_text()) == cfg
        else:
            shutil.copy2(SCRIPT, out / "runner.py")
            atomic_json(target, cfg)
        gate_path = out / "preflight.json"
        gate = json.loads(gate_path.read_text()) if gate_path.exists() else preflight(parent, cfg, out, workers)
        if gate["status"] != "passed":
            raise RuntimeError(f"Resource preflight failed: {gate}")
        started = perf_counter()
        progress = out / "progress.json"
        done = []
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                pending = [pool.submit(run_environment, parent, cfg, out, env) for env in cfg["environments"]]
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
