"""Fixed-policy continuation of the 108-cell NIG depth study to T=200000.

All five policies use the historical per-cell evaluation seed domain. Existing
20k action histories, posterior states and preterminal planning diagnostics are
verified exactly before each long episode is accepted. The 27 added cells have
no historical TS episode; their TS baseline uses the historical purpose 999.
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import fcntl
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from mpb.investigation.nig_article_study import ROOT, FIELDS, atomic_json, digest, fingerprint, make_bank, seed_words, validate_episode
from mpb.investigation.nig_depth5_grid81 import DEFAULT as PARENT, checkpoints as old_checkpoints
from mpb.investigation.nig_fine_floor import pack_arrays, unpack_arrays
from mpb.investigation.nig_grid81_retuning import open_raw
from mpb.investigation.nig_joint_tuning import receipt_read, receipt_write
from mpb.nig.convex_depth5_native import episode as enumeration
from mpb.nig.convex_depth_native import episode as depth3
from mpb.nig.convex_depth_dp_native import episode as depth10
from mpb.nig.exact_n2_native import episode as thompson

N3 = ROOT / "results/nig_depth3_grid81/20261109_paired_N3"
N10 = ROOT / "results/nig_depth10_grid81/20261109_paired_N10"
EXTRA = ROOT / "empirical_study/NIG/NIG_plan_h/results/nig_equal_variance_extension/20261117"
OUT = ROOT / "empirical_study/NIG/NIG_plan_h/results/nig_depth_long/20261119_T200000_R1024"
HORIZONS = (2, 3, 5, 10)
POLICIES = [dict(name=f"MPB_N{n}", N=n, c=1.125, sigma_floor=.625, G=50) for n in HORIZONS]
POLICIES.append(dict(name="TS", N=0, c=0., sigma_floor=.625, G=0))


def read(path):
    return json.loads(Path(path).read_text())


def write_packed(path, arrays):
    stream = io.BytesIO()
    np.savez(stream, **pack_arrays(arrays))
    body = subprocess.run(["zstd", "-q", "-3", "-c"], input=stream.getvalue(), capture_output=True, check=True).stdout
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(body)
    temporary.replace(path)
    with open_raw(path) as stored:
        restored = unpack_arrays(stored)
    for name, array in arrays.items():
        assert restored[name].dtype == np.asarray(array).dtype and restored[name].shape == np.asarray(array).shape
        assert restored[name].tobytes() == np.asarray(array).tobytes(), name


def checkpoints(T=200000):
    if T < 20000:
        return np.array(sorted({0, 100, 101, 110, 120, T-1, T}), np.int32)
    points = set(old_checkpoints(20000).tolist())
    points.update(int(round(t)) for t in np.geomspace(20000, T, 28))
    for t in [20000, 50000, 100000, 200000]:
        if t <= T:
            points.update([t-2000, t-1, t])
    return np.array(sorted(t for t in points if t <= T), np.int32)


def prepare(out=OUT):
    out = Path(out)
    if (out / "protocol.json").exists():
        return verify(out)
    parent, third, tenth, extra = [read(p / "protocol.json") for p in [PARENT, N3, N10, EXTRA]]
    assert fingerprint(parent) == third["parent_sha256"] == tenth["parent_sha256"] == extra["parent_protocol_sha256"]
    assert extra["replications"] == parent["evaluation"]["replications"] == 1024
    environments = [dict(e, source_group="original81") for e in parent["environments"]]
    environments += [dict(e, source_group="added27") for e in extra["environments"]]
    assert len(environments) == len({e["id"] for e in environments}) == 108
    library_sources = {"enumeration": PARENT / "native/nig.dylib", "reference": PARENT / "native/nig_N2_reference.dylib", "depth10": N10 / "native/nig.dylib"}
    expected = dict(enumeration=parent["library_sha256"], reference=parent["original_N2_library_sha256"], depth10=tenth["library_sha256"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "native").mkdir(exist_ok=True)
    for name, source in library_sources.items():
        assert digest(source) == expected[name]
        shutil.copy2(source, out / "native" / f"{name}.dylib")
    sources = read(PARENT / "source_manifest.json")
    for name, sha in tenth["sources"].items():
        options = [ROOT/name, ROOT/"scripts"/name, ROOT/"src/mpb/nig"/name, ROOT/"src/mpb/nig/native"/name]
        actual = next(path for path in options if path.is_file())
        sources[str(actual.relative_to(ROOT))] = sha
    for rel, sha in sources.items():
        assert digest(ROOT / rel) == sha, rel
        target = out / "source_snapshot" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, target)
    cfg = dict(schema="nig-depth-long-v1", date="2026-11-19", T=200000, replications=1024,
        question="Do the existing planning-depth effects persist, accumulate or disappear between 20000 and 200000 decisions?",
        hypotheses=["Noisy-optimal and noisy-inferior regimes may have different depth effects and recovery.", "An early depth effect may be a fixed offset or continue changing after 20k.", "Deeper planning may have a tail-risk or computational cost without an overall benefit."],
        classification="Paired continuation of existing evaluation trajectories; fixed historical environments and N2-transferred tuning. No new calibration, sample-size adaptation or policy selection.",
        environments=environments, evaluation_ids=[e["id"] for e in environments],
        policies=POLICIES, evaluation=dict(replications=1024, block_size=8, reporting_times=[20000,50000,100000,200000]),
        initialization="MPB: 50 real observations per arm, included in T and regret. TS: no forced warm-up.",
        prior=parent["prior"], formulation=parent["formulation"],
        randomness_by_group=dict(original81=parent["randomness"], added27=extra["randomness"]),
        pairing="Own-pull-count-indexed shared PCG64 arm stacks and shared randomized labels. MPB purpose100; TS purpose999. Replication IDs0..1023 unchanged. Original and added cells retain distinct historical seed schemes.",
        prefix_verification="Every stored 20k action bit, posterior state, count and available mechanism counter must match; all preterminal plans/objectives/C/Z/fallback flags must match. Compare states at20k but omit terminal20k plans, which were undefined in short runs. Original81 includes TS; added27 has four existing MPBs and a new TS baseline.",
        checkpoints=checkpoints().tolist(),
        diagnostics="All historical 20k checkpoints retained; geometric later checkpoints plus reporting times, preceding decisions and last2000 windows. Exact full action paths bit-packed; no float precision reduction. Recovery times are checkpoint-censored; raw reward recipes permit replay.",
        inference=dict(bootstrap_seed=20261119211, bootstrap_draws=2000,
            primary="At200k, N3/N5/N10-minus-N2 cell mean effects, Holm over108*3=324 tests. Each MPB-minus-TS family separate; earlier reporting times separate descriptive families.",
            regional="Stratified paired bootstrap conditional on fixed cells; report original81, expanded108 and each variance regime separately. Expanded108 equally weights36 cells in each regime; original81 has9 equal-variance cells. Do not compare different weighting schemes as a time effect.",
            outcomes="Cumulative pseudo-regret, regret accrued after20k and its paired differences, marginal medians, six quantiles, ES90, paired win/tie rates, late failure, recovery, actions, beliefs, exploration and runtime.",
            scope="No Nash metrics. The environment grid and N2 calibration remain historical and conditional; no claim of a universally optimal N."),
        source_sha256=fingerprint(sources), library_sha256=expected,
        parent_protocol_sha256={str(p.relative_to(ROOT)):digest(p / "protocol.json") for p in [PARENT,N3,N10,EXTRA]},
        storage=dict(format="Float64 named-array-deduplicated NPZ compressed as a whole Zstandard stream; exact packed actions and seed recipes", reserve_bytes=2*1024**3, analysis_reserve_bytes=1024**3),
        prefix_T=20000, smoke_T=150, benchmark_replications=8)
    atomic_json(out / "source_manifest.json", sources)
    atomic_json(out / "protocol.json", cfg)
    atomic_json(out / "source_snapshot/protocol.json", cfg)
    atomic_json(out / "selection.json", dict(selected=POLICIES[3], reference=POLICIES[0], evaluation_specs=POLICIES,
        selected_before_evaluation=True, selection="N10 is a named contrast, not a selected winner. All four horizons and TS are retained.", protocol_sha256=fingerprint(cfg)))
    return verify(out)


def verify(out=OUT):
    out = Path(out)
    cfg = read(out / "protocol.json")
    assert cfg == read(out / "source_snapshot/protocol.json")
    manifest = read(out / "source_manifest.json")
    assert fingerprint(manifest) == cfg["source_sha256"]
    for rel, sha in manifest.items():
        assert digest(ROOT / rel) == digest(out / "source_snapshot" / rel) == sha, rel
    for name, sha in cfg["library_sha256"].items():
        assert digest(out / "native" / f"{name}.dylib") == sha
    for rel, sha in cfg["parent_protocol_sha256"].items():
        assert digest(ROOT / rel / "protocol.json") == sha
    return cfg


PREFIX_KEYS = ("action_bits", "counts", "states", "q", "objective", "coefficient", "Z", "mechanism_counts", "fallback_at_checkpoint")


def prepare_prefixes(cfg, out=OUT, workers=1, only_environment=None):
    out = Path(out)
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(prepare_prefixes,cfg,out,1,env) for env in cfg["environments"]]
            for index,future in enumerate(as_completed(futures),1):
                future.result()
                print(json.dumps(dict(prefix_cells=index,total=108)),flush=True)
        return
    fp = fingerprint(cfg)
    parent_hashes = {p:fingerprint(read(p/"protocol.json")) for p in [PARENT,N3,N10,EXTRA]}
    environments = [only_environment] if only_environment is not None else cfg["environments"]
    for index, env in enumerate(environments):
        eid = env["id"]
        done = out / "prefix" / eid / "complete.json"
        if done.exists():
            assert read(done)["protocol_sha256"] == fp
            continue
        origin = []
        if env["source_group"] == "added27":
            source = EXTRA / "evaluation" / eid / "episodes.npz"
            receipt = read(source.parent / "complete.json")
            assert digest(source) == receipt["sha256"] and receipt["protocol_sha256"] == parent_hashes[EXTRA]
            with np.load(source) as stored:
                extra_arrays = {key:stored[key] for key in stored.files}
            origin.append(dict(path=str(source.relative_to(ROOT)), sha256=digest(source)))
        for first in range(0, 1024, 8):
            path = out / "prefix" / eid / f"{first:04d}.npz.zst"
            arrays = dict(replication_ids=np.arange(first,first+8), observations=old_checkpoints(20000))
            if env["source_group"] == "original81":
                for parent, mappings in [(PARENT,[(0,"p0_"),(2,"p1_"),(4,"p2_")]),(N3,[(1,"")]),(N10,[(3,"")])]:
                    source = parent / "evaluation/raw" / eid / f"{first:04d}.npz.zst"
                    receipt = receipt_read(source.with_suffix(".json.gz"))
                    assert digest(source) == receipt["raw_sha256"] and receipt["protocol_sha256"] == parent_hashes[parent]
                    with open_raw(source) as stored:
                        original = unpack_arrays(stored)
                    np.testing.assert_array_equal(original["observations"], arrays["observations"])
                    np.testing.assert_array_equal(original["replication_ids"], arrays["replication_ids"])
                    for p, prefix in mappings:
                        for key in PREFIX_KEYS:
                            if prefix+key in original:
                                arrays[f"p{p}_"+key] = original[prefix+key]
                    if parent == PARENT:
                        arrays["permutations"] = original["permutations"]
                        arrays["bank_sha256"] = np.array([r["bank"]["sha256"] for r in receipt["recipes"]])
                    origin.append(dict(path=str(source.relative_to(ROOT)), sha256=receipt["raw_sha256"]))
            else:
                original = extra_arrays
                arrays["permutations"] = original["permutations"][first:first+8]
                arrays["bank_sha256"] = original["bank_sha256"][first:first+8]
                start = 0
                for p, N in enumerate(HORIZONS):
                    for key in PREFIX_KEYS:
                        if key not in original:
                            continue
                        arrays[f"p{p}_"+key] = original[key][first:first+8,:,start:start+N] if key=="q" else original[key][first:first+8,p]
                    start += N
            write_packed(path, arrays)
            receipt_write(path.with_suffix(".json.gz"), dict(protocol_sha256=fp, sha256=digest(path), first=first, count=8))
        atomic_json(done, dict(status="verified", environment=eid, protocol_sha256=fp, replications=1024, source_files=origin))
        if only_environment is None:
            print(json.dumps(dict(prefix_cells=index+1,total=108)), flush=True)


def assert_prefix(a, reference, p, row):
    """The terminal posterior is defined; a short-run terminal plan is not."""
    cp = reference["observations"]
    positions = np.searchsorted(a["observations"], cp)
    np.testing.assert_array_equal(a["observations"][positions], cp)
    np.testing.assert_array_equal(np.packbits(a["actions"][:20000],bitorder="little"), reference[f"p{p}_action_bits"][row])
    for key in PREFIX_KEYS[1:]:
        if f"p{p}_"+key not in reference:
            continue
        actual = a[key][positions]
        expected = reference[f"p{p}_"+key][row]
        if key in ["q","objective","coefficient","Z","fallback_at_checkpoint"]:
            actual, expected = actual[:-1], expected[:-1]
        np.testing.assert_array_equal(actual, expected, err_msg=f"policy{p} prefix {key}")


def run_block(payload):
    out, cfg, eid, first, count, phase, T = payload
    out = Path(out)
    raw = out / phase / "raw" / eid / f"{first:04d}.npz.zst"
    receipt = raw.with_suffix(".json.gz")
    if receipt.exists():
        record = receipt_read(receipt)
        assert record["protocol_sha256"] == fingerprint(cfg) and record["raw_sha256"] == digest(raw)
        assert record["T"] == T and record["replications"] == count
        return record
    assert not raw.exists(), raw
    env = next(e for e in cfg["environments"] if e["id"] == eid)
    random_cfg = dict(randomness=cfg["randomness_by_group"][env["source_group"]])
    cp = checkpoints(T)
    prior = np.array([env["prior"][key] for key in FIELDS])
    arrays = dict(observations=cp, replication_ids=np.arange(first,first+count))
    collected, recipes, permutations, regrets = {}, [], [], []
    start = time.perf_counter()
    prefix = None
    if phase == "evaluation":
        prefix_path = out / "prefix" / eid / f"{first:04d}.npz.zst"
        assert digest(prefix_path) == receipt_read(prefix_path.with_suffix(".json.gz"))["sha256"]
        with open_raw(prefix_path) as stored:
            prefix = unpack_arrays(stored)
    for row, rep in enumerate(range(first,first+count)):
        bank, perm, recipe = make_bank(random_cfg, phase, env, rep, T)
        if prefix is not None:
            np.testing.assert_array_equal(perm, prefix["permutations"][row])
            from hashlib import sha256
            assert sha256(bank[:20000].tobytes()).hexdigest() == prefix["bank_sha256"][row]
        values, policy_seeds = [], []
        for p, spec in enumerate(POLICIES):
            words = seed_words(random_cfg, phase, env, rep, 999 if p==4 else 100)
            seed = int(np.random.SeedSequence(words).generate_state(1,np.uint64)[0])
            if p==4:
                a = thompson(out/"native/enumeration.dylib",prior,bank,perm,cp,0.,.625,50,seed,ts=True)
                a["solver_fallbacks"] = 0
            else:
                backend, library = (depth3,"reference") if p==1 else (depth10,"depth10") if p==3 else (enumeration,"enumeration")
                a = backend(out/"native"/(library+".dylib"),prior,bank,perm,cp,1.125,.625,50,seed,N=spec["N"])
            values.append(validate_episode(a,env,bank,perm,spec,spec["G"]))
            if prefix is not None and f"p{p}_action_bits" in prefix:
                assert_prefix(a,prefix,p,row)
            for key, value in a.items():
                if key == "observations":
                    continue
                name = f"p{p}_" + ("action_bits" if key=="actions" else key)
                collected.setdefault(name,[]).append(np.packbits(value,bitorder="little") if key=="actions" else value)
            policy_seeds.append(dict(policy=spec["name"], seed_words=words, native_seed=seed))
        recipes.append(dict(replication=rep,bank=recipe,policies=policy_seeds))
        permutations.append(perm)
        regrets.append(values)
    arrays.update({key:np.stack(value) for key,value in collected.items()})
    arrays.update(permutations=np.stack(permutations),final_regret=np.array(regrets))
    write_packed(raw, arrays)
    record = dict(environment=eid, first_replication=first, replications=count, T=T, specs=POLICIES,
        raw=str(raw.relative_to(out)), protocol_sha256=fingerprint(cfg), source_sha256=cfg["source_sha256"],
        selection_sha256=digest(out/"selection.json"), raw_sha256=digest(raw), recipes=recipes,
        replay_verified=True, bytes_verified=True, action_pack_verified=True,
        prefix_verified=prefix is not None, prefix_policies=4 if env["source_group"]=="added27" else 5,
        saved_bytes=raw.stat().st_size, total_seconds=time.perf_counter()-start)
    receipt_write(receipt,record)
    return record


def batch(cfg, out, jobs, workers, status_name):
    started = time.perf_counter()
    completed = size = 0
    total = sum(j[4] for j in jobs)
    rows = []
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(run_block,j) for j in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            completed += row["replications"]
            size += row["saved_bytes"]
            if completed % 256==0 or completed==total:
                state = dict(status="complete" if completed==total else "running",completed=completed,total=total,
                    workers=workers,saved_bytes=size,elapsed_seconds=time.perf_counter()-started)
                atomic_json(Path(out)/status_name,state)
                print(json.dumps(state),flush=True)
                if shutil.disk_usage(out).free < cfg["storage"]["reserve_bytes"]:
                    raise RuntimeError("Storage reserve reached; preserve completed raw blocks before resuming.")
    return rows


def benchmark(cfg, out, workers):
    original = [e for e in cfg["environments"] if e["source_group"]=="original81" and e["gap"] in [.02,.1,.5] and np.isclose(e["rho"],[1/9,1,9]).any()]
    added = [e for e in cfg["environments"] if e["source_group"]=="added27"]
    environments = original + [added[i] for i in [0,13,26]]
    assert len(environments)==12
    batch(cfg,out,[(str(out),cfg,e["id"],0,1,"smoke",150) for e in environments],workers,"smoke/progress.json")
    started = time.perf_counter()
    rows = batch(cfg,out,[(str(out),cfg,e["id"],0,8,"evaluation",200000) for e in environments],workers,"benchmark/progress.json")
    seconds = time.perf_counter()-started
    contexts = 108*1024
    expected_seconds = 1.5*sum(r["total_seconds"] for r in rows)/96*contexts/workers
    expected_bytes = 1.5*sum(r["saved_bytes"] for r in rows)/96*contexts
    reserve = cfg["storage"]["reserve_bytes"]+cfg["storage"]["analysis_reserve_bytes"]
    free = shutil.disk_usage(out).free
    gate = dict(status="passed" if free>expected_bytes+reserve else "insufficient_disk", workers=workers,
        benchmark_cells=12, benchmark_paired_replications=96, T=200000, all_five_policies=True,
        historical_prefix_checks_passed=all(r["prefix_verified"] for r in rows),
        posterior_objective_action_replay_and_byte_roundtrip_passed=True,
        measured_wall_seconds=seconds, conservative_evaluation_seconds=expected_seconds,
        conservative_evaluation_bytes=expected_bytes, free_disk_bytes=free, reserve_bytes=reserve,
        use="Correctness, runtime and storage only. Fixed cells, sample size and policies; benchmark evaluation blocks reused unchanged.")
    atomic_json(Path(out)/"preflight.json",gate)
    print(json.dumps(gate),flush=True)
    assert gate["status"]=="passed", gate
    return gate


def run(out=OUT, workers=6, benchmark_only=False):
    out = Path(out).resolve()
    cfg = prepare(out)
    with (out/"campaign.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state = dict(status="running",phase="prefix_preparation",pid=os.getpid(),workers=workers,started_at=time.time())
        atomic_json(out/"campaign.json",state)
        assertion = subprocess.Popen(["/usr/bin/caffeinate","-i","-w",str(os.getpid())]) if os.sys.platform=="darwin" else None
        try:
            prepare_prefixes(cfg,out,workers)
            state["phase"]="benchmark"
            atomic_json(out/"campaign.json",state)
            if not (out/"preflight.json").exists():
                benchmark(cfg,out,workers)
            assert read(out/"preflight.json")["status"]=="passed"
            if benchmark_only:
                state.update(status="benchmark_complete",phase="benchmark_complete")
                return
            state["phase"]="evaluation"
            atomic_json(out/"campaign.json",state)
            jobs=[(str(out),cfg,e["id"],first,8,"evaluation",200000) for first in range(0,1024,8) for e in cfg["environments"]]
            batch(cfg,out,jobs,workers,"evaluation/progress.json")
            verify(out)
            state.update(status="evaluation_complete",phase="analysis_pending",completed_at=time.time())
        except BaseException as error:
            state.update(status="failed",error=repr(error),updated_at=time.time())
            raise
        finally:
            if assertion is not None:
                assertion.terminate()
                assertion.wait()
            atomic_json(out/"campaign.json",state)
