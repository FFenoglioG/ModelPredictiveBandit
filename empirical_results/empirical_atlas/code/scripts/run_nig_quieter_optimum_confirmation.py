"""Confirm the twenty-arm quieter-optimum result on 30 independent draws."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from copy import deepcopy
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/nig-appendix-mpl")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from mpb.investigation.nig_article_study import atomic_json, digest, fingerprint, verify_frozen
from mpb.investigation.nig_quieter_optimum_20arms import DEFAULT as PARENT, run_block, solver_audit

DEFAULT = ROOT / "results/nig_quieter_optimum_20arms_confirmation/20261109_M20_E30_R256_T200000"
ENVIRONMENT_SEED = [2026110904, 4201]
ENVIRONMENTS = 30


def design(parent):
    cfg = deepcopy(parent)
    for key in ("source_sha256", "library_sha256", "reference_sha256"):
        del cfg[key]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(ENVIRONMENT_SEED)))
    prior = deepcopy(parent["environments"][0]["prior"])
    environments = []
    for index in range(ENVIRONMENTS):
        theta = rng.uniform(-.5, .5, 20)
        order = np.argsort(-theta)
        optimum, second, third = (int(arm) for arm in order[:3])
        variances = np.empty(20)
        variances[optimum] = rng.uniform(.1, 1.9)
        variances[order[3:]] = rng.uniform(.1, 1.9, 17)
        variances[order[1:3]] = rng.uniform(variances[optimum], 1.9, 2)
        truth = dict(theta=theta.tolist(), variances=variances.tolist())
        identity = dict(**truth, prior=prior)
        environments.append(dict(
            id="nig_" + fingerprint(identity)[:16], truth_id=fingerprint(truth)[:16], index=index,
            family="NIG", M=20, optimal_arm=optimum, runner_up=second, third_best=third,
            top_gap=float(theta[optimum] - theta[second]), third_gap=float(theta[optimum] - theta[third]),
            runner_up_to_optimal_variance_ratio=float(variances[second] / variances[optimum]),
            third_to_optimal_variance_ratio=float(variances[third] / variances[optimum]), **identity))
    assert len({e["truth_id"] for e in environments}) == ENVIRONMENTS
    assert not {e["truth_id"] for e in environments} & {e["truth_id"] for e in parent["environments"]}
    assert all(e["runner_up_to_optimal_variance_ratio"] > 1 and
               e["third_to_optimal_variance_ratio"] > 1 for e in environments)
    cfg.update(
        schema="nig-quieter-optimum-20arms-confirmation-v1", date="2026-11-09",
        question="Does the frozen MPB setting lower expected cumulative regret relative to TS in a new sample from the same twenty-arm quieter-optimum population?",
        hypotheses=["The primary MPB-minus-TS mean contrast is negative in this population.",
                    "MPB may have a higher late-failure rate even when its expected cumulative regret is lower."],
        classification="Independent confirmation in the same prespecified variance regime.",
        environments=environments,
        transferred_from=dict(parent=str(PARENT), protocol_sha256=digest(PARENT / "protocol.json"),
                              policy_sha256=digest(PARENT / "selection.json")),
        execution=dict(max_workers=4, single_threaded=True, dispatch="Fixed local worker pool."),
        exceptions="Frozen MPB and TS only. The confirmation uses its own environments and replications.",
    )
    cfg["generation"].update(seed=ENVIRONMENT_SEED, numpy=np.__version__,
                             selection="The first 30 draws, with every draw retained.")
    cfg["randomness"].update(seed_base=2026110905,
                             separation="New environment, benchmark, and evaluation seeds. The previous experiment is reported separately.")
    cfg["inference"].update(
        bootstrap_seed=2026110906,
        primary="Mean paired difference in expected cumulative regret at T=200000, with equal environment weights.",
        uncertainty="95% hierarchical percentile bootstrap resampling environments and paired replications, with an environment-level t interval as a sensitivity check.",
        per_environment="Descriptive paired comparisons. Earlier horizons and tail and scale summaries are secondary.",
        scope="Twenty-arm environments sampled from the quieter-optimum population with the same law and settings as the earlier restricted study.",
    )
    return cfg


def freeze(out):
    if (out / "protocol.json").exists():
        return verify_frozen(out)
    parent = verify_frozen(PARENT)
    assert (parent["T"], parent["N"], parent["G"], parent["evaluation"]["replications"]) == (200000, 2, 20, 256)
    assert parent["policies"][0] == dict(name="MPB", N=2, c=1., sigma_floor=.625)
    cfg = design(parent)
    shutil.copytree(PARENT / "native", out / "native", dirs_exist_ok=True)
    shutil.copytree(PARENT / "source_snapshot", out / "source_snapshot", dirs_exist_ok=True)
    manifest = json.loads((PARENT / "source_manifest.json").read_text())
    for rel in ("scripts/run_nig_quieter_optimum_confirmation.py",
                "scripts/report_nig_quieter_optimum_confirmation.py",
                "scripts/report_nig_appendix.py", "scripts/run_nig_appendix.py"):
        dest = out / "source_snapshot" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
        manifest[rel] = digest(dest)
    cfg.update(source_sha256=fingerprint(manifest), library_sha256=parent["library_sha256"],
               reference_sha256=parent["reference_sha256"])
    atomic_json(out / "source_manifest.json", manifest)
    atomic_json(out / "source_snapshot/protocol.json", cfg)
    atomic_json(out / "selection.json", dict(N=cfg["N"], G=cfg["G"], c=1., sigma_floor=.625,
                selected_before_evaluation=True, protocol_sha256=fingerprint(cfg)))
    shutil.copy2(PARENT / "runtime.json", out / "runtime.json")
    atomic_json(out / "protocol.json", cfg)
    return verify_frozen(out)


def batch(cfg, out, phase, replications, horizon, workers):
    block_size = cfg["evaluation"]["block_size"]
    jobs = iter((cfg, str(out), phase, env["id"], first, min(block_size, replications - first), horizon)
                for first in range(0, replications, block_size) for env in cfg["environments"])
    total = len(cfg["environments"]) * replications
    target = out / phase / "progress.json"
    rows = []
    done = 0
    started = time.monotonic()

    def save(status, **extra):
        atomic_json(target, dict(status=status, completed=done, total=total,
                                 elapsed_seconds=time.monotonic() - started, **extra))

    save("running")
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            active = {pool.submit(run_block, job) for _, job in zip(range(workers), jobs)}
            while active:
                finished, active = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    row = future.result()
                    rows.append(row)
                    done += row["replications"]
                    job = next(jobs, None)
                    if job is not None:
                        active.add(pool.submit(run_block, job))
                save("running" if active else "complete")
    except BaseException as error:
        save("failed", error=repr(error))
        raise
    assert done == total
    return rows


def preflight(cfg, out, workers):
    batch(cfg, out, "smoke", 1, 1000, workers)
    rows = batch(cfg, out, "benchmark", 1, cfg["T"], workers)
    solver_audit(cfg, out)
    n = len(cfg["environments"]) * cfg["evaluation"]["replications"]
    allocated = [(out / row["raw"]).stat().st_blocks * 512 +
                 (out / row["raw"]).with_suffix(".json.gz").stat().st_blocks * 512 for row in rows]
    estimate = int(np.mean(allocated) * n * 1.5)
    reserve = 1024**3
    gate = dict(status="passed" if shutil.disk_usage(out).free > estimate + reserve else "insufficient_disk",
                protocol_sha256=fingerprint(cfg), benchmark_environments=len(rows),
                benchmark_horizon=cfg["T"], audit="passed",
                estimated_minutes=float(np.mean([row["total_seconds"] for row in rows]) * n * 1.5 / workers / 60),
                estimated_raw_bytes=estimate, reserve_bytes=reserve)
    atomic_json(out / "preflight.json", gate)
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "run", "report"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "campaign.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = freeze(out)
        if args.mode != "report":
            path = out / "preflight.json"
            gate = json.loads(path.read_text()) if path.exists() else preflight(cfg, out, args.workers)
            assert gate["status"] == "passed" and gate["protocol_sha256"] == fingerprint(cfg), gate
            print(json.dumps(gate), flush=True)
            if args.mode == "preflight":
                return
            batch(cfg, out, "evaluation", cfg["evaluation"]["replications"], cfg["T"], args.workers)
        from report_nig_quieter_optimum_confirmation import report
        print(json.dumps(report(cfg, out)), flush=True)


if __name__ == "__main__":
    main()
