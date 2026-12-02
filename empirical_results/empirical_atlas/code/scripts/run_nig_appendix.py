"""Set up and run the held-out NIG multi-arm appendix study."""
import argparse
from copy import deepcopy
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import platform
import shutil
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/nig-appendix-mpl")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from mpb.investigation import nig_random_tuning as simulation
from mpb.investigation.nig_article_study import FIELDS, atomic_json, digest, fingerprint, verify_frozen
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.nig.exact_n2_native import compile_backend

DEFAULT = ROOT / "results/nig_appendix_multiarm/20261108_unfiltered"
REFERENCE = Path("/Users/ffg/Downloads/formulation_proof.tex")
PHASES = {"smoke": 1, "benchmark": 2, "screen": 3, "confirmation": 4, "holdout": 5}


def environments(seed, count):
    rng = np.random.Generator(np.random.PCG64(seed))
    result = []
    for arms in (10, 20):
        for index in range(count):
            theta = rng.uniform(-0.5, 0.5, arms)
            variances = rng.uniform(0.1, 1.9, arms)
            truth = dict(theta=theta.tolist(), variances=variances.tolist())
            prior = {key: [value] * arms for key, value in zip(FIELDS, (0., 1., 3., 2.), strict=True)}
            order = np.argsort(-theta)
            result.append(dict(
                id="nig_" + fingerprint(dict(**truth, prior=prior))[:16],
                truth_id=fingerprint(truth)[:16], family="NIG", M=arms, index=index, prior=prior,
                optimal_arm=int(order[0]), runner_up=int(order[1]),
                top_gap=float(theta[order[0]] - theta[order[1]]),
                runner_up_to_optimal_variance_ratio=float(variances[order[1]] / variances[order[0]]),
                **truth,
            ))
    return result


def policy(c, G, floor, name=None):
    return dict(name=name or f"MPB_G{G}_c{c:g}_floor{floor:g}", N=2, c=c, G=G, sigma_floor=floor)


def design():
    candidates = [policy(c, G, floor) for floor, G, c in product(
        (0.004, 0.4, 0.625), (10, 20, 50), (0.75, 1., 1.25))]
    return dict(
        schema="nig-appendix-multiarm-v1", date="2026-11-08",
        question="How does the comparison with TS transfer to unfiltered 10- and 20-arm Gaussian environments over long horizons?",
        hypothesis="Arm count, gap structure and late identification may change relative regret and tail risk.",
        generation=dict(calibration_seed=20261108101, holdout_seed=20261108102, numpy=np.__version__,
                        means="iid Uniform(-0.5, 0.5)", variances="iid Uniform(0.1, 1.9)",
                        method="PCG64; means and variances independent; all draws retained."),
        calibration_environments=environments(20261108101, 12),
        holdout_environments=environments(20261108102, 24),
        N=2, T=200000, horizons=[20000, 100000, 200000], late_window=2000,
        candidates=candidates, reference_policy=policy(1.125, 50, 0.625, "MPB_two_arm_transfer"),
        screen=dict(T=20000, replications=32),
        confirmation=dict(T=200000, replications=64, maximum_candidates=4),
        holdout=dict(T=200000, replications=256, block_size=8),
        maximum_floor_binding=0.95,
        tuning=dict(
            objective="Minimize equally weighted mean final cumulative regret over both arm counts and all calibration environments.",
            floor="Each calibration environment must average at least 5% of post-warm-up decisions above the floor, both overall and in the last 2,000 decisions.",
            low_floor="0.004 lies below the model's posterior observation SD lower bound sqrt(2/(2+T/2)) at T=200000. It therefore permits leader-based scaling on every decision.",
            shortlist="Keep the lowest-regret eligible candidate per floor. Fill remaining slots up to four by eligible regret rank.",
            freeze="Use only full-length confirmation to select from the shortlist. Break exact ties by original candidate order.",
            evaluation="Audit floor binding again for every held-out environment. Retain all results and flag any threshold violations. No reselection from held-out outcomes.",
        ),
        formulation=dict(reference=str(REFERENCE), backend="nig_exact_n2_native_v1",
                         planning="Fully relaxed N=2 objective; largest first allocation, uniform exact ties.",
                         exploration="gamma_i(k,x) = c*sqrt(log(k+1))*Z(k)/sigma_hat_i(x)",
                         scale="Z(k) = max(sigma_floor, posterior observation SD of the real-state posterior-mean leader); fixed within the solve.",
                         initialization="Round-robin G per arm, counted in the budget and regret. TS starts from the shared prior without forced observations."),
        randomness=dict(seed_base=20261108103, phases=PHASES,
                        pairing="Shared per-arm reward stacks indexed by own pull counts and shared randomized labels, with independent MPB/TS policy RNGs."),
        inference=dict(bootstrap_seed=20261108104, bootstrap_draws=2000,
                       primary="T=200000 tuned MPB versus TS, separately for each arm count.",
                       secondary="Nested horizon prefixes and frozen two-arm-policy transfer. Arm counts have independent environment draws and different induced gap distributions.",
                       terminology="Expected cumulative regret is estimated by averaging the cumulative true-mean gaps of chosen arms."),
        storage=dict(disk_reserve_bytes=1024**3, mechanism_fields=simulation.MECHANISM_FIELDS),
    )


def freeze(out):
    if (out / "protocol.json").exists():
        return verify_frozen(out)
    cfg = design()
    command = compile_backend(out / "native/nig.dylib")
    sources = [
        Path(__file__).resolve(), ROOT / "scripts/report_nig_appendix.py", ROOT / "AGENTS.md",
        *[ROOT / f"src/mpb/investigation/{name}.py" for name in (
            "nig_article_study", "nig_random_tuning", "nig_joint_tuning", "nig_location_study",
            "nig_random_environments_report")],
        *sorted((ROOT / "src/mpb/nig").glob("*.py")),
        *sorted((ROOT / "src/mpb/nig/native").glob("*.cpp")),
    ]
    manifest = {}
    for source in sources:
        rel = source.relative_to(ROOT)
        snapshot = out / "source_snapshot" / rel
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, snapshot)
        manifest[str(rel)] = digest(source)
    shutil.copy2(REFERENCE, out / "source_snapshot/formulation_proof.tex")
    cfg.update(source_sha256=fingerprint(manifest), library_sha256=digest(out / "native/nig.dylib"),
               reference_sha256=digest(REFERENCE))
    atomic_json(out / "runtime.json", dict(python=platform.python_version(), numpy=np.__version__,
                                           platform=platform.platform(), compile_command=command))
    atomic_json(out / "source_manifest.json", manifest)
    atomic_json(out / "source_snapshot/protocol.json", cfg)
    atomic_json(out / "protocol.json", cfg)
    return verify_frozen(out)


def phase_config(cfg, stage, candidates):
    holdout = stage == "holdout"
    return dict(
        schema=cfg["schema"], stage=stage, parent_protocol_sha256=fingerprint(cfg),
        environments=cfg["holdout_environments" if holdout else "calibration_environments"],
        T=cfg[stage]["T"], N=cfg["N"], source_sha256=cfg["source_sha256"],
        # The existing block reader expands these into 10*G checkpoint clocks.
        # Include 2*G to cover exact warm-up checkpoints for twenty arms.
        G_values=sorted({arms * p["G"] // 10 for arms in (10, 20)
                         for p in [*candidates, cfg["reference_policy"]]}),
        calibration=dict(candidates=candidates, replications=cfg[stage]["replications"]),
        evaluation=dict(replications=cfg["holdout"]["replications"], block_size=cfg["holdout"]["block_size"]),
        selection=dict(reference=cfg["reference_policy"]),
        execution=dict(disk_reserve_bytes=cfg["storage"]["disk_reserve_bytes"]),
        randomness=dict(seed_base=cfg["randomness"]["seed_base"], phases=dict(
            smoke=PHASES["smoke"], benchmark=PHASES["benchmark"],
            calibration=PHASES[stage], evaluation=PHASES["holdout"])),
    )


def record_once(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise RuntimeError(f"Frozen inputs differ at {path}")
    else:
        atomic_json(path, data)


def prepare_stage(out, stage, cfg):
    folder = out / stage
    library = folder / "native/nig.dylib"
    library.parent.mkdir(parents=True, exist_ok=True)
    if not library.exists():
        shutil.copy2(out / "native/nig.dylib", library)
    if digest(library) != digest(out / "native/nig.dylib"):
        raise RuntimeError(f"Backend differs in {folder}")
    record_once(folder / "protocol.json", cfg)
    return folder


def blocks(cfg, folder, phase, env):
    """Yield verified blocks with contiguous replication IDs and frozen policies."""
    offset = 0
    for receipt in sorted((folder / phase / "raw" / env["id"]).glob("*.json.gz")):
        row = receipt_read(receipt)
        raw = folder / row["raw"]
        if (row["protocol_sha256"] != fingerprint(cfg) or row["raw_sha256"] != digest(raw)
                or row["policies"] != simulation.specs(cfg, folder, phase)
                or row["first_replication"] != offset or row["T"] != cfg["T"]
                or row["environment"] != env["id"]):
            raise RuntimeError(f"Unverified block {raw}")
        if phase == "evaluation" and row["selection_sha256"] != digest(folder / "selection.json"):
            raise RuntimeError(f"Selection differs for {raw}")
        with np.load(raw, allow_pickle=False) as arrays:
            ids = np.arange(offset, offset + row["replications"])
            np.testing.assert_array_equal(arrays["replication_ids"], ids)
            yield arrays
        offset += row["replications"]
    if offset != cfg[phase]["replications"]:
        raise RuntimeError(f"Incomplete {phase} for {env['id']}: {offset} replications")


def tuning_scores(study, cfg, folder):
    candidates = cfg["calibration"]["candidates"]
    diagnostics = []
    for env in cfg["environments"]:
        regret_parts = []
        mechanism_parts = [[] for _ in candidates]
        for arrays in blocks(cfg, folder, "calibration", env):
            regret_parts.append(arrays["final_regret"][:, :len(candidates)])
            for index, parts in enumerate(mechanism_parts):
                parts.append(arrays[f"p{index}_mechanism"])
        means = np.concatenate(regret_parts).mean(axis=0)
        for index, parts in enumerate(mechanism_parts):
            counts = np.concatenate(parts).sum(axis=0)
            diagnostics.append(dict(environment=env["id"], M=env["M"], candidate=index,
                                    mean_regret=float(means[index]),
                                    floor_binding=float(counts[1] / counts[0]),
                                    late_floor_binding=float(counts[5] / counts[4])))
    ranking = []
    for index, candidate in enumerate(candidates):
        rows = [row for row in diagnostics if row["candidate"] == index]
        worst_binding = max(max(row["floor_binding"], row["late_floor_binding"]) for row in rows)
        ranking.append(dict(index=index, policy=candidate,
                            mean_regret=float(np.mean([row["mean_regret"] for row in rows])),
                            worst_binding=worst_binding, eligible=worst_binding <= study["maximum_floor_binding"]))
    ranking.sort(key=lambda row: (row["mean_regret"], row["index"]))
    record_once(folder / "tuning_scores.json", dict(ranking=ranking, per_environment=diagnostics))
    eligible = [row for row in ranking if row["eligible"]]
    if not eligible:
        raise RuntimeError("No candidate met the prespecified floor-binding gate")
    return eligible


def shortlist(eligible, limit):
    best_at_floor = {}
    for row in eligible:
        best_at_floor.setdefault(row["policy"]["sigma_floor"], row)
    indices = {row["index"] for row in best_at_floor.values()}
    for row in eligible:
        if len(indices) >= limit:
            break
        indices.add(row["index"])
    return [row["policy"] for row in eligible if row["index"] in indices][:limit]


def preflight(study, out, workers):
    summaries = {}
    for stage, phase, sample, horizon in (
        ("screen", "smoke", study["candidates"], 2000),
        ("confirmation", "benchmark", [study["candidates"][4], study["candidates"][13],
                                       study["candidates"][22], study["reference_policy"]], study["T"]),
    ):
        cfg = phase_config(study, stage, sample)
        cfg["environments"] = [next(env for env in cfg["environments"] if env["M"] == M) for M in (10, 20)]
        folder = prepare_stage(out, f"preflight_{phase}", cfg)
        rows = simulation.batch(cfg, folder, phase, 1, horizon, workers)
        summaries[phase] = dict(
            horizon=horizon, candidates=len(sample), environments=[
                dict(M=env["M"], seconds=row["total_seconds"], bytes=row["saved_bytes"])
                for env in cfg["environments"] for row in rows if row["environment"] == env["id"]
            ], verified=all(row["all_episode_posteriors_and_objectives_verified"] and
                            row["all_saved_array_bytes_verified"] for row in rows))
    # The benchmark runs four MPB candidates plus TS. Holdout needs two MPB
    # policies plus TS. Charge each holdout context the full benchmark cost.
    benchmark = summaries["benchmark"]["environments"]
    per_context_bytes = sum(row["bytes"] for row in benchmark) / len(benchmark)
    per_context_seconds = sum(row["seconds"] for row in benchmark) / len(benchmark)
    confirmation = len(study["calibration_environments"]) * study["confirmation"]["replications"]
    evaluation = len(study["holdout_environments"]) * study["holdout"]["replications"]
    screen = len(study["calibration_environments"]) * study["screen"]["replications"]
    screen_multiplier = (study["screen"]["T"] / study["T"]) * (len(study["candidates"]) + 1) / 5
    scaled_contexts = confirmation + evaluation + screen * screen_multiplier
    # Blocks compress better than the one-context benchmark, with a margin for
    # seed-dependent action entropy and additional checkpoint records.
    estimate = int(1.3 * scaled_contexts * per_context_bytes)
    free = shutil.disk_usage(out).free
    passed = all(row["verified"] for row in summaries.values())
    result = dict(status="passed" if passed else "failed", smoke=summaries["smoke"],
                  benchmark=summaries["benchmark"], estimated_raw_bytes=estimate, free_bytes=free,
                  estimated_worker_hours=1.3 * scaled_contexts * per_context_seconds / 3600,
                  estimate_method="Single matched context per arm count; full five-policy benchmark cost charged to each holdout context.")
    atomic_json(out / "preflight.json", result)
    return result


def run(study, out, workers):
    preflight_path = out / "preflight.json"
    gate = json.loads(preflight_path.read_text()) if preflight_path.exists() else preflight(study, out, workers)
    if gate["status"] != "passed":
        raise RuntimeError("Preflight failed")
    written = sum(path.stat().st_size for stage in ("screen", "confirmation", "holdout")
                  for path in (out / stage).glob("*/raw/*/*.npz"))
    required = max(0, gate["estimated_raw_bytes"] - written) + study["storage"]["disk_reserve_bytes"]
    if shutil.disk_usage(out).free < required:
        raise RuntimeError(f"Need {required / 1024**3:.2f} GiB free to admit the remaining campaign")
    candidates = study["candidates"]
    for stage in ("screen", "confirmation"):
        cfg = phase_config(study, stage, candidates)
        folder = prepare_stage(out, stage, cfg)
        simulation.batch(cfg, folder, "calibration", cfg["calibration"]["replications"], cfg["T"], workers)
        eligible = tuning_scores(study, cfg, folder)
        if stage == "screen":
            candidates = shortlist(eligible, study["confirmation"]["maximum_candidates"])
            record_once(folder / "shortlist.json", candidates)
        else:
            selected = eligible[0]["policy"]
    cfg = phase_config(study, "holdout", [selected])
    folder = prepare_stage(out, "holdout", cfg)
    record_once(folder / "selection.json", dict(
        selected=selected, selected_before_evaluation=True, protocol_sha256=fingerprint(cfg),
        confirmation_scores_sha256=digest(out / "confirmation/tuning_scores.json")))
    simulation.batch(cfg, folder, "evaluation", cfg["evaluation"]["replications"], cfg["T"], workers)
    from report_nig_appendix import report
    report(study, cfg, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "preflight", "run", "report"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "campaign.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study = freeze(out)
        if args.mode == "preflight":
            print(json.dumps(preflight(study, out, args.workers), indent=2))
        elif args.mode == "run":
            run(study, out, args.workers)
        elif args.mode == "report":
            from report_nig_appendix import report
            folder = out / "holdout"
            report(study, json.loads((folder / "protocol.json").read_text()), folder)
        else:
            print(out / "protocol.json")


if __name__ == "__main__":
    main()
