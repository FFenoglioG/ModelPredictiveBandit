"""Run paired BB and NIG fixed-horizon arm-count benchmarks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import fcntl
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from mpb.bb import exact_n2_native as bb
from mpb.nig import exact_n2_native as nig


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "results/arm_count_benchmark/20261125_T20000"
ARM_COUNTS = (2, 5, 10, 20)
CHECKPOINTS = (0, 500, 1_000, 2_000, 5_000, 10_000, 15_000, 18_000, 20_000)
GAPS = (0.02, 0.05, 0.10, 0.20)
REPLICATIONS = 256
BLOCK_SIZE = 32
SEED = 2026112501
POLICIES = {
    "BB": ("MPB-BB", "Beta TS", "KL-UCB", "KL-UCB-Switch"),
    "NIG": ("MPB-NIG", "Honda–Takemura TS", "CHK"),
}
INITIALIZATION = {"BB": (10, 0, 1, 1), "NIG": (20, 4, 3)}
SETTINGS = {
    "BB": {
        "MPB-BB": {"cv": 0.375, "G": 10, "prior": [1, 1]},
        "Beta TS": {"prior": [1, 1]},
        "KL-UCB": {"c": 0, "budget": "log(t)/pulls, t completed decisions"},
        "KL-UCB-Switch": {"threshold": "floor((T/M)^(1/5))", "horizon": "known T"},
    },
    "NIG": {
        "MPB-NIG": {"c": 1.0, "G": 20, "sigma_floor": 0.004, "prior": [0, 1, 3, 2]},
        "Honda–Takemura TS": {"alpha": -0.5, "prior": "density proportional to (sigma^2)^(-1/2)"},
        "CHK": {"index": "Cowan, Honda, and Katehakis (2018), equation (13)"},
    },
}
NATIVE = {
    family: ROOT / f"src/mpb/{family.lower()}/native/arm_count_baselines.cpp"
    for family in POLICIES
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def environments(family):
    levels = (0.35, 0.60, 0.85) if family == "BB" else (1 / 3, 1, 3)
    specs = []
    for index, (level, gap, pool) in enumerate(product(levels, GAPS, range(2))):
        rng = np.random.default_rng([SEED, 1, int(family == "NIG"), index])
        optimal = level if family == "BB" else gap / 2
        extra_gap_high = 0.13 if family == "BB" else 0.30
        gaps = np.r_[0, gap, gap + rng.uniform(0.02, extra_gap_high, ARM_COUNTS[-1] - 2)]
        theta = optimal - gaps
        if family == "BB":
            variances = theta * (1 - theta)
        else:
            variances = np.r_[1, level, np.exp(rng.uniform(-np.log(3), np.log(3), len(theta) - 2))]
        if not (theta[1] < theta[0] and np.all(theta[2:] < theta[1])):
            raise ValueError("The best arm and runner-up must be preserved across arm counts.")
        specs.append(dict(id=index, pool=pool, gap=gap, level=level,
                          theta=theta.tolist(), variances=variances.tolist()))
    return specs


def protocol(family, native_commands, phase):
    paths = [Path(__file__).resolve(), NATIVE[family], bb.SOURCE if family == "BB" else nig.SOURCE]
    return dict(
        schema=1, family=family, T=CHECKPOINTS[-1], N=2, arm_counts=list(ARM_COUNTS),
        checkpoints=list(CHECKPOINTS), policies=list(POLICIES[family]),
        settings=SETTINGS[family], initialization_pulls_per_arm=list(INITIALIZATION[family]),
        replications=REPLICATIONS if phase == "evaluation" else 2, phase=phase,
        environments=environments(family),
        estimand="Equal weight over the frozen environments. Each arm count uses a prefix of every arm list.",
        question="How does adding strictly inferior arms change the regret ranking at fixed T and top-two gap?",
        hypothesis="MPB pays warm-up regret for each added arm; post-initialization learning may offset that cost.",
        environment_law=(
            "BB crosses optimal means 0.35, 0.60, 0.85 with the four stated gaps. "
            "Extra gaps are gap + Uniform(0.02, 0.13)." if family == "BB" else
            "NIG crosses variance ratios 1/3, 1, 3 with the four stated gaps. The optimal variance is one, "
            "the top two means are symmetric around zero, extra gaps are gap + Uniform(0.02, 0.30), "
            "and extra variances are log-uniform on [1/3, 3]."
        ),
        planning="Frozen native fully relaxed N=2 and largest first allocation. Uniform exact allocation ties.",
        selection="Historically selected family configurations transferred without retuning. New environments and seeds.",
        seed_base=SEED, seed_scheme="SeedSequence([base, phase, family, environment, replication]); "
        "phase=2 for preflight and 3 for evaluation, family=0 for BB and 1 for NIG. Spawn PCG64 bank, "
        "PCG64 permutation, native MPB seed, native TS seed. Bank and priority order are restricted to each prefix. "
        "Reward stack lookup uses the policy's own per-arm pull count. Distinct streams for policy randomization.",
        block_size=BLOCK_SIZE, compiler=native_commands, numpy=np.__version__, platform=platform.platform(),
        source_sha256={str(path.relative_to(ROOT)): digest(path) for path in paths},
    )


def compile_libraries(family, root):
    root.mkdir(parents=True, exist_ok=True)
    mpb_library = root / "mpb.dylib"
    baseline_library = root / "baselines.dylib"
    compiler = bb.compile_backend if family == "BB" else nig.compile_backend
    commands = [compiler(mpb_library)]
    command = ["/usr/bin/clang++", "-std=c++17", "-O3", "-ffp-contract=off", "-dynamiclib",
               str(NATIVE[family]), "-o", str(baseline_library)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return (str(mpb_library), str(baseline_library)), commands + [command]


def baseline_backend(family, library):
    lib = ctypes.CDLL(library)
    integer = ctypes.c_int
    i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    if family == "BB":
        call = lib.bb_arm_count_baseline
        call.argtypes = [integer, integer, integer, u8, i32, integer, i32, i32, f64]
    else:
        call = lib.nig_arm_count_baseline
        call.argtypes = [integer, integer, integer, f64, i32, ctypes.c_uint64, integer, i32, i32, f64]
    call.restype = None
    return call


def stacks(family, env, rep, phase):
    sequence = np.random.SeedSequence([SEED, phase, int(family == "NIG"), env["id"], rep])
    bank_seed, order_seed, mpb_seed, ts_seed = sequence.spawn(4)
    bank_rng = np.random.default_rng(bank_seed)
    theta = np.array(env["theta"])
    shape = (CHECKPOINTS[-1], theta.size)
    if family == "BB":
        bank = (bank_rng.random(shape) < theta).astype(np.uint8)
    else:
        bank = bank_rng.normal(theta, np.sqrt(env["variances"]), size=shape)
    order = np.random.default_rng(order_seed).permutation(theta.size)
    return bank, order, int(mpb_seed.generate_state(1, np.uint64)[0]), int(ts_seed.generate_state(1, np.uint64)[0])


def compare(family, library, baseline, full_bank, order, mpb_seed, ts_seed, m):
    bank = np.ascontiguousarray(full_bank[:, :m])
    perm = np.ascontiguousarray(order[order < m], dtype=np.int32)
    checkpoints = np.array(CHECKPOINTS, dtype=np.int32)
    horizon = int(checkpoints[-1])
    if family == "BB":
        prior = np.ones(m)
        spec = SETTINGS[family]["MPB-BB"]
        results = bb.episode(library, prior, prior, bank, perm, checkpoints,
                             spec["cv"], spec["G"], mpb_seed, ts_seed)
        counts = list(results["counts"])
        means = list(results["state_alpha"] / (results["state_alpha"] + results["state_beta"]))
        times = list(results["simulation_seconds"])
        mpb_mechanism = (results["fractional_first_allocations"], results["exact_first_allocation_ties"])
    else:
        spec = SETTINGS[family]["MPB-NIG"]
        prior = np.broadcast_to(np.array(spec["prior"], dtype=float)[:, None], (4, m))
        result = nig.episode(library, prior, bank, perm, checkpoints, spec["c"],
                             spec["sigma_floor"], spec["G"], mpb_seed)
        counts = [result["counts"]]
        means = [result["states"][:, 0]]
        times = [result["simulation_seconds"]]
        mpb_mechanism = (result["fractional_first_allocations"], result["exact_first_allocation_ties"])
    for mode in range(2):
        count = np.empty((len(checkpoints), m), np.int32)
        mean = np.empty_like(count, dtype=np.float64)
        args = (m, horizon, mode, bank, perm)
        if family == "NIG":
            args += (ts_seed,)
        started = perf_counter()
        baseline(*args, len(checkpoints), checkpoints, count, mean)
        times.append(perf_counter() - started)
        counts.append(count)
        means.append(mean)
    if family == "NIG":
        # Native baseline modes are ordered CHK, then HTC TS.
        counts[1:3] = counts[1:3][::-1]
        means[1:3] = means[1:3][::-1]
        times[1:3] = times[1:3][::-1]
    counts = np.array(counts)
    means = np.array(means)
    if not np.all(counts.sum(axis=-1) == checkpoints) or (np.diff(counts, axis=1) < 0).any():
        raise ValueError("Invalid checkpoint counts.")
    if not np.isfinite(means).all():
        raise ValueError("Invalid checkpoint mean estimates.")
    leaders = perm[np.argmax(means[..., perm], axis=-1)]
    return counts, leaders, times, mpb_mechanism


def simulate(job):
    family, env, first, stop, phase, libraries, destination = job
    comparisons = len(POLICIES[family])
    shape = (stop - first, len(ARM_COUNTS), comparisons)
    alloc = np.zeros((*shape, len(CHECKPOINTS), ARM_COUNTS[-1]), dtype=np.int32)
    leaders = np.zeros((*shape, len(CHECKPOINTS)), dtype=np.uint8)
    times = np.zeros(shape)
    mechanism = np.zeros((*shape[:2], 2), dtype=np.int32)
    baseline = baseline_backend(family, libraries[1])
    started = perf_counter()
    for k, rep in enumerate(range(first, stop)):
        inputs = stacks(family, env, rep, phase)
        for j, m in enumerate(ARM_COUNTS):
            counts, leader, seconds, diagnostics = compare(family, libraries[0], baseline, *inputs, m)
            alloc[k, j, ..., :m] = counts
            leaders[k, j], times[k, j], mechanism[k, j] = leader, seconds, diagnostics
    theta = np.array(env["theta"])
    regret = alloc @ (theta[0] - theta)
    if (np.diff(regret, axis=-1) < -1e-10).any() or (regret < 0).any():
        raise ValueError("Invalid cumulative pseudo-regret.")
    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, reps=np.arange(first, stop), counts=alloc, regret=regret,
                        leader=leaders, seconds=times, mpb_mechanism=mechanism)
    temporary.replace(destination)
    return stop - first, perf_counter() - started


def run_family(family, destination, phase, workers):
    path = destination / family
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        libraries, commands = compile_libraries(family, path / "native")
        cfg = protocol(family, commands, phase)
        protocol_path = path / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != cfg:
            raise ValueError(f"Frozen protocol changed for {path}.")
        write_json(protocol_path, cfg)
        raw = path / "raw"
        raw.mkdir(exist_ok=True)
        jobs = []
        completed = 0
        specs = cfg["environments"] if phase == "evaluation" else cfg["environments"][::6]
        for env in specs:
            for first in range(0, cfg["replications"], BLOCK_SIZE):
                stop = min(first + BLOCK_SIZE, cfg["replications"])
                target = raw / f"env{env['id']:02d}_{first:04d}_{stop:04d}.npz"
                if target.exists():
                    with np.load(target, allow_pickle=False) as data:
                        np.testing.assert_array_equal(data["reps"], np.arange(first, stop))
                    completed += stop - first
                else:
                    jobs.append((family, env, first, stop, 3 if phase == "evaluation" else 2, libraries, target))
        total = len(specs) * cfg["replications"]
        started = perf_counter()
        worker_seconds = 0.0
        status = dict(phase=phase, status="running", completed=completed, total=total,
                      units="paired environment replications, each includes all arm counts")
        write_json(path / "progress.json", status)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for future in as_completed([executor.submit(simulate, job) for job in jobs]):
                reps, duration = future.result()
                worker_seconds += duration
                completed += reps
                status.update(completed=completed, worker_seconds=worker_seconds,
                              elapsed_seconds=perf_counter() - started)
                write_json(path / "progress.json", status)
                if completed == total or completed % 512 == 0:
                    print(f"{family} {phase}: {completed}/{total}", flush=True)
        status.update(status="complete", worker_seconds=worker_seconds,
                      elapsed_seconds=perf_counter() - started)
        if phase == "preflight":
            status["projected_evaluation_worker_seconds"] = len(cfg["environments"]) * REPLICATIONS * worker_seconds / total
        write_json(path / "progress.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "evaluation"))
    parser.add_argument("--family", choices=(*POLICIES, "both"), default="both")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase == "preflight":
        output /= "preflight"
    for family in POLICIES if args.family == "both" else (args.family,):
        run_family(family, output, args.phase, args.workers)


if __name__ == "__main__":
    main()
