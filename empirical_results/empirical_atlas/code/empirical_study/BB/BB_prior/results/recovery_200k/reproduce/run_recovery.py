"""Simulate paired BB trajectories and select an illustrative mass on a separate seed block."""
import csv
import argparse
from uniform_comparison_native import compile_backend, episode as native_episode
import math
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

HORIZONS = (20000, 50000, 100000, 150000, 200000)
MEANS = dict(correct=(0.6, 0.5), underestimate_best=(0.2, 0.5),
             overestimate_inferior=(0.6, 0.9), both_wrong=(0.2, 0.9))
POLICIES = ('theorem', 'calibrated', 'TS')
EXTRA_MASSES = (25, 50, 75)
def randomness(rep):
    truth_words = np.frombuffer(bytes.fromhex("6b09d79a19666651"), dtype="<u4").tolist()
    base = [2026111691, 303, *truth_words, rep]
    bank = (np.random.default_rng(base + [0]).random((200000, 2)) < [0.6, 0.5]).astype(np.uint8)
    perm = np.random.default_rng(base + [1]).permutation(2).astype(np.int32)
    seeds = [np.random.SeedSequence(base + [i]).generate_state(1, np.uint64)[0] for i in (2, 3, 4)]
    return bank, perm, seeds


def save(name, rows):
    target = HERE / name
    with target.with_suffix('.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    target.with_suffix('.tmp').replace(target)


def run(library, phase, job):
    pattern, mass, rep = job
    bank, perm, seeds = randomness(rep)
    means = np.array(MEANS[pattern])
    alpha = mass * means
    beta = mass - alpha
    episode = native_episode(library, alpha, beta, bank, perm, [0, *HORIZONS],
                             [math.sqrt(0.5), 0.375], [10, 10], seeds)
    rows = []
    for slot, policy in enumerate(POLICIES):
        actions = episode['actions'][slot]
        if policy != 'TS':
            assert np.array_equal(actions[:20], np.tile(perm, 10))
        for index, horizon in enumerate(HORIZONS, 1):
            window = horizon // 10
            count = int(episode['counts'][slot, index, 0])
            assert count == np.count_nonzero(actions[:horizon] == 0)
            late = int(np.count_nonzero(actions[horizon-window:horizon] == 0))
            rows.append(dict(phase=phase, pattern=pattern, mass=mass, rep=rep, policy=policy,
                             horizon=horizon, optimal_pulls=count, regret=(horizon-count)/10,
                             late_optimal=late, late_failure=int(late <= window//10),
                             high_optimal_share=int(late >= 9*window//10)))
    return rows


def batch(library, phase, conditions, reps):
    jobs = [(pattern, mass, rep) for pattern, mass in conditions for rep in reps]
    rows = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, block in enumerate(pool.map(lambda job: run(library, phase, job), jobs), 1):
            rows.extend(block)
            if i % 256 == 0:
                print(phase, i, '/', len(jobs), flush=True)
    save(phase + '-replicates.csv', rows)
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['phase'], row['pattern'], row['mass'], row['policy']].append(row)
    summary = []
    for (phase, pattern, mass, policy), block in groups.items():
        initial = {r['rep'] for r in block if r['horizon']==20000 and r['late_failure']}
        for horizon in HORIZONS:
            sample = [r for r in block if r['horizon']==horizon]
            assert len({r['rep'] for r in sample}) == len(sample)
            summary.append(dict(phase=phase, pattern=pattern, mass=mass, policy=policy, horizon=horizon,
                                n=len(sample), failed_at_20k=len(initial),
                                recovered=sum(r['high_optimal_share'] for r in sample if r['rep'] in initial),
                                late_failures=sum(r['late_failure'] for r in sample),
                                mean_regret=np.mean([r['regret'] for r in sample])))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.cwd())
    HERE = parser.parse_args().output
    HERE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        library = str(Path(temp) / 'bb.dylib')
        compile_backend(library)
        original = list(product(MEANS, (2, 10, 100)))
        screen = batch(library, 'screen', original + [('underestimate_best', m) for m in EXTRA_MASSES], range(128))
        stats = summarize(screen)
        save('summary.csv', stats)
        # Maximize the joint event over all seeds, avoiding cells with a tiny failure denominator.
        # Ties go to the smaller mass. Assess the chosen case and centered control on fresh IDs.
        candidates = [r for r in stats if r['pattern']=='underestimate_best' and
                      r['policy']=='theorem' and r['horizon']==200000]
        chosen = max(candidates, key=lambda r:(r['recovered'], -r['mass']))['mass']
        print('Screen selected mass', chosen, flush=True)
        confirmation = batch(library, 'confirmation', [('underestimate_best', chosen), ('correct', chosen)],
                             range(20000, 20256))
        save('summary.csv', stats + summarize(confirmation))
