"""Run fresh endpoint-selected BB and NIG sweeps with the frozen main policies."""
import argparse
import csv
import fcntl
import platform
import shutil
from pathlib import Path

import numpy as np

from run_two_arm_sweeps import ROOT, atomic_json, digest, fingerprint, read, run_phase, study_path

GAPS = {'BB': .2, 'NIG': .3}
AXES = {'BB': 'midpoint', 'NIG': 'rho'}
SEEDS = {'BB': 2026112611, 'NIG': 2026112612}


def followup_path(family):
    return study_path(family).with_name('followup_20261126_T20000_R2048')


def design(family):
    parent = study_path(family)
    cfg = read(parent/'protocol.json')
    path = parent/'analysis/axis_profiles.csv'
    with path.open(newline='') as file:
        candidate_gaps = [row for row in csv.DictReader(file) if row['axis'] == 'gap']
    best = min(candidate_gaps, key=lambda row: float(row['mean_difference']))
    gap, axis, seed = GAPS[family], AXES[family], SEEDS[family]
    assert float(best['value']) == gap
    prior = cfg['environments'][0]['prior']
    levels = list(map(float, cfg['axes'][axis]))
    if family == 'BB':
        # Preserve the nine feasible original midpoints and the 0.025 margin at both extremes.
        levels[0], levels[-1] = .125, .875
    envs = []
    for level in levels:
        center, rho = (level, None) if family == 'BB' else (0., level)
        theta = [round(center+gap/2, 10), round(center-gap/2, 10)]
        variances = [p*(1-p) for p in theta] if family == 'BB' else [1., rho]
        truth_id = fingerprint(dict(study='20261126_selected_gap_followup', family=family,
                                    theta=theta, variances=variances))[:16]
        envs.append(dict(id=f'{family.lower()}_{truth_id}', family=family, M=2, theta=theta,
                         prior=prior, gap=gap, midpoint=center, rho=rho, variances=variances,
                         truth_id=truth_id, memberships=[dict(axis=axis, value=level)]))
    assert len(envs) == len(set(levels)) == 11
    if family == 'BB':
        assert all(0 < e['theta'][1] < e['theta'][0] < 1 for e in envs)
    cfg.update(
        schema='selected-gap-two-arm-followup-v1',
        classification='Outcome-selected gap follow-up with independent evaluation replications',
        fixed_gap=gap,
        fixed_gap_rationale='Smallest mean MPB-minus-TS regret difference on the previously completed gap sweep.',
        hypothesis='The mean regret advantage at the selected gap may weaken or reverse at other positions or variance ratios.',
        environments=envs, axes={axis: {str(e[axis]): [e['id']] for e in envs}},
        level_construction=('Retain nine feasible original midpoints. Replace 0.05 and 0.95 with 0.125 and 0.875 to maintain the original 0.025 margin of arm means from 0 and 1.'
                            if family == 'BB' else 'Use exactly the eleven original ratio levels. Hold optimal-arm observation variance at one.'),
        parent=str(parent.relative_to(ROOT)), parent_protocol_sha256=digest(parent/'protocol.json'),
        parent_selection_sha256=digest(parent/'selection.json'), parent_profile_sha256=digest(path),
        parent_selected_gap_effect=best,
        randomness=dict(cfg['randomness'], seed_base=seed),
        inference=dict(cfg['inference'], bootstrap_seed=seed+100,
                       profile='One environment per x. Plot paired bootstrap intervals for the mean and difference of marginal medians.',
                       comparison='The earlier 0.05 profile provides an independent descriptive reference. Conclusions apply to the selected gaps.'))
    cfg.pop('hypotheses')
    return cfg


def freeze(family, out):
    cfg = design(family)
    parent = study_path(family)
    manifest = read(parent/'source_manifest.json')
    script = Path(__file__).resolve().relative_to(ROOT)
    assert fingerprint(manifest) == cfg['source_sha256']
    for name, sha in manifest.items():
        assert digest(parent/'source_snapshot'/name) == sha
        if name.startswith(('src/', 'scripts/')) and '/native/' not in name:
            assert digest(ROOT/name) == sha, name
    manifest[str(script)] = digest(ROOT/script)
    cfg['source_sha256'] = fingerprint(manifest)
    selection = dict(fixed_gap=cfg['fixed_gap'], policy_specs=cfg['policy_specs'],
                     protocol_sha256=fingerprint(cfg), parent_profile_sha256=cfg['parent_profile_sha256'])
    if (out/'protocol.json').exists():
        assert read(out/'protocol.json') == cfg and read(out/'selection.json') == selection
        assert all(digest(out/'source_snapshot'/rel) == sha for rel, sha in manifest.items())
    else:
        shutil.copytree(parent/'source_snapshot', out/'source_snapshot', dirs_exist_ok=True)
        shutil.copy2(ROOT/script, out/'source_snapshot'/script)
        library = out/cfg['library']
        library.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parent/cfg['library'], library)
        atomic_json(out/'source_manifest.json', manifest)
        atomic_json(out/'selection.json', selection)
        atomic_json(out/'runtime.json', dict(platform=platform.platform(), python=platform.python_version(),
                                             numpy=np.__version__))
        atomic_json(out/'protocol.json', cfg)
    assert digest(out/cfg['library']) == cfg['library_sha256']
    return cfg


def run(family, workers):
    out = followup_path(family)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = freeze(family, out)
        completed = out/'evaluation/progress.json'
        if completed.exists() and read(completed)['status'] == 'complete':
            return
        run_phase(cfg, out, 'smoke', workers)
        sample = run_phase(cfg, out, 'benchmark', workers)
        scale = len(cfg['environments'])*cfg['replications']/sample['completed']
        preflight = dict(seconds=sample['elapsed_seconds']*scale, bytes=round(sample['saved_bytes']*scale),
                         free_bytes=shutil.disk_usage(out).free, workers=workers)
        atomic_json(out/'preflight.json', preflight)
        if preflight['bytes']*2 > preflight['free_bytes']:
            raise RuntimeError(f'Insufficient disk space for {family} follow-up')
        run_phase(cfg, out, 'evaluation', workers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=GAPS)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(args.family, args.workers)
