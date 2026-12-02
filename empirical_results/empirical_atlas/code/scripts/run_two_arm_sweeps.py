"""Run the controlled BB and NIG sweeps using the main studies' frozen policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import fcntl
import json
import multiprocessing
from pathlib import Path
import platform
import shutil
import time

import numpy as np

from mpb.investigation.nig_article_study import ROOT, atomic_json, digest, fingerprint

GAPS = [.01, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9]
FIXED_GAP = .05
GAP_RATIOS = [1 / 3, 1., 3.]
CENTERS = [round(.05 + .09 * i, 2) for i in range(11)]
PARENTS = {
    'BB': ROOT / 'results/bb_article_grid81/20261119_T20000_R2048',
    'NIG': ROOT / 'results/nig_fixed_optimal_grid81/20261119_fixed_optimal_9x9_T20000_R2048',
}


def read(path):
    return json.loads(path.read_text())


def study_path(family):
    return ROOT / f'empirical_study/{family}/{family}_2_arm/results/controlled_sweeps/20261126_T20000_R2048'


def design(family):
    parent = PARENTS[family]
    old, selection = [read(parent / f'{name}.json') for name in ('protocol', 'selection')]
    prior = old['environments'][0]['prior']
    assert all(e['prior'] == prior for e in old['environments'])
    phase_base = 2026112601 if family == 'BB' else 2026112602
    cases, axes = {}, {'gap': {}, 'midpoint' if family == 'BB' else 'rho': {}}

    def add(axis, value, gap, center, rho=None):
        theta = [round(center + gap / 2, 10), round(center - gap / 2, 10)]
        variances = [x * (1 - x) for x in theta] if family == 'BB' else [1., rho]
        truth_id = fingerprint(dict(study='20261126_controlled_sweeps', family=family, theta=theta,
                                    variances=variances))[:16]
        eid = family.lower() + '_' + truth_id
        if eid not in cases:
            cases[eid] = dict(id=eid, family=family, M=2, theta=theta, prior=prior, gap=gap,
                              midpoint=center, rho=rho, variances=variances, truth_id=truth_id, memberships=[])
        cases[eid]['memberships'].append(dict(axis=axis, value=value))
        axes[axis].setdefault(str(value), []).append(eid)

    if family == 'BB':
        for gap in GAPS:
            add('gap', gap, gap, .5)
        for center in CENTERS:
            add('midpoint', center, FIXED_GAP, center)
        specs = [dict(name='MPB', **old['planning'], cv=selection['selected_cv']), dict(name='TS', G=0)]
        specs[0].pop('reference_cv')
        replications = old['replications']
        legacy = dict(planning=old['planning'], calibration=old['calibration'], diagnostics=old['diagnostics'])
        library = 'backend.dylib'
    else:
        ratios = sorted([*old['grid']['variance_ratios'], .5, 2.])
        for gap in GAPS:
            for rho in GAP_RATIOS:
                add('gap', gap, gap, 0., rho)
        for rho in ratios:
            add('rho', rho, FIXED_GAP, 0., rho)
        specs = [selection['selected'], selection['evaluation_specs'][-1]]
        replications = old['evaluation']['replications']
        legacy = dict(screen=old['screen'], evaluation=old['evaluation'])
        library = 'native/nig.dylib'
    assert old['T'] == 20000 and specs[0]['N'] == 2 and replications == 2048
    assert len(cases) == (21 if family == 'BB' else 41)
    assert all(len(x) == 11 for x in axes.values())
    return dict(
        schema='controlled-two-arm-sweeps-v1', classification='Fixed-policy fresh-seed evaluation',
        family=family, T=old['T'], replications=replications, environments=list(cases.values()), axes=axes,
        fixed_gap=FIXED_GAP, fixed_gap_rationale='Matches the historical distribution anchors and was fixed before any new outcomes.',
        hypotheses=['With common initialization, the MPB–TS contrast can change with the gap as compulsory exploration becomes more costly.',
                    'At a common gap, changing BB reward location or NIG inferior-arm variance can change identification and tail risk.'],
        policy_specs=specs, formulation=old['formulation'], **legacy,
        randomness=dict(seed_base=phase_base, phases=dict(smoke=101, benchmark=202, evaluation=404),
                        pairing=old['randomness']['pairing'], seed_scheme='SeedSequence([base,phase,*truth_id_words,rep,purpose])'),
        parent=str(parent.relative_to(ROOT)), parent_protocol_sha256=digest(parent/'protocol.json'),
        parent_selection_sha256=digest(parent/'selection.json'), library=library, library_sha256=old['library_sha256'],
        inference=dict(bootstrap_draws=2000, bootstrap_seed=phase_base+10,
                       profile='Equal weights across environments at each x. Median contrast is the average of within-environment differences of marginal medians. Bootstrap pairs within each environment.',
                       primary='Pointwise 95% intervals on profile effects. Holm adjustment over the distinct environment-level paired mean tests.'),
    )


def freeze(family, out):
    cfg = design(family)
    parent = PARENTS[family]
    model = 'bb' if family == 'BB' else 'nig'
    dependencies = ['bb_cv_heatmap.py', 'bb_paper_study.py'] if family == 'BB' else [
        'nig_grid81_retuning.py', 'nig_article_study.py', 'nig_fine_floor.py', 'nig_joint_tuning.py']
    wrappers = ['exact_n2_native.py'] if family == 'BB' else ['exact_n2_native.py', 'convex_depth_native.py']
    files = ['scripts/run_two_arm_sweeps.py', *[f'src/mpb/investigation/{name}' for name in dependencies],
             *[f'src/mpb/{model}/{name}' for name in wrappers], 'pyproject.toml']
    captured = {rel: ROOT / rel for rel in files}
    frozen_manifest = read(parent/'source_manifest.json')
    for rel in files[1:-1]:
        if rel in frozen_manifest:
            assert digest(captured[rel]) == frozen_manifest[rel], rel
    for rel in frozen_manifest:
        if rel.startswith(f'src/mpb/{model}/native/') or rel.endswith('MPB_formulation.tex'):
            captured[rel] = parent/'source_snapshot'/rel
            assert digest(captured[rel]) == frozen_manifest[rel]
    reference = Path('/Users/ffg/Downloads/formulation_proof.tex')
    captured['formulation_proof.tex'] = reference
    manifest = {rel: digest(path) for rel, path in captured.items()}
    cfg['source_sha256'] = fingerprint(manifest)
    protocol = out/'protocol.json'
    if protocol.exists():
        assert read(protocol) == cfg
        assert all(digest(out/'source_snapshot'/rel) == sha for rel, sha in manifest.items())
    else:
        for rel, source in captured.items():
            target = out/'source_snapshot'/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        library = out/cfg['library']
        library.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(parent/cfg['library'], library)
        atomic_json(out/'source_manifest.json', manifest)
        atomic_json(out/'selection.json', dict(policy_specs=cfg['policy_specs'], fixed_gap=FIXED_GAP,
            protocol_sha256=fingerprint(cfg), parent_selection_sha256=cfg['parent_selection_sha256']))
        atomic_json(out/'runtime.json', dict(platform=platform.platform(), python=platform.python_version(),
                                             numpy=np.__version__))
        atomic_json(protocol, cfg)
    assert digest(out/cfg['library']) == cfg['library_sha256']
    return cfg


def run_job(payload):
    cfg, out, phase, env, first, count, horizon, selection_hash = payload
    if cfg['family'] == 'BB':
        from mpb.investigation.bb_cv_heatmap import run_context

        return [run_context(cfg, out, phase, env, rep, horizon, [cfg['policy_specs'][0]['cv']], True, selection_hash)
                for rep in range(first, first+count)]
    from mpb.investigation.nig_grid81_retuning import run_block

    return [run_block((cfg, str(out), phase, env['id'], first, count, horizon, cfg['policy_specs']))]


def run_phase(cfg, out, phase, workers):
    elapsed_from = time.perf_counter()
    eval_phase = phase == 'evaluation'
    horizon = cfg['T'] if phase != 'smoke' else 512
    envs = cfg['environments'] if eval_phase else cfg['environments'][::5]
    reps = cfg['replications'] if eval_phase else (16 if phase == 'benchmark' else 2)
    block = min(8, reps)
    selection_sha = digest(out/'selection.json')
    jobs = ((cfg, out, phase, env, first, min(block, reps-first), horizon, selection_sha)
            for first in range(0, reps, block) for env in envs)
    total = len(envs) * reps
    progress_path = out/phase/'progress.json'
    done, size, last = 0, 0, 0.
    if cfg['family'] == 'BB':
        pool = ThreadPoolExecutor(max_workers=workers)
    else:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'))
    try:
        with pool:
            for rows in pool.map(run_job, jobs):
                assert all(row['replay_verified'] for row in rows)
                size += sum(r['saved_bytes'] for r in rows)
                done += len(rows) if cfg['family'] == 'BB' else sum(r['replications'] for r in rows)
                elapsed = time.perf_counter() - elapsed_from
                if elapsed-last >= 15 or done == total:
                    progress = dict(status='complete' if done == total else 'running', phase=phase,
                                    completed=done, total=total, elapsed_seconds=elapsed, saved_bytes=size,
                                    workers=workers)
                    atomic_json(progress_path, progress)
                    print(cfg['family'], json.dumps(progress), flush=True)
                    last = elapsed
    except BaseException as error:
        atomic_json(progress_path, dict(status='failed', completed=done, total=total, error=repr(error)))
        raise
    return progress


def run(family, workers, preflight_only):
    out = study_path(family)
    out.mkdir(parents=True, exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = freeze(family, out)
        run_phase(cfg, out, 'smoke', workers)
        sample = run_phase(cfg, out, 'benchmark', workers)
        scale = len(cfg['environments']) * cfg['replications'] / sample['completed']
        estimate = dict(seconds=sample['elapsed_seconds'] * scale, bytes=round(sample['saved_bytes'] * scale),
                        free_bytes=shutil.disk_usage(out).free, workers=workers)
        atomic_json(out/'preflight.json', estimate)
        print(f'{family} preflight {json.dumps(estimate)}', flush=True)
        if preflight_only:
            return
        if estimate['bytes'] * 1.3 > estimate['free_bytes']:
            raise RuntimeError(f'Insufficient disk for estimated {family} evaluation')
        run_phase(cfg, out, 'evaluation', workers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=PARENTS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    run(args.family, args.workers, args.preflight_only)
