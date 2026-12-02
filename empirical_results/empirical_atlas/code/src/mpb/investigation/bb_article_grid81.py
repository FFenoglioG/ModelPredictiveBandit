"""Nine-by-nine resolution extension of the frozen BB article evaluation.

The article policies and seed law are unchanged. Identical old cells are read
from their original study; only the additional environments are simulated.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import os
import platform
import shutil
import time

import numpy as np

from mpb.investigation.bb_cv_heatmap import (
    atomic_json, digest, fingerprint, is_grid, run_context,
    selection_for_evaluation, verify_frozen,
)

LEVELS = [.3, .375, .45, .525, .6, .675, .75, .825, .9]
GAPS = [.01, .02, .03, .05, .075, .1, .125, .15, .2]
SOURCE = Path('results/bb_cv_heatmap/20261102_T20000')
DEFAULT = Path('results/bb_article_grid81/20261105_T20000_R1024')


def design(original):
    cfg = json.loads(json.dumps(original))
    old = {e['id']: e for e in original['environments'] if is_grid(e)}
    envs = []
    for level in LEVELS:
        for gap in GAPS:
            theta = [level, round(level-gap, 10)]
            core = dict(theta=theta, prior=dict(alpha=[1., 1.], beta=[1., 1.]))
            eid = 'bb_' + fingerprint(core)[:16]
            envs.append(dict(id=eid, family='BB', M=2, **core, prior_kind='common',
                concentration=2, variances=(np.array(theta)*(1-np.array(theta))).tolist(),
                truth_id=fingerprint(theta)[:16],
                memberships=[dict(block='heatmap', level=level, gap=gap)],
                result_source='original_article' if eid in old else 'resolution_extension'))
    reused = [e['id'] for e in envs if e['result_source']=='original_article']
    assert len(envs)==81 and len(reused)==18
    cfg.update(schema='bb-article-grid81-v1', date='2026-11-05',
        classification='Descriptive resolution extension of the frozen article policies; no retuning or unseen-environment claim.',
        research_question='Does the mean/median dependence on gap and optimal mean persist at nine points per axis?',
        hypotheses=['A finer fixed grid resolves dependence on gap and optimal mean while retaining any mean/median disagreement.'],
        environment_selection='Nine uniformly spaced optimal means over the original [0.3,0.9] range; original six gaps plus 0.03,0.075,0.125. All cells fixed before new outcomes.',
        environments=envs, environment_count=81, grid=dict(levels=LEVELS, gaps=GAPS),
        source_study=str(SOURCE), reused_environment_ids=reused,
        new_environment_ids=[e['id'] for e in envs if e['id'] not in reused],
        tuning='None. Transfer cv=0.375 frozen on the original separate calibration phase.',
        exceptions='Fixed-policy resolution extension only. No new prior, arm-count, horizon or policy comparison beyond the original policies. No causal attribution to planning depth.',
        inference=dict(primary_family='81 selected-MPB versus TS paired mean comparisons; Holm across all 81.',
            intervals='Pointwise t intervals for cell mean effects; paired stratified percentile-bootstrap intervals for profiles.',
            bootstrap_draws=2000, bootstrap_seed=2026110541,
            caveats='Fixed finite grid; pointwise intervals, not simultaneous or population guarantees. Marginal views can conceal interactions.'))
    return cfg


def freeze(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    assert not (out/'protocol.json').exists(), 'Already frozen; resume existing campaign.'
    source = root/SOURCE
    original = verify_frozen(root, source)
    selection = selection_for_evaluation(source, original)
    assert selection['selected_cv']==.375
    cfg = design(original)
    out.mkdir(parents=True, exist_ok=True)
    paths = ['src/mpb/investigation/bb_article_grid81.py', 'scripts/run_bb_article_grid81.py',
             'tests/investigation/test_bb_article_grid81.py']
    paths += list(json.loads((source/'source_manifest.json').read_text()))
    manifest = {}
    for rel in dict.fromkeys(paths):
        dest = out/'source_snapshot'/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root/rel, dest)
        manifest[rel] = digest(dest)
    # Use the identical already tested binary, preserving native TS and tie rules.
    shutil.copy2(source/'backend.dylib', out/'backend.dylib')
    cfg['source_sha256'] = fingerprint(manifest)
    cfg['library_sha256'] = digest(out/'backend.dylib')
    cfg['original_protocol_sha256'] = fingerprint(original)
    cfg['original_selection_sha256'] = digest(source/'selection.json')
    atomic_json(out/'source_manifest.json', manifest)
    atomic_json(out/'protocol.json', cfg)
    atomic_json(out/'source_snapshot/protocol.json', cfg)
    atomic_json(root/'configs/bb_article_grid81/20261105/protocol.json', cfg)
    atomic_json(out/'selection.json', dict(selected_cv=.375, new_calibration=False,
        origin=str(SOURCE/'selection.json'), original_selection_sha256=cfg['original_selection_sha256'],
        protocol_sha256=fingerprint(cfg), note='Transferred unchanged; no outcome from this extension enters selection.'))
    atomic_json(out/'environment.json', dict(platform=platform.platform(), python=platform.python_version(),
        numpy=np.__version__, cpu_count=os.cpu_count(), binary='Unmodified copy from original article study.'))
    return cfg


def verify(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    cfg = json.loads((out/'protocol.json').read_text())
    assert cfg == json.loads((out/'source_snapshot/protocol.json').read_text())
    manifest = json.loads((out/'source_manifest.json').read_text())
    assert fingerprint(manifest)==cfg['source_sha256']
    for rel, sha in manifest.items():
        assert digest(root/rel)==sha and digest(out/'source_snapshot'/rel)==sha, rel
    assert digest(out/'backend.dylib')==cfg['library_sha256']
    source = root/cfg['source_study']
    original = verify_frozen(root, source)
    assert fingerprint(original)==cfg['original_protocol_sha256']
    assert digest(source/'selection.json')==cfg['original_selection_sha256']
    selection = selection_for_evaluation(source, original)
    current = json.loads((out/'selection.json').read_text())
    assert current['selected_cv']==selection['selected_cv']==.375
    assert current['protocol_sha256']==fingerprint(cfg) and not current['new_calibration']
    return cfg


def run_phase(cfg, out, phase, reps, T, workers):
    out = Path(out)
    envs = [e for e in cfg['environments'] if e['id'] in cfg['new_environment_ids']]
    selected_hash = digest(out/'selection.json')
    started = time.perf_counter()
    total = len(envs)*reps
    status = out/phase/'progress.json'
    atomic_json(status, dict(status='running', phase=phase, completed=0, total=total, workers=workers))
    rows = []
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(run_context, cfg, out, phase, e, r, T, [.375,.5], True, selected_hash)
                    for r in range(reps) for e in envs]
            for job in as_completed(jobs):
                rows.append(job.result())
                if len(rows)%1000==0 or len(rows)==total:
                    progress = dict(status='running', phase=phase, completed=len(rows), total=total,
                                    workers=workers, elapsed_seconds=round(time.perf_counter()-started,2))
                    atomic_json(status, progress)
                    print(json.dumps(progress), flush=True)
    except BaseException as exc:
        atomic_json(status, dict(status='failed', phase=phase, completed=len(rows), total=total, error=repr(exc)))
        raise
    rows.sort(key=lambda r:(r['environment'],r['rep']))
    atomic_json(out/phase/'receipts.json', rows)
    atomic_json(status, dict(status='complete', completed=total, total=total, workers=workers,
        elapsed_seconds=time.perf_counter()-started, total_worker_seconds=sum(r['total_seconds'] for r in rows),
        saved_bytes=sum(r['saved_bytes'] for r in rows)))
    return rows


def preflight(root, out, workers):
    cfg = verify(root, out)
    smoke = run_phase(cfg, out, 'smoke', 1, 100, workers)
    start = time.perf_counter()
    rows = run_phase(cfg, out, 'benchmark', 1, cfg['T'], workers)
    wall = time.perf_counter()-start
    # Direct compatibility check: same cell, seed law and binary reproduce old actions/states.
    source = Path(root)/cfg['source_study']
    old_cfg = json.loads((source/'protocol.json').read_text())
    checks = 0
    for eid in cfg['reused_environment_ids'][::6]:
        env = next(e for e in cfg['environments'] if e['id']==eid)
        row = run_context(cfg, out, 'evaluation', env, 0, cfg['T'], [.375,.5], True,
                          digest(out/'selection.json'))
        with np.load(out/row['raw'],allow_pickle=False) as new, np.load(source/row['raw'],allow_pickle=False) as old:
            for key in ['bank','permutation','observations','actions','rewards','counts','successes',
                        'q','objective','coefficient','stationarity_residual',
                        'fractional_first_allocations','exact_first_allocation_ties']:
                np.testing.assert_array_equal(new[key], old[key])
        checks += 1
    contexts = len(cfg['new_environment_ids'])*cfg['replications']
    estimated_seconds = 1.5*wall/len(rows)*contexts
    estimated_bytes = 1.2*sum(r['saved_bytes'] for r in rows)/len(rows)*contexts
    gate = dict(status='passed', workers=workers, benchmark_seconds=wall,
        conservative_evaluation_seconds=estimated_seconds, estimated_raw_bytes=estimated_bytes,
        free_disk_bytes=shutil.disk_usage(out).free, original_cell_exact_replays=checks,
        smoke_contexts=len(smoke), new_contexts=contexts, reused_contexts=18*cfg['replications'],
        smoke_and_full_length_replay_verified=all(r['replay_verified'] for r in smoke+rows),
        basis='One full-length paired three-policy context per new cell; 50% time and 20% storage margin.')
    assert gate['smoke_and_full_length_replay_verified']
    assert gate['free_disk_bytes'] > estimated_bytes+2*1024**3, 'Insufficient free space.'
    atomic_json(out/'preflight.json', gate)
    print(json.dumps(gate),flush=True)
    return gate


def evaluate(root, out, workers):
    cfg = verify(root, out)
    assert json.loads((out/'preflight.json').read_text())['status']=='passed'
    result = run_phase(cfg, out, 'evaluation', cfg['replications'], cfg['T'], workers)
    verify(root, out)
    return result
