"""Fixed-optimal-variance NIG calibration; unchanged original adaptive MPB."""
import json
from pathlib import Path
import shutil
import time

import numpy as np

from mpb.investigation.nig_article_study import ROOT, atomic_json, digest, fingerprint, verify_frozen
from mpb.investigation.nig_grid81_retuning import policy, batch, open_raw, ranked_table, run_block
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.investigation.nig_map81 import design as map_design

STUDY = '20261105_fixed_optimal_9x9_floor0p625_c_G'
DEFAULT = ROOT/'results/nig_fixed_optimal_grid81'/STUDY
PARENT = ROOT/'configs/nig_environment_robustness/20261105_reference_implementation'
PLAN = ROOT/'configs/nig_environment_robustness/20261105_design.json'
REFERENCE = policy(10, 1.25, .625)


def design():
    plan = json.loads(PLAN.read_text())
    assert plan['primary']['variance_construction'] == 'fixed_optimal'
    cfg = map_design()
    cells = [c for c in cfg['cells'] if c['normalization'] == 'optimal']
    ids = [c['environment'] for c in cells]
    envs = [dict(e, memberships=[m for m in e['memberships'] if m['normalization'] == 'optimal'])
            for e in cfg['environments'] if e['id'] in ids]
    by_id = {e['id']:e for e in envs}
    envs = [by_id[eid] for eid in ids]
    for e in envs:
        e['truth_id'] = fingerprint(dict(study=STUDY, gap=e['gap'], rho=e['rho']))[:16]
    cs = plan['policy']['c_values']; gs = plan['policy']['G_values']; floor = .625
    assert plan['policy']['sigma_floor'] == floor
    assert cfg['grid']['gaps'] == plan['primary']['gaps']
    assert cfg['grid']['variance_ratios'] == plan['primary']['variance_ratios']
    candidates = [policy(g, c, floor) for g in gs for c in cs]
    cfg.update(schema='nig-fixed-optimal-grid81-v1', date='2026-11-05',
        question='At fixed floor .625, which approved c/G setting improves original adaptive NIG MPB across the full fixed-optimal-variance 9x9 domain, and how do warm-up cost, recovery and tails explain the results?',
        hypotheses=['Longer balanced initialization can reduce persistent identification failures but costs G*Delta compulsory regret.',
                    'The inferior-arm variance can alter recovery and exploration even when optimal-arm variance is fixed at one.',
                    'The mean and median comparisons may differ because of rare poor trajectories.'],
        classification='Fresh calibration and independent evaluation on the user-selected domain. Domain choice followed historical evidence; conclusions are conditional on this domain, not an unbiased comparison of construction choices.',
        environments=envs, evaluation_ids=ids, cells=cells,
        grid=dict(cfg['grid'], panels=['optimal'], variance_formula='[1,rho]',
                  variance_ratio_definition='rho=sigma2^2/sigma1^2', construction='fixed_optimal'),
        prior='MPB and TS, both arms: NIG(mu0=0,kappa0=1,alpha0=3,beta0=2); true means (+Delta/2,-Delta/2).',
        initialization='MPB G observations per arm, G in {10,20,30,40,50}, counted in T and regret. TS no forced warm-up.',
        reference=REFERENCE, authorized_changes=['c in {1.125,1.25,1.375}', 'G in {10,20,30,40,50}'],
        frozen='Original real posterior-mean-leader Z; numerical Z fixed within fully relaxed N2 solve; unchanged Bayesian updates, empirical predicted rewards, solver, clock, largest-first-allocation execution and ties. Fixed floor .625 and shared priors.',
        screen=dict(replications=32,candidates=candidates,c_values=cs,floors=[floor],G_values=gs,
                    selection='Exploratory screen only. Retain all 15 candidates for independent refinement; no data-dependent pruning.'),
        refine=dict(replications=512,selection='Evaluate all 15 candidates on independent paired draws in every environment. Select one global minimum equal-cell mean cumulative pseudo-regret. Exact ties retain candidate order. Medians, tails and binding remain diagnostics.'),
        evaluation=dict(replications=1024,reporting_times=[5000,10000,20000],block_size=8,
                        policies='Selected c at all five G values; historical c1.25/G10 reference if distinct; TS. All choices frozen before final draws.'),
        floor_constraint=dict(role='Fixed .625 floor, with exact per-environment binding diagnostics; no strict 70% eligibility cap.',
            user_override='User allows higher binding in some cells but forbids making Z essentially always floor-bound. Floor .625 is fixed; high floors and constant-scale variants are excluded.',
            reporting='Flag cells over 70% as diagnostics. Report checkpoint Z variation and binding with correct/wrong leaders; do not claim adaptation if scales are effectively constant.'),
        randomness=dict(seed_base=20261105191,phases=dict(smoke=8101,benchmark=8202,screen=8303,refine=8404,evaluation=8505),
                        pairing='Independent per-environment/replication PCG64 per-arm reward stacks indexed by each policy own pull count; shared random arm labels. MPB purpose100, TS purpose999. Disjoint phases and new study truth namespace.'),
        inference=dict(bootstrap_seed=20261105192,bootstrap_draws=2000,
                       primary='81 selected-minus-TS paired mean comparisons at T20000, Holm adjusted. Other policy/comparator/horizon families separate. Bootstrap differences of marginal medians and tails are secondary.',
                       G='Frozen selected c at all G10/20/30/40/50 in fresh evaluation. Compare each larger G with G10, including variance regions; no final-data reselection.',
                       objective='Equal weight for all 81 environments. Select by mean regret, never by blue-cell count.'),
        storage=dict(format='nig-grid81-packed-actions-zstd-v2',
                     raw='Reuse verified exact bit-packed actions, Float64 checkpoint arrays, named-array deduplication and whole-stream zstd. Save seeds, reward recipes and hashes. Independently replay every posterior, objective, scale and action regret before saving; byte-check all restored arrays.',
                     reserve_bytes=512*1024**2,analysis_reserve_bytes=512*1024**2),
        accepted_plan_sha256=digest(PLAN),
        exceptions='NIG only. No Nash metrics, depth tuning, prior changes, floor tuning or forced warm-up for TS. Primary study only; alternative constructions and gap-span sensitivity remain separate follow-ups.')
    cfg.pop('policy', None)
    cfg.pop('G', None)
    return cfg


def freeze(out=DEFAULT):
    out=Path(out)
    if (out/'protocol.json').exists(): return verify_frozen(out)
    parent=verify_frozen(PARENT); cfg=design();out.mkdir(parents=True,exist_ok=True)
    shutil.copytree(PARENT/'source_snapshot',out/'source_snapshot')
    shutil.copytree(PARENT/'native',out/'native')
    manifest=json.loads((PARENT/'source_manifest.json').read_text())
    files=['src/mpb/investigation/nig_fixed_optimal_grid81.py',
           'src/mpb/investigation/nig_fixed_optimal_grid81_report.py',
           'src/mpb/investigation/nig_grid81_retuning.py',
           'scripts/run_nig_fixed_optimal_grid81.py',
           'scripts/report_nig_grid81_retuning.py',
           'tests/investigation/test_nig_fixed_optimal_grid81.py',
           str(PLAN.relative_to(ROOT))]
    for rel in files:
        target=out/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,target);manifest[rel]=digest(ROOT/rel)
    cfg.update(source_sha256=fingerprint(manifest),library_sha256=parent['library_sha256'],
               reference_sha256=parent['reference_sha256'],parent_protocol_sha256=fingerprint(parent))
    atomic_json(out/'source_manifest.json',manifest)
    for path in [out/'protocol.json',out/'source_snapshot/protocol.json',ROOT/'configs/nig_fixed_optimal_grid81'/STUDY/'protocol.json']:
        atomic_json(path,cfg)
    shutil.copy2(PARENT/'runtime.json',out/'runtime.json')
    return cfg


def load_values(cfg,out,phase,specs):
    R=cfg[phase]['replications'];ids=cfg['evaluation_ids'];P=len(specs)
    values=np.zeros((len(ids),R,P));binding=np.zeros_like(values)
    for i,eid in enumerate(ids):
        seen=[]
        for raw in sorted((Path(out)/phase/'raw'/eid).glob('*.npz.zst')):
            row=receipt_read(raw.with_suffix('.json.gz'))
            assert row['raw_sha256']==digest(raw) and row['protocol_sha256']==fingerprint(cfg) and row['specs']==specs
            with open_raw(raw) as z:
                refs={str(k):int(v) for k,v in zip(z['_names'],z['_references'])};cache={}
                def get(name):
                    index=refs[name]
                    if index not in cache: cache[index]=z[f'a{index}']
                    return cache[index]
                reps=get('replication_ids');seen.extend(reps.tolist());values[i,reps]=get('final_regret')
                for p,spec in enumerate(specs):
                    counts=get(f'p{p}_mechanism_counts')[:,-1]
                    binding[i,reps,p]=counts[:,1:].sum(axis=1)/(cfg['T']-2*spec['G'])
        assert sorted(seen)==list(range(R)),eid
    return values,binding


def calibration_ranking(cfg,out,phase):
    specs=cfg['screen']['candidates'];values,binding=load_values(cfg,out,phase,specs)
    table,scores=ranked_table(cfg,specs,values,binding)
    table.to_csv(Path(out)/phase/'ranking.csv',index=False)
    np.savez_compressed(Path(out)/phase/'samples.npz',regret=values,binding=binding)
    return scores


def selection_record(cfg,scores):
    specs=cfg['screen']['candidates'];scores=np.asarray(scores)
    assert scores.shape==(15,) and np.isfinite(scores).all()
    assert all(p['sigma_floor']==.625 for p in specs)
    index=int(np.argmin(scores));best=specs[index]
    evaluation=[policy(g,best['c'],.625) for g in cfg['screen']['G_values']]
    if REFERENCE not in evaluation: evaluation.append(REFERENCE)
    evaluation.append(dict(name='TS',N=0,G=0,c=0.,sigma_floor=.625))
    return dict(selected=best,selected_index=index,reference=REFERENCE,candidates=specs,scores=scores.tolist(),
                evaluation_specs=evaluation,selected_before_evaluation=True,protocol_sha256=fingerprint(cfg),
                boundary=dict(c=best['c'] in [min(cfg['screen']['c_values']),max(cfg['screen']['c_values'])],
                              G=best['G'] in [min(cfg['screen']['G_values']),max(cfg['screen']['G_values'])]),
                floor_binding='Fixed .625; never optimized into constant-scale exploration.',
                caution='Minimum of the 15 prespecified settings; not a continuous optimum. Evaluation does not trigger reselection.')


def select(cfg,out):
    out=Path(out)
    if (out/'selection.json').exists():
        record=json.loads((out/'selection.json').read_text())
        assert record['protocol_sha256']==fingerprint(cfg)
        return record
    record=selection_record(cfg,calibration_ranking(cfg,out,'refine'))
    atomic_json(out/'selection.json',record)
    return record


def benchmark_ids(cfg):
    return [e['id'] for e in cfg['environments'] if e['gap'] in [.02,.1,.5]
            and any(np.isclose(e['rho'],r) for r in [1/9,1.,9.])]


def preflight(cfg,out,workers):
    out=Path(out);specs=cfg['screen']['candidates'];ids=benchmark_ids(cfg)
    batch(cfg,out,'smoke',1,120,workers,specs,ids)
    started=time.perf_counter();batch(cfg,out,'benchmark',1,cfg['T'],workers,specs,ids)
    rows=[receipt_read(p) for p in (out/'benchmark/raw').glob('*/*.json.gz')]
    seconds=float(np.mean([r['total_seconds'] for r in rows]));per=float(np.mean([r['saved_bytes'] for r in rows]));E=len(cfg['environments'])
    estimate=int(per*E*(cfg['screen']['replications']+cfg['refine']['replications'])*1.5)
    free=shutil.disk_usage(out).free;reserve=cfg['storage']['reserve_bytes']+cfg['storage']['analysis_reserve_bytes']
    per_unit=seconds/len(specs)/workers
    gate=dict(status='passed' if free>estimate+reserve else 'insufficient_disk',
        estimated_calibration_bytes=estimate,free_disk_bytes=free,reserve_bytes=reserve,
        estimated_calibration_minutes=per_unit*E*(32+512)*15/60*1.35,
        estimated_evaluation_minutes=per_unit*E*1024*7/60*1.35,
        benchmark_wall_seconds=time.perf_counter()-started,benchmark_environments=len(ids),workers=workers,
        smoke_and_byte_checks_passed=True,
        basis='Nine full-T environments, all 15 settings. Calibration storage margin50%; runtime margin35%. Final dense-checkpoint storage measured separately before full evaluation.')
    atomic_json(out/'preflight.json',gate);return gate


def measured_gate(cfg,out,phase,specs,workers):
    """Use frozen-policy prefixes without reading outcomes to make decisions."""
    out=Path(out);ids=benchmark_ids(cfg);prefix=cfg['evaluation']['block_size']
    selected_hash=digest(out/'selection.json') if phase=='evaluation' else None
    batch(cfg,out,phase,prefix,cfg['T'],workers,specs,ids)
    rows=[receipt_read(out/phase/'raw'/eid/'0000.npz.json.gz') for eid in ids]
    estimate=int(np.mean([r['saved_bytes']/r['replications'] for r in rows])*len(cfg['environments'])*cfg[phase]['replications']*1.5)
    free=shutil.disk_usage(out).free;reserve=cfg['storage']['reserve_bytes']+cfg['storage']['analysis_reserve_bytes']
    gate=dict(status='passed' if free>estimate+reserve else 'insufficient_disk',estimated_phase_bytes=estimate,
              free_disk_bytes=free,reserve_bytes=reserve,selection_sha256=selected_hash,
              outcome_use='Bytes and integrity receipts only; prefixes reused unchanged in this phase. No outcome-based design or policy change.')
    atomic_json(out/(phase+'_preflight.json'),gate)
    if selected_hash: assert digest(out/'selection.json')==selected_hash
    return gate
