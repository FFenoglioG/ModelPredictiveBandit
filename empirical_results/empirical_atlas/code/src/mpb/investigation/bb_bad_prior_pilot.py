"""Paired BB prior-mean/strength pilot using the existing exact N=2 backend.

No algorithm code is changed. The latest user instruction explicitly keeps
this study in BB, overriding the older NIG-only prior-study note in AGENTS.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, localcontext
from pathlib import Path
import copy
import json
import math
import platform
import shutil
import time
import numpy as np
from mpb.bb.uniform_comparison_native import compile_backend
from mpb.investigation.bb_uniform_comparison import run_context, verify, POLICIES, SELECTION
from mpb.investigation.bb_paper_study import atomic_json, digest, fingerprint

ROOT=Path(__file__).resolve().parents[3]
DEFAULT=ROOT/'results/bb_bad_prior_pilot/20261116_G10_T20000_R128'
PATTERNS=['correct','underestimate_best','overestimate_inferior','both_wrong']
LABELS=['Correct prior means','Underestimate best arm','Overestimate inferior arm','Both errors']


def bound_coefficient(p):
    """Round the sufficient BB threshold upward, with N=2,G=10,a=1.01."""
    with localcontext() as context:
        context.prec=60
        p=Decimal(str(p));G=Decimal(10);h=Decimal(1);a=Decimal('1.01')
        denominator=(1+(p+1)/G).sqrt()**-1-h/(2*G)
        assert denominator>0
        numerator=a.sqrt()+(p+h)/(G*Decimal(2).ln()).sqrt()
        threshold=numerator/denominator
        cv=float(threshold)
        if Decimal.from_float(cv)<threshold:cv=math.nextafter(cv,math.inf)
        return dict(cv=cv,threshold_decimal=str(threshold),denominator=float(denominator),
                    a=1.01,N=2,G=10,p_max=float(p),rounding='Upward from 60-digit Decimal threshold')


def design():
    selection=json.loads((ROOT/SELECTION).read_text())
    assert selection['selected_cv']==.375
    theta=[.6,.5];prior_means=[[.6,.5],[.2,.5],[.6,.9],[.2,.9]]
    envs=[]
    for p in [2,10,100]:
        for pattern,mu in zip(PATTERNS,prior_means):
            alpha=[p*v for v in mu];beta=[p-x for x in alpha]
            envs.append(dict(id=f'{pattern}_p{p}',family='BB',M=2,theta=theta,
                truth_id=fingerprint(dict(theta=theta))[:16],pattern=pattern,strength=p,
                prior_means=mu,prior=dict(alpha=alpha,beta=beta),
                bound=bound_coefficient(p)))
    return dict(schema='bb-bad-prior-pilot-v1',date='2026-11-16',family='BB',T=20000,replications=128,
        environments=envs,policies=POLICIES,planning=dict(N=2,Gs=[10,10],calibrated_cv=.375),
        classification='Prospective exploratory pilot; one truth, 12 prior conditions; no retuning or outcome-based filtering.',
        user_scope='User explicitly corrected the family to BB on 2026-11-16; supersedes older NIG-only prior-study note.',
        research_question='Can bound-selected exploration recover from confidently wrong Beta priors, and what does it cost with correct prior means?',
        hypotheses=['Underestimating the best arm can suppress corrective observations.',
            'Overestimating the inferior arm can be corrected through its repeated observations.',
            'Increasing prior strength can increase persistence, while bound selection also increases exploration cost.',
            'No policy superiority is assumed. Correct-mean controls occur at every strength.'],
        prior_design='alpha_i=strength*prior_mean_i; beta_i=strength*(1-prior_mean_i). Equal total mass on both arms. Wrong mean errors have magnitude 0.4. Correct means use simulator truth as an oracle control, shared by all policies.',
        calibration=dict(source=SELECTION,sha256=digest(ROOT/SELECTION),cv=.375,G=10,N=2,T=20000,
            transfer='Existing independent uniform-prior calibration transferred unchanged; no bad-prior-specific retuning.'),
        bound_selection='The theorem threshold at a=1.01,N=2,G=10 for each known prior mass. Held fixed across all prior-mean patterns at that strength. No true means are used in coefficient selection.',
        formulation=dict(variant='Existing fully relaxed N=2 BB reference/article planner, exact finite branch reduction, largest-first-allocation execution.',
            index='mu_i(x)+cv*sqrt(log(k+1)/(alpha_i+beta_i+1))',
            prediction='Empirical reward means and real decision index fixed throughout each constrained solve.',
            initialization='Both MPBs: identical G=10 round-robin observations per arm, included in regret and T. TS: no forced warm-up, acts from decision one.',
            TS='Existing log-Gamma Beta-logit sampler, unchanged.',clock='k=completed observations+1'),
        randomness=dict(seed_base=2026111691,phases=dict(smoke=101,benchmark=202,evaluation=303),
            pairing='Shared Bernoulli per-arm stacks by own pull count and randomized labels. Same reward stacks and policy seeds across all 12 prior conditions for each replicate. Independent RNGs across policies.',
            inference='Replication is the independent unit; conditions within a replication are paired, never treated as independent pooled runs.'),
        diagnostics=dict(late_window=2000,late_failure='At most 10% optimal selections in final 2000 decisions.',
            recovery='Current posterior leader and first saved correct leader at or after 20; checkpoint-censored, not permanent recovery.',
            raw='Existing lossless packed actions and observed reward prefixes, checkpoint counts/successes, full N=2 plans and timings.'),
        inference=dict(intervals='Pointwise paired t intervals; Wilson event-rate intervals; paired bootstrap checks for mean differences.',
            bootstrap_draws=2000,bootstrap_seed=2026111692,
            caveats='Pilot intervals are not simultaneous. q99 and rare-failure estimates are imprecise at 128 replications. One truth and one error magnitude; no frequency-of-bad-priors claim.'),
        exceptions='No Nash metrics; N and M fixed. No one-hot candidate values because all planning stages are relaxed. No claims about independent effects of depth or arbitrary-prior optimal calibration.',
        source_sha256='development',library_sha256='development')


def condition_config(cfg,e):
    local=copy.deepcopy(cfg)
    local['planning']['cvs']=[e['bound']['cv'],cfg['planning']['calibrated_cv']]
    return local


def freeze(out=DEFAULT):
    if (out/'protocol.json').exists():return verify(ROOT,out)
    cfg=design();out.mkdir(parents=True,exist_ok=True)
    paths=['AGENTS.md','pyproject.toml','background_docs/thesis_project.md','background_docs/MPB_formulation.tex',
        'background_docs/MPB_EMPIRICAL_ANALYSIS_STANDARD.md','background_docs/chapter2_reference/formulation_proof.tex',SELECTION,
        'src/mpb/bb/native/kb_optimal_study.cpp','src/mpb/bb/native/uniform_comparison.cpp',
        'src/mpb/bb/uniform_comparison_native.py','src/mpb/bb/exact_n2_native.py','src/mpb/bb/exact_n2.py',
        'src/mpb/investigation/bb_uniform_comparison.py','src/mpb/investigation/bb_paper_study.py',
        'src/mpb/investigation/bb_bad_prior_pilot.py','scripts/run_bb_bad_prior_pilot.py',
        'tests/bb/test_bad_prior_pilot.py','tests/bb/test_uniform_comparison.py','tests/bb/test_fixed_warmup.py']
    manifest={}
    for rel in paths:
        target=out/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,target);manifest[rel]=digest(target)
    paper=Path('/Users/ffg/Downloads/template_paper.tex')
    shutil.copy2(paper,out/'source_snapshot/paper_reference.tex')
    cfg['paper_reference_sha256']=digest(paper)
    command=compile_backend(out/'backend.dylib')
    cfg.update(source_sha256=fingerprint(manifest),library_sha256=digest(out/'backend.dylib'))
    atomic_json(out/'source_manifest.json',manifest);atomic_json(out/'protocol.json',cfg)
    atomic_json(out/'source_snapshot/protocol.json',cfg)
    atomic_json(ROOT/'configs/bb_bad_prior_pilot/20261116/protocol.json',cfg)
    for e in cfg['environments']:atomic_json(out/'conditions'/f"{e['id']}.json",condition_config(cfg,e))
    atomic_json(out/'runtime.json',dict(python=platform.python_version(),numpy=np.__version__,
        platform=platform.platform(),compile_command=command))
    return cfg


def batch(cfg,out,phase,reps,T,workers):
    rows=[];start=time.perf_counter();total=len(cfg['environments'])*reps
    atomic_json(out/phase/'progress.json',dict(status='running',completed=0,total=total))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(run_context,condition_config(cfg,e),out,phase,e,r,T)
              for r in range(reps) for e in cfg['environments']]
        for future in as_completed(jobs):
            rows.append(future.result())
            if len(rows)%96==0 or len(rows)==total:
                state=dict(status='running',completed=len(rows),total=total,seconds=time.perf_counter()-start)
                atomic_json(out/phase/'progress.json',state);print(json.dumps(state),flush=True)
    rows.sort(key=lambda r:(r['environment'],r['rep']))
    atomic_json(out/phase/'receipts.json',rows)
    atomic_json(out/phase/'progress.json',dict(status='complete',completed=total,total=total,
        seconds=time.perf_counter()-start,saved_bytes=sum(r['saved_bytes'] for r in rows)))
    return rows


def preflight(cfg,out,workers=4):
    batch(cfg,out,'smoke',1,400,workers)
    start=time.perf_counter();rows=batch(cfg,out,'benchmark',1,cfg['T'],workers)
    seconds=time.perf_counter()-start
    estimate=max(r['saved_bytes'] for r in rows)*len(rows)*cfg['replications']*1.2+150_000_000
    free=shutil.disk_usage(out).free
    assert estimate<free-300_000_000
    result=dict(status='passed',smoke_contexts=12,benchmark_contexts=12,
        estimated_evaluation_seconds=seconds*cfg['replications'],estimated_storage_bytes=estimate,
        free_disk_bytes=free,all_smoke_and_benchmark_trajectories_replayed=True)
    atomic_json(out/'preflight.json',result);print(json.dumps(result),flush=True)

