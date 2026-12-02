"""NIG finite sufficient exploration versus frozen calibrated MPB and TS.

This controlled pilot fixes G and the scale floor. It is not an optimizer of
the full regret bound or an implementation of the asymptotic corollary limit.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from decimal import Decimal,localcontext
from pathlib import Path
import json,math,platform,shutil,time
import numpy as np
from mpb.nig.exact_n2_native import compile_backend,episode
from mpb.investigation.nig_article_study import (ROOT,FIELDS,atomic_json,digest,fingerprint,
    make_bank,seed_words,checkpoints,validate_episode)

DEFAULT=ROOT/'results/nig_sufficient_prior_pilot/20261116_G50_f0p625_T20000_R128'
SELECTION='results/nig_fixed_optimal_grid81/20261105_fixed_optimal_9x9_floor0p625_c_G/selection.json'
POLICIES=['MPB_bound','MPB_calibrated','TS']
PATTERNS=['correct','underestimate_best','overestimate_inferior','both_wrong']
LABELS=['Correct prior means','Underestimate best arm','Overestimate inferior arm','Both errors']


def bound_parameters(kappa):
    """Sufficient over sigma_max<=1 and |mu_0,i-theta_i|<=1.

    B0 <= max(kappa_0,i). The class upper bound is held fixed across prior
    mean patterns. Round the resulting c upward from 60-digit arithmetic.
    """
    with localcontext() as ctx:
        ctx.prec=60;p=Decimal(str(kappa));a=Decimal('2.01');G=Decimal(50);h=Decimal(1);floor=Decimal('.625')
        D=(2*a).sqrt()+p/(G*Decimal(2).ln()).sqrt();A=D*(1+2*h/G);C=1+p/G;eta=h/(2*G)
        threshold=A*C.sqrt()/(floor*(1-eta));c=float(threshold)
        if Decimal.from_float(c)<threshold:c=math.nextafter(c,math.inf)
        return dict(a=float(a),G=50,N=2,sigma_floor=float(floor),c=c,p=float(p),
            sigma_max_upper=1.,absolute_prior_mean_error_upper=1.,B0_upper=float(p),
            D_upper=float(D),A_upper=float(A),C=float(C),eta=float(eta),
            threshold_decimal=str(threshold),rounding='Upward from 60-digit Decimal arithmetic')


def design():
    selected=json.loads((ROOT/SELECTION).read_text())['selected']
    assert (selected['N'],selected['G'],selected['c'],selected['sigma_floor'])==(2,50,1.125,.625)
    theta=[.05,-.05];variances=[1.,1.];means=[[.05,-.05],[-.95,-.05],[.05,.95],[-.95,.95]]
    envs=[]
    for kappa in [1,10,100]:
        for pattern,mu0 in zip(PATTERNS,means):
            envs.append(dict(id=f'{pattern}_k{kappa}',family='NIG',M=2,theta=theta,variances=variances,
                truth_id=fingerprint(dict(theta=theta,variances=variances))[:16],pattern=pattern,strength=kappa,
                prior=dict(mu_0=mu0,kappa_0=[kappa,kappa],alpha_0=[3.,3.],beta_0=[2.,2.]),
                bound=bound_parameters(kappa)))
    return dict(schema='nig-sufficient-prior-pilot-v1',date='2026-11-16',family='NIG',
        T=20000,N=2,G=50,replications=128,policies=POLICIES,environments=envs,
        classification='Prospective exploratory NIG pilot following BB findings. No prior-condition filtering, no new empirical coefficient tuning, no assumed superiority.',
        question='Does finite sufficient exploration reduce failures from wrong NIG prior means, and what regret cost does it impose under correct and incorrect priors?',
        hypotheses=['A strong underestimated best-arm prior may suppress corrective observations.',
            'The NIG variance update may change recovery relative to BB; no cross-family equivalence is assumed.',
            'Sufficient exploration may improve recovery while increasing ordinary exploration cost.'],
        calibration=dict(source=SELECTION,sha256=digest(ROOT/SELECTION),selected=selected,
            transfer='Original independently calibrated c=1.125,floor=.625,G=50,N=2 retained without prior-specific tuning.'),
        bound_selection='Finite sufficient condition at a=2.01,N=2,G=50,floor=.625, using declared class bounds sigma_max<=1 and max_i |mu_0,i-theta_i|<=1. Hence B0<=p; c is fixed across all four mean patterns at a given kappa. This uses valid scale/error bounds; it is not parameter-free or an exact per-instance C1 minimum.',
        information='All policies share identical NIG priors. Bound selection additionally assumes valid class-wide noise and mean-error bounds; those bounds are not estimated from evaluation rewards. Correct-mean priors are oracle controls. Their inclusion does not imply practical knowledge of true means.',
        prior_design='Vary mean locations and kappa_0 only; alpha_0=3,beta_0=2 remain fixed, with prior expected observation variance 1. Kappa is mean precision, not joint mean/variance prior strength. Mean errors have magnitude 1 (one observation standard deviation, ten gaps).',
        formulation=dict(reference='/Users/ffg/Downloads/formulation_proof.tex',
            variant='Existing exact native N=2 fully relaxed adaptive NIG planner; canonical implementations unchanged.',
            gamma='c*sqrt(log(k+1))*Z(k)/sigma_hat_i(x(k+n))',
            Z='max(sigma_floor,sigma_hat_a(x(k))); a is real-state posterior-mean leader.',
            frozen='Numerical Z, empirical rewards and real decision clock remain fixed within each solve.',
            execution='Largest first allocation; uniform over exact allocation ties. Existing smallest-permuted-label leader tie rule, allowed by supplied formulation.',
            clock='k=completed observations+1; N fixed through final decision.',
            initialization='Both MPBs: G=50 per arm in common round-robin order, included in T and regret. TS: no forced warm-up.',
            TS='Unchanged native hierarchical Gamma precision / Normal mean posterior sampler.'),
        randomness=dict(seed_base=2026111661,phases=dict(smoke=101,benchmark=202,evaluation=303),
            pairing='Shared Gaussian per-arm stacks indexed by own pull count, shared randomized labels, independent policy RNG streams. Same truth and replicate share banks across all 12 prior conditions.',
            purpose=dict(bank=0,permutation=1,MPB_bound=100,MPB_calibrated=101,TS=999),
            inference='Replicate is independent; prior conditions sharing a bank are not independent pooled observations.'),
        diagnostics=dict(stride=100,late_window=2000,
            late_failure='At most 10% optimal-arm selections in the final 2000 decisions.',
            recovery='Current posterior leader and first saved correct leader after warm-up; checkpoint-censored, not permanent recovery.',
            raw='Lossless packed actions, float64 checkpoint states and plans, counts, timing, and exact bank recipe/checksum. Full reward bank stored once per phase/replicate.'),
        inference=dict(bootstrap_draws=2000,bootstrap_seed=2026111662,
            intervals='Pointwise paired Student-t mean differences, paired bootstrap check, Wilson failure-rate intervals; exploratory, not simultaneous confirmatory tests.',
            caveats='One gap, one noise setting, one error magnitude, 128 replicates. No estimated frequency of bad priors and no variance-prior misspecification sweep.'),
        exceptions='No Nash metrics. No depth or arm-count sweep. Fully relaxed planning has no one-hot current candidate values. Fixed floor and G deliberately isolate exploration calibration; corollary approaches also require changing these quantities.',
        source_sha256='development',library_sha256='development')


def specs(e):
    return [dict(name='MPB_bound',c=e['bound']['c'],sigma_floor=.625),
            dict(name='MPB_calibrated',c=1.125,sigma_floor=.625),dict(name='TS',c=0.,sigma_floor=.625)]


def verify(out=DEFAULT):
    cfg=json.loads((out/'protocol.json').read_text());manifest=json.loads((out/'source_manifest.json').read_text())
    assert cfg==json.loads((out/'source_snapshot/protocol.json').read_text())
    assert fingerprint(manifest)==cfg['source_sha256'] and digest(out/'nig.dylib')==cfg['library_sha256']
    for rel,sha in manifest.items():assert digest(ROOT/rel)==digest(out/'source_snapshot'/rel)==sha,rel
    return cfg


def freeze(out=DEFAULT):
    if (out/'protocol.json').exists():return verify(out)
    cfg=design();out.mkdir(parents=True,exist_ok=True)
    paths=['AGENTS.md','pyproject.toml','background_docs/thesis_project.md','background_docs/MPB_formulation.tex',
        'background_docs/MPB_EMPIRICAL_ANALYSIS_STANDARD.md',SELECTION,
        'src/mpb/nig/native/exact_n2_study.cpp','src/mpb/nig/exact_n2_native.py','src/mpb/nig/exact_n2.py',
        'src/mpb/nig/belief.py','src/mpb/investigation/nig_article_study.py',
        'src/mpb/investigation/nig_sufficient_prior_pilot.py','scripts/run_nig_sufficient_prior_pilot.py',
        'tests/nig/test_sufficient_prior_pilot.py','tests/nig/test_exact_n2_native.py']
    manifest={}
    for rel in paths:
        target=out/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,target);manifest[rel]=digest(target)
    for name in ['template_paper.tex','formulation_proof.tex']:
        original=Path('/Users/ffg/Downloads')/name
        shutil.copy2(original,out/'source_snapshot'/name);cfg[name+'_sha256']=digest(original)
    command=compile_backend(out/'nig.dylib')
    cfg.update(source_sha256=fingerprint(manifest),library_sha256=digest(out/'nig.dylib'))
    atomic_json(out/'source_manifest.json',manifest)
    for path in [out/'protocol.json',out/'source_snapshot/protocol.json',ROOT/'configs/nig_sufficient_prior_pilot/20261116/protocol.json']:atomic_json(path,cfg)
    atomic_json(out/'runtime.json',dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),compile_command=command))
    return cfg


def load_raw(path):
    with np.load(path,allow_pickle=False) as f:a={k:f[k] for k in f.files}
    a['actions']=np.unpackbits(a.pop('actions_packed'),axis=-1,count=int(a['observations'][-1]),bitorder='little')
    return a


def policy_view(a,p):
    return {key:(value if key in ['observations','permutation'] else value[p]) for key,value in a.items()}


def run_context(cfg,out,phase,e,rep,T):
    start=time.perf_counter();path=out/phase/'raw'/e['id']/f'{rep:04d}.npz';receipt=path.with_suffix('.json')
    if receipt.exists():
        row=json.loads(receipt.read_text());assert row['protocol_sha256']==fingerprint(cfg) and row['raw_sha256']==digest(path)
        return row
    if path.exists():raise RuntimeError(f'Unreceipted output: {path}')
    bank,perm,recipe=make_bank(cfg,phase,e,rep,T);cp=checkpoints(cfg,T,2)
    prior=np.array([e['prior'][key] for key in FIELDS]);outputs=[];regrets=[];native=[]
    for spec in specs(e):
        words=seed_words(cfg,phase,e,rep,cfg['randomness']['purpose'][spec['name']])
        seed=int(np.random.SeedSequence(words).generate_state(1,dtype=np.uint64)[0]);native.append(seed)
        a=episode(out/'nig.dylib',prior,bank,perm,cp,spec['c'],spec['sigma_floor'],50,seed,ts=spec['name']=='TS')
        regrets.append(validate_episode(a,e,bank,perm,spec,50));outputs.append(a)
    np.testing.assert_array_equal(outputs[0]['actions'][:100],outputs[1]['actions'][:100])
    np.testing.assert_array_equal(outputs[0]['states'][np.searchsorted(cp,100)],outputs[1]['states'][np.searchsorted(cp,100)])
    a={key:np.array([v[key] for v in outputs]) for key in outputs[0] if key!='observations'}
    a.update(observations=cp,permutation=perm)
    packed={key:val for key,val in a.items() if key!='actions'};packed['actions_packed']=np.packbits(a['actions'],axis=-1,bitorder='little')
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**packed)
    tmp.replace(path);restored=load_raw(path)
    for key,val in a.items():np.testing.assert_array_equal(restored[key],val,err_msg=key)
    row=dict(environment=e['id'],rep=rep,phase=phase,T=T,protocol_sha256=fingerprint(cfg),source_sha256=cfg['source_sha256'],
        library_sha256=cfg['library_sha256'],raw=str(path.relative_to(out)),raw_sha256=digest(path),
        bank_recipe=recipe,bank_path=f'{phase}/banks/{rep:04d}.npy',permutation=perm.tolist(),native_seeds=native,
        policy_specs=specs(e),final_regret=regrets,all_policy_episodes_replayed=True,lossless_roundtrip_verified=True,
        decision_calls=a['decision_calls'].tolist(),simulation_seconds=a['simulation_seconds'].tolist(),
        saved_bytes=path.stat().st_size,total_seconds=time.perf_counter()-start)
    atomic_json(receipt,row);return row


def batch(cfg,out,phase,reps,T,workers=4):
    start=time.perf_counter();rows=[];total=reps*len(cfg['environments'])
    # One preserved, exact float64 bank per replication, common across prior cells.
    bankdir=out/phase/'banks';bankdir.mkdir(parents=True,exist_ok=True)
    for r in range(reps):
        bank,_,_=make_bank(cfg,phase,cfg['environments'][0],r,T);path=bankdir/f'{r:04d}.npy'
        if path.exists():np.testing.assert_array_equal(np.load(path),bank)
        else:np.save(path,bank)
    atomic_json(out/phase/'progress.json',dict(status='running',completed=0,total=total))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(run_context,cfg,out,phase,e,r,T) for r in range(reps) for e in cfg['environments']]
            for job in as_completed(jobs):
                rows.append(job.result())
                if len(rows)%192==0 or len(rows)==total:
                    state=dict(status='running',completed=len(rows),total=total,seconds=time.perf_counter()-start)
                    atomic_json(out/phase/'progress.json',state);print(json.dumps(state),flush=True)
    except BaseException as ex:
        atomic_json(out/phase/'progress.json',dict(status='failed',completed=len(rows),total=total,error=repr(ex)));raise
    rows.sort(key=lambda x:(x['environment'],x['rep']));atomic_json(out/phase/'receipts.json',rows)
    atomic_json(out/phase/'progress.json',dict(status='complete',completed=total,total=total,seconds=time.perf_counter()-start,
        saved_bytes=sum(x['saved_bytes'] for x in rows)+sum(p.stat().st_size for p in bankdir.glob('*.npy'))))
    return rows


def preflight(cfg,out=DEFAULT,workers=4):
    batch(cfg,out,'smoke',1,400,workers)
    start=time.perf_counter();rows=batch(cfg,out,'benchmark',1,cfg['T'],workers)
    seconds=time.perf_counter()-start;estimate=max(x['saved_bytes'] for x in rows)*12*cfg['replications']*1.2+200_000_000
    free=shutil.disk_usage(out).free;assert estimate<free-500_000_000
    result=dict(status='passed',smoke_contexts=12,benchmark_contexts=12,estimated_evaluation_seconds=seconds*cfg['replications'],
        estimated_storage_bytes=estimate,free_disk_bytes=free,all_episode_rewards_states_objectives_replayed=True)
    atomic_json(out/'preflight.json',result);print(json.dumps(result),flush=True)
