"""Three prospective NIG extensions; historical policies and studies unchanged."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path
import json, math, platform, shutil, time
import numpy as np
from mpb.nig.exact_n2_native import compile_backend, episode
from mpb.investigation.nig_article_study import (
    ROOT, FIELDS, atomic_json, digest, fingerprint, checkpoints, validate_episode)
from mpb.investigation.nig_sufficient_prior_pilot import (
    SELECTION, design as previous_design, load_raw, policy_view)

BASE = ROOT/'results/nig_exploration_extensions/20261116_T20000_R128'
STUDIES = ['variance_prior', 'floor_threshold', 'variance_assignment']
TITLES = ['Variance-prior accuracy and concentration',
          'Exploration floor along the sufficient threshold',
          'Which arm is noisier?']


def bound_parameters(kappa, floor=.625):
    with localcontext() as ctx:
        ctx.prec=60
        p=Decimal(str(kappa)); f=Decimal(str(floor)); G=Decimal(50)
        a=Decimal('2.01'); h=Decimal(1)
        D=(2*a).sqrt()+p/(G*Decimal(2).ln()).sqrt()
        A=D*(1+2*h/G); C=1+p/G; eta=h/(2*G)
        threshold=A*C.sqrt()/(f*(1-eta)); c=float(threshold)
        if Decimal.from_float(c)<threshold: c=math.nextafter(c,math.inf)
        return dict(a=float(a),N=2,G=50,p=float(p),sigma_floor=float(f),c=c,
                    sigma_max_upper=1.,absolute_prior_mean_error_upper=1.,B0_upper=float(p),
                    D_upper=float(D),A_upper=float(A),C=float(C),eta=float(eta),
                    threshold_decimal=str(threshold),rounding='Upward from 60-digit Decimal arithmetic')


def environment(eid, pattern, kappa, alpha=3, expected=(1.,1.), variances=(1.,1.), **extra):
    theta=[.05,-.05]; variances=list(variances)
    return dict(id=eid,family='NIG',M=2,theta=theta,variances=variances,
        truth_id=fingerprint(dict(theta=theta,variances=variances))[:16],
        pattern=pattern,strength=kappa,alpha=alpha,prior_expected_variances=list(expected),
        prior=dict(mu_0=theta if pattern=='correct' else [-.95,-.05],
                   kappa_0=[kappa,kappa],alpha_0=[alpha,alpha],
                   beta_0=[(alpha-1)*v for v in expected]),**extra)


def design(study):
    index=STUDIES.index(study); cfg=previous_design()
    cfg.update(schema='nig-exploration-extensions-v1',study=study,title=TITLES[index],
        classification='Prospective exploratory extension. All three grids fixed before any extension evaluation. Fresh seeds, no empirical retuning or condition selection.',
        source_sha256='development',library_sha256='development')
    cfg['randomness']=dict(seed_base=2026111680+index,phases=dict(smoke=101,benchmark=202,evaluation=303),
        pairing='One common iid standard-normal bank per replicate, transformed by each true mean and standard deviation. Per-arm stacks indexed by own pull count; shared random labels. Same standard draws across all conditions within a study. Separate seeds between studies and the earlier pilot.',
        policy_rng='Independent bound/calibrated/TS streams; bound-floor variants share a tie RNG seed. Prior conditions share their policy seed. No marginal reward law is changed.',
        inference='Replicates independent; shared-bank conditions are not independent pooled observations.')
    cfg['inference'].update(bootstrap_seed=2026111690+index,
        caveats='128 exploratory paired replications per condition, one gap and one absolute mean-error magnitude. Pointwise intervals, no joint confidence claim. No population frequency of prior errors is assumed.')
    cfg['bound_selection']='a=2.01, N=2, G=50, sufficient c under fixed declared class bounds sigma_max<=1 and absolute mean-prior error<=1; B0<=max kappa_0. c fixed across mean/variance-prior patterns at given kappa and floor. No minimization of E[L^2] or claim of necessary exploration.'
    cfg['exceptions']='No Nash metrics or depth/arm-count sweep. Fully relaxed N=2 exact constrained planner; no one-hot candidate values. Empirical calibration frozen from original independent study. Floor variants are named separately; original policy unchanged.'
    cfg['diagnostics']['raw']='Packed actions, checkpoint states and plans, counts/timing; exact standard-normal bank, transform and seeds saved. All episodes independently replayed before receipt.'
    if study=='variance_prior':
        envs=[]
        for alpha in [3,30,100]:
            for pattern in ['correct','underestimate_best']:
                for expected in [.25,1.,4.]:
                    envs.append(environment(f'{pattern}_a{alpha}_v{expected:g}',pattern,10,alpha,[expected]*2,
                        x=expected,facet=f'{pattern}_a{alpha}',variance_profile='common'))
        cfg.update(question='How do variance-prior accuracy and concentration affect protection and exploration cost?',
            hypotheses=['Low variance priors may suppress exploration until corrected or stopped by the floor.',
                        'High variance priors may increase global exploration through the current leader scale.',
                        'Strong variance priors may prolong these effects; no policy ranking is assumed.'],
            prior_design='Two mean patterns x three prior expected variances {.25,1,4} x alpha {3,30,100}. kappa=10. beta=(alpha-1)*expected variance. True variances both 1. Changing expected variance also changes marginal prior mean variance at fixed kappa; alpha changes concentration while preserving those second moments.')
    elif study=='floor_threshold':
        envs=[]
        for kappa in [10,100]:
            for profile,alpha,expected in [('standard',3,1.),('strong_high_variance',100,4.)]:
                for pattern in ['correct','underestimate_best']:
                    envs.append(environment(f'{pattern}_k{kappa}_{profile}',pattern,kappa,alpha,[expected]*2,
                        x=kappa,facet=profile,variance_profile=profile))
        cfg.update(question='Can changing the floor along the sufficient threshold reduce exploration cost while retaining protection?',
            hypotheses=['Raising the floor with threshold c fixes minimum cZ and limits scale-driven increases.',
                        'Finite floor may reduce cost without attaining the leading-coefficient infimum.',
                        'Moderate and severe mean bias may still impose different unavoidable costs under this threshold.'],
            prior_design='kappa {10,100} x correct/underestimated-best means x standard variance prior (alpha=3,Evariance=1) or strongly high variance prior (alpha=100,Evariance=4). These eight contexts are specified before seeing variance-prior extension results.',
            floors=[.3125,.625,1.25,2.5,5.],
            floor_identity='At threshold cZ=A*sqrt(C)/(1-eta)*max(1,sigma_hat_leader/floor). G fixed: this is only the floor part of the corollary limit.')
    else:
        envs=[]
        profiles=[('equal',[1.,1.]),('best_noisier_4',[1.,.25]),('inferior_noisier_4',[.25,1.]),
                  ('best_noisier_16',[1.,.0625]),('inferior_noisier_16',[.0625,1.])]
        for pattern in ['correct','underestimate_best']:
            for pos,(profile,variances) in enumerate(profiles):
                envs.append(environment(f'{pattern}_{profile}',pattern,10,3,variances,variances,
                    x=pos,facet=pattern,variance_profile=profile))
        cfg.update(question='Does the allocation of observation noise to the best or inferior arm change the protection-cost trade-off?',
            hypotheses=['The posterior leader scale can differ persistently when true arm variances differ.',
                        'A low-noise inferior leader may limit corrective exploration of a noisy best arm.',
                        'Noise assignment may interact with prior-mean bias and the scale floor.'],
            prior_design='Five true variance assignments (1,1),(1,.25),(.25,1),(1,.0625),(.0625,1), crossed with two mean patterns. kappa=10, alpha=3, prior expected variances equal true variances for every policy (oracle variance controls). sigma_max=1 and gap=.1 fixed. Prior mean error stays at absolute magnitude 1, so its size in best-arm standard deviations changes; no pure standardized-error comparison is claimed.')
    for e in envs:
        floors=cfg.get('floors',[.625]); e['bounds']=[bound_parameters(e['strength'],f) for f in floors]
        e['control_id']=e['id'].replace('underestimate_best','correct')
    cfg['environments']=envs
    cfg['policies']=[s['name'] for s in specs(envs[0])]
    return cfg


def specs(e):
    multi=len(e['bounds'])>1
    return [dict(name=f"MPB_bound_f{b['sigma_floor']:g}" if multi else 'MPB_bound',
                 label=f"Bound floor {b['sigma_floor']:g}" if multi else 'Bound-selected MPB',
                 c=b['c'],sigma_floor=b['sigma_floor'],purpose=100) for b in e['bounds']]+[
        dict(name='MPB_calibrated',label='Calibrated MPB',c=1.125,sigma_floor=.625,purpose=101),
        dict(name='TS',label='TS',c=0.,sigma_floor=.625,purpose=999)]


def words(cfg,phase,rep,purpose):
    return [cfg['randomness']['seed_base'],cfg['randomness']['phases'][phase],rep,purpose]


def make_bank(cfg,phase,e,rep,T):
    normal=np.random.default_rng(words(cfg,phase,rep,0)).standard_normal((T,2))
    bank=np.asarray(e['theta'])+normal*np.sqrt(e['variances'])
    perm=np.random.default_rng(words(cfg,phase,rep,1)).permutation(2)
    recipe=dict(seed_words=words(cfg,phase,rep,0),generator='NumPy PCG64 standard_normal',shape=[T,2],
        standard_sha256=sha256(normal.tobytes()).hexdigest(),reward_sha256=sha256(bank.tobytes()).hexdigest(),
        transform='theta + standard_normal*sqrt(variances)',theta=e['theta'],variances=e['variances'])
    return bank,perm,recipe


def verify(out):
    cfg=json.loads((out/'protocol.json').read_text()); manifest=json.loads((out/'source_manifest.json').read_text())
    assert cfg==json.loads((out/'source_snapshot/protocol.json').read_text())
    assert fingerprint(manifest)==cfg['source_sha256'] and digest(out/'nig.dylib')==cfg['library_sha256']
    for rel,sha in manifest.items(): assert digest(ROOT/rel)==digest(out/'source_snapshot'/rel)==sha,rel
    return cfg


def freeze(study):
    out=BASE/study
    if (out/'protocol.json').exists(): return verify(out)
    cfg=design(study); out.mkdir(parents=True,exist_ok=True)
    paths=['AGENTS.md','pyproject.toml','background_docs/thesis_project.md','background_docs/MPB_formulation.tex',
        'background_docs/MPB_EMPIRICAL_ANALYSIS_STANDARD.md',SELECTION,
        'src/mpb/nig/native/exact_n2_study.cpp','src/mpb/nig/exact_n2_native.py','src/mpb/nig/exact_n2.py',
        'src/mpb/nig/belief.py','src/mpb/investigation/nig_article_study.py',
        'src/mpb/investigation/nig_sufficient_prior_pilot.py',
        'src/mpb/investigation/nig_exploration_extensions.py','scripts/run_nig_exploration_extensions.py',
        'tests/nig/test_exploration_extensions.py']
    manifest={}
    for rel in paths:
        target=out/'source_snapshot'/rel; target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,target); manifest[rel]=digest(target)
    for name in ['template_paper.tex','formulation_proof.tex']:
        original=Path('/Users/ffg/Downloads')/name
        shutil.copy2(original,out/'source_snapshot'/name); cfg[name+'_sha256']=digest(original)
    command=compile_backend(out/'nig.dylib')
    cfg.update(source_sha256=fingerprint(manifest),library_sha256=digest(out/'nig.dylib'))
    atomic_json(out/'source_manifest.json',manifest)
    for path in [out/'protocol.json',out/'source_snapshot/protocol.json',ROOT/'configs/nig_exploration_extensions/20261116'/f'{study}.json']:
        atomic_json(path,cfg)
    atomic_json(out/'runtime.json',dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),compile_command=command))
    return cfg


def run_context(cfg,out,phase,e,rep,T):
    started=time.perf_counter(); path=out/phase/'raw'/e['id']/f'{rep:04d}.npz'; receipt=path.with_suffix('.json')
    if receipt.exists():
        row=json.loads(receipt.read_text()); assert row['protocol_sha256']==fingerprint(cfg) and row['raw_sha256']==digest(path)
        return row
    if path.exists(): raise RuntimeError(f'Unreceipted raw file {path}')
    bank,perm,recipe=make_bank(cfg,phase,e,rep,T); cp=checkpoints(cfg,T,2)
    prior=np.array([e['prior'][k] for k in FIELDS]); outputs=[]; regrets=[]; seeds=[]
    for spec in specs(e):
        seed=int(np.random.SeedSequence(words(cfg,phase,rep,spec['purpose'])).generate_state(1,dtype=np.uint64)[0]); seeds.append(seed)
        a=episode(out/'nig.dylib',prior,bank,perm,cp,spec['c'],spec['sigma_floor'],cfg['G'],seed,ts=spec['name']=='TS')
        regrets.append(validate_episode(a,e,bank,perm,spec,cfg['G'])); outputs.append(a)
    for a in outputs[1:-1]:
        np.testing.assert_array_equal(outputs[0]['actions'][:100],a['actions'][:100])
        np.testing.assert_array_equal(outputs[0]['states'][np.searchsorted(cp,100)],a['states'][np.searchsorted(cp,100)])
    arrays={key:np.array([a[key] for a in outputs]) for key in outputs[0] if key!='observations'}
    arrays.update(observations=cp,permutation=perm)
    packed={key:val for key,val in arrays.items() if key!='actions'}
    packed['actions_packed']=np.packbits(arrays['actions'],axis=-1,bitorder='little')
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez_compressed(f,**packed)
    tmp.replace(path); restored=load_raw(path)
    for key,val in arrays.items(): np.testing.assert_array_equal(restored[key],val,err_msg=key)
    row=dict(environment=e['id'],replication=rep,phase=phase,T=T,protocol_sha256=fingerprint(cfg),
        source_sha256=cfg['source_sha256'],library_sha256=cfg['library_sha256'],raw=str(path.relative_to(out)),
        raw_sha256=digest(path),bank_recipe=recipe,standard_bank_path=f'{phase}/standard_banks/{rep:04d}.npy',
        permutation=perm.tolist(),native_seeds=seeds,policy_specs=specs(e),final_regret=regrets,
        all_policy_episodes_replayed=True,lossless_roundtrip_verified=True,
        decision_calls=arrays['decision_calls'].tolist(),simulation_seconds=arrays['simulation_seconds'].tolist(),
        saved_bytes=path.stat().st_size,total_seconds=time.perf_counter()-started)
    atomic_json(receipt,row); return row


def batch(cfg,out,phase,reps,T,workers=4):
    started=time.perf_counter(); rows=[]; total=reps*len(cfg['environments'])
    bankdir=out/phase/'standard_banks'; bankdir.mkdir(parents=True,exist_ok=True)
    for r in range(reps):
        normal=np.random.default_rng(words(cfg,phase,r,0)).standard_normal((T,2)); path=bankdir/f'{r:04d}.npy'
        if path.exists(): np.testing.assert_array_equal(np.load(path),normal)
        else: np.save(path,normal)
    atomic_json(out/phase/'progress.json',dict(status='running',completed=0,total=total))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(run_context,cfg,out,phase,e,r,T) for r in range(reps) for e in cfg['environments']]
            for job in as_completed(jobs):
                rows.append(job.result())
                if len(rows)%256==0 or len(rows)==total:
                    state=dict(status='running',completed=len(rows),total=total,seconds=time.perf_counter()-started)
                    atomic_json(out/phase/'progress.json',state); print(json.dumps(state),flush=True)
    except BaseException as ex:
        atomic_json(out/phase/'progress.json',dict(status='failed',completed=len(rows),total=total,error=repr(ex))); raise
    rows.sort(key=lambda x:(x['environment'],x['replication'])); atomic_json(out/phase/'receipts.json',rows)
    atomic_json(out/phase/'progress.json',dict(status='complete',completed=total,total=total,seconds=time.perf_counter()-started,
        saved_bytes=sum(x['saved_bytes'] for x in rows)+sum(p.stat().st_size for p in bankdir.glob('*.npy'))))
    return rows


def preflight(cfg,out,workers=4):
    batch(cfg,out,'smoke',1,400,workers)
    start=time.perf_counter(); rows=batch(cfg,out,'benchmark',1,cfg['T'],workers)
    estimate=max(x['saved_bytes'] for x in rows)*len(rows)*cfg['replications']*1.2+100_000_000
    free=shutil.disk_usage(out).free; assert estimate<free-500_000_000
    result=dict(status='passed',contexts=len(rows),estimated_evaluation_seconds=(time.perf_counter()-start)*cfg['replications'],
        estimated_storage_bytes=estimate,free_disk_bytes=free,all_rewards_states_objectives_replayed=True)
    atomic_json(out/'preflight.json',result); print(json.dumps(result),flush=True)
