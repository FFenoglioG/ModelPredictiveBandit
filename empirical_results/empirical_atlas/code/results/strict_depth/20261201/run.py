"""Strict first-arm preferences and cumulative pseudo-regret.

Reproduce from this directory using the project's Python environment:
    clang++ -O3 -std=c++17 -ffp-contract=off -dynamiclib strict.cpp -o strict.dylib
    python run.py smoke
    python controls.py freeze
    python run.py screen
    python run.py confirm
    python controls.py run
    python shared_prior.py shared_screen
    python shared_prior.py shared_confirm
    python location.py
    python report.py

The smoke check compares global and half-simplex optima with independent
implementations. Regenerating a phase uses its recorded seed namespace.
"""
import ctypes
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import t as student

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT/'src'))
MASTER=2026120117
T=20000
STAGES={'smoke':(0,4),'screen':(1,128),'confirm':(2,4096)}
FIELDS=['strict_overrides','unique_overrides','overrides_toward_optimal','late_inferior','inferior500','inferior2000','inferior10000','inferior_final']
WITNESS=['round','n1_arm','unique','index0','index1','value0','value1','post0','post1','mass0','mass1','emp0','emp1','C']
PARAMS=dict(seed=MASTER,horizon=T,stages=STAGES,metric='Unconditional mean cumulative pseudo-regret saved by N2: gap times (inferior pulls under N1 minus inferior pulls under N2).',
    policy='All stages relaxed. On the N2 trajectory compare maximum planning objective on each closed half of the first-stage simplex. Use current N1 arm whenever its half ties within relative/absolute tolerance 1e-10. Uniform exact N1 ties with synchronized per-round randomness and randomized internal labels.',
    design='Reference environments are the 62 distinct paper-panel environments. Targeted stress tests change prior centers and strengths, reward distributions and (for a separate stratum) warm-up length. Both policies use identical inputs in each comparison. No conditioned runs. NIG prior shape/scale (3,2) and exploration parameters unchanged.',
    selection='For each family and each warm-up stratum, select one targeted environment with positive mean benefit and first uniquely strict divergence in at least 8 of 128 runs. Rank by largest one-sided 80% lower paired t bound (screen only). Also test the opposite prior orientation for each selected case on independent seeds. No reference cell excluded from reporting.',
    inference='Bonferroni two-sided paired t intervals across all selected and orientation-control tests for 95% joint coverage (Monte Carlo approximation). Secondary pointwise percentile-bootstrap and largest-positive-pair deletion for tail sensitivity.',
    randomization='Physical arm 0 optimal. SeedSequence([master,stage,eid,rep,purpose]); PCG64 per-arm bank, internal labels and tie seed use distinct purposes. Each policy consumes the same tie variate at each planning round.',
    outputs=dict(counts=FIELDS,witness=WITNESS),build='clang++ -O3 -std=c++17 -ffp-contract=off -dynamiclib strict.cpp -o strict.dylib')

def design():
    env=[]
    def add(family,label,means,var,prior,mass,g,**details):
        env.append(dict(id=len(env),family=family,label=label,means=list(means),
            variances=list(var) if family=='NIG' else [u*(1-u) for u in means],
            prior=list(prior),mass=mass,G=g,c=.375 if family=='BB' else 1.125,floor=.625,**details))
    controls=json.loads((ROOT/'results/two_arm_depth_pilot/20261201/protocol.json').read_text())
    for e in controls['environments']:
        bb=e['family']=='BB'
        add(e['family'],'paper',e['means'],e['variances'],[.5,.5] if bb else [0.,0.],2 if bb else 1,10 if bb else 50)
    def pair(f,means,var,prior,mass,g):
        pairkey=len(env)
        for orientation,p in [('underestimated_best',prior),('reversed_prior',prior[::-1])]:
            add(f,'targeted',means,var,p,mass,g,pair=pairkey,orientation=orientation)
    # Choose the prior centers before simulation to bring expected warm-up
    # indices close. Shift the optimal arm's total prior pseudo-reward by off.
    for g in [10,2]:
        for means in [(.6,.4),(.8,.4),(.9,.65)]:
            gap=means[0]-means[1]
            for mass in [8,24]:
                for off in [-.04,-.15]:
                    baseline=means[1]
                    p=baseline-(g*gap-off)/mass
                    if p>0: pair('BB',means,[],[p,baseline],mass,g)
    for g in [50,5]:
        for gap in [.3,.8]:
            means=[gap/2,-gap/2]
            for mass in [10,50]:
                for var in [[1.,1.],[.0625,.0625],[.0004,.0004],[.0625,1.]]:
                    # A small offset puts the better arm just below a myopic tie.
                    off=-.15*gap
                    p=means[1]-(g*gap-off)/mass
                    pair('NIG',means,var,[p,means[1]],mass,g)
    return env

@lru_cache()
def backend():
    lib=ctypes.CDLL(str(OUT/'strict.dylib'))
    ptr=lambda dt:np.ctypeslib.ndpointer(dt,flags='C_CONTIGUOUS')
    i,d=ctypes.c_int,ctypes.c_double
    lib.episode.argtypes=[i,i,i,d,d,ptr(float),d,ptr(float),i,ctypes.c_uint64,i,ptr(np.int32),ptr(float)]
    lib.episode.restype=None
    lib.halves.argtypes=[ptr(float),ptr(float),ptr(float),d,i,ptr(float)]
    lib.halves.restype=None
    return lib

def run_cell(args):
    e,stage=args
    phase,reps=STAGES[stage]
    target=OUT/stage/f"{e['id']:03}.npz"
    if target.exists(): return
    bb=e['family']=='BB'
    # Small smoke and full screen/confirmation use disjoint randomness.
    counts=np.zeros((reps,2,8),np.int32)
    witnesses=np.full((reps,14),np.nan)
    prior=np.array(e['prior'],float)
    for rep in range(reps):
        seed=[MASTER,phase,e['id'],rep]
        rng=np.random.default_rng(seed+[0])
        bank=((rng.random((T,2))<e['means']).astype(float) if bb else rng.normal(e['means'],np.sqrt(e['variances']),(T,2)))
        gen=np.random.default_rng(seed+[1])
        first=int(gen.integers(2))
        tie=int(np.random.SeedSequence(seed+[2]).generate_state(1,np.uint64)[0])
        for depth in [1,2]:
            backend().episode(bb,T,e['G'],e['c'],e['floor'],prior,e['mass'],bank,first,tie,depth,counts[rep,depth-1],witnesses[rep])
    assert np.all((counts[:,:,-1]>=e['G'])&(counts[:,:,-1]<=T-e['G']))
    strict=counts[:,1,0]>0
    assert np.all(counts[~strict,0,3:]==counts[~strict,1,3:])
    assert np.array_equal(np.isfinite(witnesses[:,0]),strict)
    with target.with_suffix('.tmp').open('wb') as f: np.savez_compressed(f,counts=counts,witness=witnesses)
    target.with_suffix('.tmp').replace(target)

def extract(e,stage):
    with np.load(OUT/stage/f"{e['id']:03}.npz") as f: return f['counts'],f['witness']

def select(cases):
    pick=[]
    for family,gs in [('BB',[10,2]),('NIG',[50,5])]:
        for G in gs:
            choices=[]
            for e in cases:
                if (e['family'],e['G'],e['label'])!=(family,G,'targeted'): continue
                count,w=extract(e,'screen')
                d=(count[:,0,-1]-count[:,1,-1])*(e['means'][0]-e['means'][1])
                if d.mean()>0 and np.sum(w[:,2]==1)>=8:
                    choices.append((d.mean()-student.ppf(.8,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)),e['id']))
            if choices:
                _,eid=max(choices)
                pick.extend([eid,next(e['id'] for e in cases if e.get('pair')==cases[eid]['pair'] and e['id']!=eid)])
    return pick

def validate():
    from scipy.optimize import minimize_scalar
    from mpb.bb.exact_n2 import solve_exact_n2 as bb_ref
    from mpb.nig.exact_n2 import solve_exact_n2 as nig_ref
    rng=np.random.default_rng(2026120118)
    for f in [0,1]:
        for _ in range(160):
            mu=rng.uniform(.02,.98,2) if f else rng.normal(size=2)
            mass=rng.uniform(1,40,2)
            r=rng.uniform(size=2) if f else rng.normal(size=2)
            C=rng.uniform(.05,3)
            v=np.zeros(2)
            backend().halves(mu,mass,r,C,f,v)
            ref=(bb_ref(mu*mass,(1-mu)*mass,r,C) if f else nig_ref(mu,mass,r,C))
            np.testing.assert_allclose(v.max(),ref.objective,atol=2e-12,rtol=1e-12)
            init=mu+C/np.sqrt(mass+f)
            for arm in [0,1]:
                refhalf=-np.inf
                for j in [0,1]:
                    lo,hi=(.5,1.) if arm==j else (0.,.5)
                    def val(z):
                        return (1-z)*init[1-j]+z*init[j]+mu[j]+z*(r[j]-mu[j])/(mass[j]+z)+C/np.sqrt(mass[j]+z+f)
                    x=np.linspace(lo,hi,65); ys=val(x)
                    refhalf=max(refhalf,max(ys))
                    for k in np.flatnonzero((ys[1:-1]>=ys[:-2])&(ys[1:-1]>=ys[2:]))+1:
                        opt=minimize_scalar(lambda z:-val(z),bounds=(x[k-1],x[k+1]),method='bounded',options={'xatol':1e-14})
                        refhalf=max(refhalf,-opt.fun)
                np.testing.assert_allclose(v[arm],refhalf,atol=2e-10,rtol=1e-11)
    print('320 global and 640 constrained optima independently checked',flush=True)

if __name__=='__main__':
    stage=sys.argv[1]
    cases=design()
    protocol=dict(PARAMS,cases=cases,engine_sha256=hashlib.sha256((OUT/'strict.cpp').read_bytes()).hexdigest(),numpy=np.__version__)
    manifest=OUT/'protocol.json'
    if manifest.exists(): assert json.loads(manifest.read_text())==json.loads(json.dumps(protocol))
    else: manifest.write_text(json.dumps(protocol,indent=2))
    if stage=='smoke':
        validate()
        cases=[cases[0],cases[21],cases[62],cases[-2]]
    if stage=='confirm':
        ids=select(cases)
        (OUT/'selection.json').write_text(json.dumps(ids))
        cases=[cases[i] for i in ids]
    (OUT/stage).mkdir(exist_ok=True)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,_ in enumerate(pool.map(run_cell,[(e,stage) for e in cases]),1):
            if i%20==0 or i==len(cases):print(stage,i,len(cases),round(time.monotonic()-start,1),flush=True)
