"""Independent saved-action validation and clean-kernel report execution."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,hashlib,json,shutil,sys
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mpb.investigation.nig_sufficient_prior_pilot import (DEFAULT,verify,POLICIES,specs,load_raw,
    policy_view,make_bank,seed_words,validate_episode,FIELDS,atomic_json,digest,fingerprint)
from mpb.nig.exact_n2_native import episode


def independent():
    out=DEFAULT;dest=out/'analysis';cfg=verify();R=cfg['replications'];T=cfg['T']
    s=pd.read_csv(dest/'policy_summary.csv').set_index(['environment','policy'])
    p=pd.read_csv(dest/'paired_comparisons.csv').set_index(['environment','contrast'])
    controls=pd.read_csv(dest/'wrong_minus_correct.csv').set_index(['environment','policy'])
    with np.load(dest/'endpoints.npz') as f:ep={k:f[k] for k in f.files}
    with np.load(dest/'curves.npz') as f:curves={k:f[k] for k in f.files}
    banks=[];hashes=[];bank_hashes=[]
    for r in range(R):
        bank=np.load(out/'evaluation/banks'/f'{r:04d}.npy');expected,perm,recipe=make_bank(cfg,'evaluation',cfg['environments'][0],r,T)
        np.testing.assert_array_equal(bank,expected);banks.append(bank);bank_hashes.append(recipe['sha256'])
    replays=repeats=0
    for ei,e in enumerate(cfg['environments']):
        outcomes=[]
        for r in range(R):
            path=out/'evaluation/raw'/e['id']/f'{r:04d}.npz';rec=json.loads(path.with_suffix('.json').read_text());a=load_raw(path)
            assert digest(path)==rec['raw_sha256'];hashes.append(rec['raw_sha256'])
            assert rec['protocol_sha256']==fingerprint(cfg) and rec['policy_specs']==specs(e)
            assert rec['source_sha256']==cfg['source_sha256'] and rec['library_sha256']==cfg['library_sha256']
            assert rec['bank_recipe']['sha256']==bank_hashes[r]
            perm=np.random.default_rng(seed_words(cfg,'evaluation',e,r,1)).permutation(2)
            np.testing.assert_array_equal(a['permutation'],perm)
            y=(np.max(e['theta'])-np.asarray(e['theta'])[a['actions']]).sum(axis=1);outcomes.append(y)
            np.testing.assert_allclose(y,ep['final_regret'][ei,r],atol=1e-9)
            late=(a['actions'][:,-2000:]==0).mean(axis=1)
            np.testing.assert_allclose(late,ep['late_optimal_fraction'][ei,r],atol=1e-12)
            np.testing.assert_array_equal(late<=.1,ep['late_failure'][ei,r])
            for pi,spec in enumerate(specs(e)):
                native=int(np.random.SeedSequence(seed_words(cfg,'evaluation',e,r,cfg['randomness']['purpose'][spec['name']])).generate_state(1,dtype=np.uint64)[0])
                assert native==rec['native_seeds'][pi]
                terminal=np.bincount(a['actions'][pi],minlength=2);np.testing.assert_array_equal(terminal,a['counts'][pi,-1])
                if r in [0,63,127]:
                    validate_episode(policy_view(a,pi),e,banks[r],a['permutation'],spec,50);replays+=1
                    if r==0 and ei in [0,5,11]:
                        repeat=episode(out/'nig.dylib',np.array([e['prior'][k] for k in FIELDS]),banks[r],a['permutation'],a['observations'],spec['c'],.625,50,native,ts=pi==2)
                        for key in ['actions','states','counts','q','objective','coefficient','Z']:np.testing.assert_array_equal(repeat[key],a[key][pi],err_msg=key)
                        repeats+=1
            if e['strength']==100 and e['pattern'] in ['underestimate_best','both_wrong']:
                assert np.all(a['actions'][1,100:]==1)
        outcomes=np.array(outcomes)
        for pi,policy in enumerate(POLICIES):
            row=s.loc[(e['id'],policy)];x=outcomes[:,pi];half=stats.t.ppf(.975,R-1)*stats.sem(x)
            np.testing.assert_allclose([row['mean'],row.ci_low,row.ci_high],[x.mean(),x.mean()-half,x.mean()+half],atol=1e-9)
            np.testing.assert_allclose([row[f'q{q}'] for q in [10,25,50,75,90,95,99]],np.quantile(x,np.array([10,25,50,75,90,95,99])/100),atol=1e-9)
            assert row.failures==ep['late_failure'][ei,:,pi].sum()
            np.testing.assert_allclose(curves['regret_mean'][ei,pi,-1],row['mean'],atol=1e-10)
            np.testing.assert_allclose(curves['correct_mean'][ei,pi,-1],row.final_identification,atol=1e-12)
            if e['pattern']!='correct':
                ci=next(i for i,v in enumerate(cfg['environments']) if v['pattern']=='correct' and v['strength']==e['strength'])
                delta=x-ep['final_regret'][ci,:,pi];cr=controls.loc[(e['id'],policy)]
                np.testing.assert_allclose([cr['mean'],cr.ci_high],[delta.mean(),delta.mean()+stats.t.ppf(.975,R-1)*stats.sem(delta)],atol=1e-9)
        for left,right,name in [(0,1,'bound_minus_calibrated'),(0,2,'bound_minus_TS'),(1,2,'calibrated_minus_TS')]:
            delta=outcomes[:,left]-outcomes[:,right];row=p.loc[(e['id'],name)];half=stats.t.ppf(.975,R-1)*stats.sem(delta)
            np.testing.assert_allclose([row['mean'],row.ci_low,row.ci_high],[delta.mean(),delta.mean()-half,delta.mean()+half],atol=1e-9)
    result=dict(status='passed',contexts_read_back=12*R,policy_episodes=36*R,all_128_banks_regenerated=True,
        reward_posterior_and_objective_replays=replays,deterministic_episode_repeats=repeats,
        all_action_based_regret_and_late_failure_checked=True,all_summary_intervals_quantiles_and_36_paired_contrasts_checked=True,
        all_wrong_minus_correct_controls_checked=True,raw_fingerprint=fingerprint(hashes),validator_sha256=digest(__file__))
    atomic_json(dest/'independent_validation.json',result);print(json.dumps(result),flush=True)


def notebook():
    import nbformat
    from nbclient import NotebookClient
    path=DEFAULT/'analysis/report.ipynb';nb=nbformat.read(path,as_version=4)
    NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.write(nb,path)
    result=dict(status='passed',clean_kernel=True,code_cells=sum(c.cell_type=='code' for c in nb.cells),notebook_sha256=digest(path))
    atomic_json(DEFAULT/'analysis/notebook_validation.json',result);print(json.dumps(result),flush=True)


def finalize():
    cfg=verify();dest=DEFAULT/'analysis'
    for name in ['data_validation','independent_validation','notebook_validation','visual_validation','test_validation']:
        assert json.loads((dest/(name+'.json')).read_text())['status']=='passed'
    files=['src/mpb/investigation/nig_sufficient_prior_report.py','scripts/analyze_nig_sufficient_prior_pilot.py','scripts/validate_nig_sufficient_prior_pilot.py']
    manifest={}
    for rel in files:
        target=DEFAULT/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,target);manifest[rel]=digest(target)
    atomic_json(dest/'analysis_source_manifest.json',manifest)
    artifacts={str(p.relative_to(DEFAULT)):digest(p) for p in sorted(DEFAULT.rglob('*')) if p.is_file() and p.name!='completion.json'}
    result=dict(status='complete',family='NIG',environments=12,replications_per_environment=128,T=20000,N=2,G_MPB=50,
        TS_forced_warmup=False,sigma_floor=.625,calibrated_c=1.125,bound_c=[e['bound']['c'] for e in cfg['environments'][::4]],
        bound_type='Fixed G and floor; common class bounds sigma_max<=1,absolute mean error<=1; sufficient but not coefficient-minimizing.',
        policy_episodes=4608,tests_passed=16,clean_kernel_notebook=True,visual_validation='passed',artifacts=artifacts)
    atomic_json(DEFAULT/'completion.json',result);print(json.dumps({k:v for k,v in result.items() if k!='artifacts'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['independent','notebook','finalize']);args=parser.parse_args();globals()[args.mode]()
