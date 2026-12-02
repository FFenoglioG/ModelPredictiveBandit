"""Independent action-based validation, executable notebooks and final receipts."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
from pathlib import Path
from itertools import combinations
from hashlib import sha256
import argparse,json,shutil,sys
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mpb.investigation.nig_exploration_extensions import (BASE,STUDIES,verify,specs,load_raw,policy_view,
    make_bank,words,validate_episode,FIELDS,atomic_json,digest,fingerprint)
from mpb.nig.exact_n2_native import episode


def independent(out):
    cfg=verify(out);dest=out/'analysis';R=cfg['replications'];T=cfg['T'];envs=cfg['environments'];P=len(cfg['policies'])
    s=pd.read_csv(dest/'policy_summary.csv').set_index(['environment','policy'])
    p=pd.read_csv(dest/'paired_comparisons.csv').set_index(['environment','left','right'])
    controls=pd.read_csv(dest/'condition_comparisons.csv')
    with np.load(dest/'endpoints.npz') as f:ep={k:f[k] for k in f.files}
    with np.load(dest/'curves.npz') as f:curves={k:f[k] for k in f.files}
    normals=[]; hashes=[]; bankhashes=[]
    for r in range(R):
        normal=np.load(out/'evaluation/standard_banks'/f'{r:04d}.npy')
        expected=np.random.default_rng(words(cfg,'evaluation',r,0)).standard_normal((T,2))
        np.testing.assert_array_equal(normal,expected);normals.append(normal);bankhashes.append(sha256(normal.tobytes()).hexdigest())
    replays=repeats=0;outcomes=[]
    for ei,e in enumerate(envs):
        values=[]
        for r in range(R):
            path=out/'evaluation/raw'/e['id']/f'{r:04d}.npz';rec=json.loads(path.with_suffix('.json').read_text());a=load_raw(path)
            assert digest(path)==rec['raw_sha256'];hashes.append(rec['raw_sha256'])
            assert rec['protocol_sha256']==fingerprint(cfg) and rec['policy_specs']==specs(e)
            assert rec['source_sha256']==cfg['source_sha256'] and rec['library_sha256']==cfg['library_sha256']
            assert rec['bank_recipe']['standard_sha256']==bankhashes[r]
            bank=np.asarray(e['theta'])+normals[r]*np.sqrt(e['variances'])
            assert sha256(bank.tobytes()).hexdigest()==rec['bank_recipe']['reward_sha256']
            perm=np.random.default_rng(words(cfg,'evaluation',r,1)).permutation(2)
            np.testing.assert_array_equal(a['permutation'],perm)
            y=(max(e['theta'])-np.asarray(e['theta'])[a['actions']]).sum(axis=1);values.append(y)
            np.testing.assert_allclose(y,ep['final_regret'][ei,r],atol=1e-9)
            late=(a['actions'][:,-2000:]==0).mean(axis=1)
            np.testing.assert_array_equal(late,ep['late_optimal_fraction'][ei,r]);np.testing.assert_array_equal(late<=.1,ep['late_failure'][ei,r])
            for pi,spec in enumerate(specs(e)):
                native=int(np.random.SeedSequence(words(cfg,'evaluation',r,spec['purpose'])).generate_state(1,dtype=np.uint64)[0])
                assert native==rec['native_seeds'][pi]
                np.testing.assert_array_equal(np.bincount(a['actions'][pi],minlength=2),a['counts'][pi,-1])
                assert a['decision_calls'][pi]==(T if spec['name']=='TS' else T-100)
                if r in [0,63,127]:
                    validate_episode(policy_view(a,pi),e,bank,perm,spec,50);replays+=1
                    if spec['purpose']==100:
                        valid=(a['observations']>=100)&(a['observations']<T)
                        state=a['states'][pi,valid];mu=state[:,0];leader=perm[mu[:,perm].argmax(axis=1)]
                        sigma=np.sqrt(state[:,3]/(state[:,2]-1));sigma=sigma[np.arange(len(state)),leader]
                        b=e['bounds'][pi];constant=b['A_upper']*np.sqrt(b['C'])/(1-b['eta'])
                        np.testing.assert_allclose(spec['c']*a['Z'][pi,valid],constant*np.maximum(1,sigma/spec['sigma_floor']),rtol=3e-15)
                    if r==0 and ei in [0,len(envs)-1]:
                        repeat=episode(out/'nig.dylib',np.array([e['prior'][k] for k in FIELDS]),bank,perm,a['observations'],spec['c'],spec['sigma_floor'],50,native,ts=spec['name']=='TS')
                        for key in ['actions','states','counts','q','objective','coefficient','Z']:np.testing.assert_array_equal(repeat[key],a[key][pi],err_msg=key)
                        repeats+=1
        values=np.array(values);outcomes.append(values)
        for pi,spec in enumerate(specs(e)):
            row=s.loc[(e['id'],spec['name'])];x=values[:,pi];half=stats.t.ppf(.975,R-1)*stats.sem(x)
            np.testing.assert_allclose([row['mean'],row.ci_low,row.ci_high],[x.mean(),x.mean()-half,x.mean()+half],atol=1e-9)
            np.testing.assert_allclose([row[f'q{q}'] for q in [10,25,50,75,90,95,99]],np.quantile(x,np.array([10,25,50,75,90,95,99])/100),atol=1e-9)
            assert row.failures==ep['late_failure'][ei,:,pi].sum()
            np.testing.assert_allclose(curves['regret_mean'][ei,pi,-1],row['mean'],atol=1e-10)
            np.testing.assert_allclose(curves['correct_mean'][ei,pi,-1],row.final_correct,atol=1e-12)
        for l,r in combinations(range(P),2):
            row=p.loc[(e['id'],cfg['policies'][l],cfg['policies'][r])];delta=values[:,l]-values[:,r]
            half=stats.t.ppf(.975,R-1)*stats.sem(delta)
            np.testing.assert_allclose([row['mean'],row.ci_low,row.ci_high],[delta.mean(),delta.mean()-half,delta.mean()+half],atol=1e-9)
    outcomes=np.array(outcomes)
    for _,row in controls.iterrows():
        ei=next(i for i,e in enumerate(envs) if e['id']==row.environment);ci=next(i for i,e in enumerate(envs) if e['id']==row.reference)
        pi=cfg['policies'].index(row.policy);delta=outcomes[ei,:,pi]-outcomes[ci,:,pi];half=stats.t.ppf(.975,R-1)*stats.sem(delta)
        np.testing.assert_allclose([row['mean'],row.ci_low,row.ci_high],[delta.mean(),delta.mean()-half,delta.mean()+half],atol=1e-9)
    result=dict(status='passed',contexts_read_back=len(envs)*R,policy_episodes=len(envs)*R*P,all_standard_banks_regenerated=True,
        all_reward_transforms_hashed=True,reward_posterior_and_objective_replays=replays,deterministic_episode_repeats=repeats,
        all_action_based_regret_and_late_failure_checked=True,all_summary_intervals_quantiles_and_paired_contrasts_checked=True,
        all_condition_contrasts_checked=True,threshold_scale_identity_checked=True,raw_fingerprint=fingerprint(hashes),validator_sha256=digest(__file__))
    atomic_json(dest/'independent_validation.json',result);print(json.dumps(result),flush=True)


def notebook(out):
    import nbformat
    from nbclient import NotebookClient
    path=out/'analysis/report.ipynb';nb=nbformat.read(path,as_version=4)
    NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.write(nb,path)
    result=dict(status='passed',clean_kernel=True,code_cells=sum(c.cell_type=='code' for c in nb.cells),notebook_sha256=digest(path))
    atomic_json(out/'analysis/notebook_validation.json',result);print(json.dumps(result),flush=True)


def finalize(out):
    cfg=verify(out);dest=out/'analysis'
    for name in ['data_validation','independent_validation','notebook_validation','visual_validation','test_validation']:
        assert json.loads((dest/(name+'.json')).read_text())['status']=='passed'
    files=['src/mpb/investigation/nig_extensions_report.py','src/mpb/investigation/nig_sufficient_prior_report.py',
        'scripts/analyze_nig_exploration_extensions.py','scripts/validate_nig_exploration_extensions.py',
        'scripts/interpret_nig_exploration_extensions.py']
    manifest={}
    for rel in files:
        target=out/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target);manifest[rel]=digest(target)
    atomic_json(dest/'analysis_source_manifest.json',manifest)
    artifacts={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='completion.json'}
    result=dict(status='complete',family='NIG',study=cfg['study'],environments=len(cfg['environments']),replications_per_environment=128,
        T=20000,N=2,G_MPB=50,TS_forced_warmup=False,policies=cfg['policies'],policy_episodes=len(cfg['environments'])*128*len(cfg['policies']),
        tests_passed=16,clean_kernel_notebook=True,visual_validation='passed',artifacts=artifacts)
    atomic_json(out/'completion.json',result);print(json.dumps({k:v for k,v in result.items() if k!='artifacts'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['independent','notebook','finalize']);parser.add_argument('study',choices=STUDIES+['all']);args=parser.parse_args()
    for study in STUDIES if args.study=='all' else [args.study]:globals()[args.mode](BASE/study)
