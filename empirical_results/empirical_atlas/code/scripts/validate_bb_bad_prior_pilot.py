"""Independent pilot checks and clean-kernel notebook execution."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import sys,json,argparse
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mpb.investigation.bb_bad_prior_pilot import DEFAULT,condition_config
from mpb.investigation.bb_uniform_comparison import POLICIES,load_raw,verify,seeds_for,checkpoints
from mpb.bb.uniform_comparison_native import episode,pair_view
from mpb.investigation.bb_paper_study import atomic_json,digest,replay_archive,fingerprint


def independent():
    out=DEFAULT;a=out/'analysis';cfg=verify(ROOT,out);R=cfg['replications'];T=cfg['T']
    summary=pd.read_csv(a/'policy_summary.csv').set_index(['environment','policy'])
    paired=pd.read_csv(a/'paired_comparisons.csv').set_index(['environment','contrast'])
    controls=pd.read_csv(a/'wrong_minus_correct.csv').set_index(['environment','policy'])
    seeds=pd.read_csv(a/'seed_level.csv')
    with np.load(a/'curves.npz') as z:curves={k:z[k] for k in z.files}
    with np.load(a/'endpoints.npz') as z:endpoints={k:z[k] for k in z.files}
    replayed=0;repeated=0
    for ei,e in enumerate(cfg['environments']):
        independent_regret=[]
        for r in range(R):
            path=out/'evaluation/raw'/e['id']/f'{r:04d}.npz'
            receipt=json.loads(path.with_suffix('.json').read_text())
            assert receipt['protocol_sha256']==fingerprint(condition_config(cfg,e))
            raw=load_raw(path,e,T,True)
            # Reconstruct regret and terminal counts directly from executed actions.
            y=(raw['actions']==1).sum(axis=1)*(.6-.5)
            independent_regret.append(y)
            np.testing.assert_allclose(y,endpoints['final_regret'][ei,r],atol=1e-10)
            for p in range(3):
                terminal=np.array([(raw['actions'][p]==arm).sum() for arm in [0,1]])
                np.testing.assert_array_equal(terminal,raw['counts'][p,-1])
                optimal=(raw['actions'][p,-2000:]==0).mean()
                assert (optimal<=.1)==bool(endpoints['late_failure'][ei,r,p])
                if e['strength']==100 and e['pattern'] in ['underestimate_best','both_wrong']:
                    if p==1:assert (raw['actions'][p,20:]==1).all()
                    if p==2:assert (raw['actions'][p]==1).all()
            if r in [0,63,127]:
                sw=seeds_for(cfg,'evaluation',e,r)
                bank=(np.random.default_rng(sw['bank']).random((T,2))<e['theta']).astype(np.uint8)
                import hashlib
                assert hashlib.sha256(bank.tobytes()).hexdigest()==receipt['bank_sha256']
                raw['bank']=bank
                for pi,cv in enumerate([e['bound']['cv'],.375]):assert replay_archive(pair_view(raw,pi),e,cv,10)['verified']
                replayed+=1
                if r==0 and ei in [0,5,11]:
                    repeat=episode(out/'backend.dylib',e['prior']['alpha'],e['prior']['beta'],bank,raw['permutation'],checkpoints(T),[e['bound']['cv'],.375],[10,10],receipt['native_seeds'])
                    for key in ['actions','rewards','counts','successes','q','objective']:np.testing.assert_array_equal(repeat[key],raw[key])
                    repeated+=1
        y=np.array(independent_regret)
        for p,policy in enumerate(POLICIES):
            row=summary.loc[(e['id'],policy)];x=y[:,p]
            np.testing.assert_allclose([row['mean'],row.ci_low,row.ci_high],[x.mean(),x.mean()-stats.t.ppf(.975,R-1)*stats.sem(x),x.mean()+stats.t.ppf(.975,R-1)*stats.sem(x)],atol=1e-10)
            np.testing.assert_allclose([row[f'q{q}'] for q in [10,25,50,75,90,95,99]],np.quantile(x,np.array([10,25,50,75,90,95,99])/100),atol=1e-10)
            np.testing.assert_allclose(curves['regret_mean'][ei,p,-1],row['mean'],atol=1e-10)
            np.testing.assert_allclose(curves['correct_mean'][ei,p,-1],row.final_identification,atol=1e-12)
            assert row.failures==endpoints['late_failure'][ei,:,p].sum()
            z=seeds[(seeds.environment==e['id'])&(seeds.policy==policy)].sort_values('replication')
            np.testing.assert_allclose(z.final_regret,x,atol=1e-10)
            if e['pattern']!='correct':
                ci=next(i for i,env in enumerate(cfg['environments']) if env['strength']==e['strength'] and env['pattern']=='correct')
                delta=x-endpoints['final_regret'][ci,:,p];c=controls.loc[(e['id'],policy)]
                np.testing.assert_allclose(c['mean'],delta.mean(),atol=1e-10)
                np.testing.assert_allclose(c.ci_high,delta.mean()+stats.t.ppf(.975,R-1)*stats.sem(delta),atol=1e-10)
        for l,r,name in [(0,1,'bound_minus_calibrated'),(0,2,'bound_minus_TS'),(1,2,'calibrated_minus_TS')]:
            delta=y[:,l]-y[:,r];row=paired.loc[(e['id'],name)];half=stats.t.ppf(.975,R-1)*stats.sem(delta)
            np.testing.assert_allclose([row['mean'],row.ci_low,row.ci_high],[delta.mean(),delta.mean()-half,delta.mean()+half],atol=1e-10)
    m=pd.read_csv(a/'illustrative_mixture.csv')
    for row in m[m.feasible_crossover].itertuples():
        p=row.wrong_prior_fraction_threshold
        np.testing.assert_allclose((1-p)*row.correct_mean_difference+p*row.wrong_mean_difference,0,atol=1e-10)
    result=dict(status='passed',all_1536_triplets_regret_and_failure_reconstructed=True,
        independent_reward_replays=replayed,deterministic_repeated_triplets=repeated,
        all_summary_intervals_quantiles_and_paired_contrasts_checked=True,
        wrong_prior_controls_paired=True,illustrative_mixture_checked=True,source_sha256=digest(__file__))
    atomic_json(a/'independent_validation.json',result);print(json.dumps(result),flush=True)


def notebook():
    import nbformat
    from nbclient import NotebookClient
    path=DEFAULT/'analysis/report.ipynb';nb=nbformat.read(path,as_version=4)
    NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.write(nb,path)
    result=dict(status='passed',clean_kernel=True,code_cells=sum(c.cell_type=='code' for c in nb.cells),notebook_sha256=digest(path))
    atomic_json(DEFAULT/'analysis/notebook_validation.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['independent','notebook']);args=parser.parse_args()
    independent() if args.mode=='independent' else notebook()
