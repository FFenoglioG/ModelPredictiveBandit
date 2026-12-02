"""Grid-wide article statistics from the saved BB nine-by-nine study.

No simulations or policy selection. Equal cell weights, with policy pairing
preserved while resampling replications independently within environments.
"""
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from mpb.investigation.bb_cv_heatmap import atomic_json,digest


def main():
    a=ROOT/'results/bb_article_grid81/20261105_T20000_R1024/analysis'
    c=json.loads((a/'completion.json').read_text())
    names=['regret_endpoints.npz','policy_summary.csv','seed_level.csv','by_gap.csv','by_theta_1.csv']
    inputs={name:digest(a/name) for name in names}
    assert all(sha==c['artifact_sha256'][name] for name,sha in inputs.items())
    with np.load(a/'regret_endpoints.npz',allow_pickle=False) as z:
        values=z['regret'];ids=z['environment_ids'].tolist();policies=z['policies'].tolist()
    assert values.shape==(81,1024,3)
    mpb,ts=policies.index('MPB_selected'),policies.index('TS')
    summary=pd.read_csv(a/'policy_summary.csv').set_index(['environment','policy'])
    columns=['environment','replication','policy','late_failure','final_identified',
        'wrong_leader_after_warmup','no_observed_recovery','no_optimal_revisit_after_warmup']
    seeds=pd.read_csv(a/'seed_level.csv',usecols=columns)
    index=pd.MultiIndex.from_product([ids,range(1024)],names=['environment','replication'])
    arrays={}
    for column in columns[3:]:
        pivot=seeds.pivot(index=['environment','replication'],columns='policy',values=column)
        arrays[column]=pivot.reindex(index=index,columns=policies).to_numpy(dtype=bool).reshape(81,1024,3)
    for p,policy in enumerate(policies):
        for i,eid in enumerate(ids):
            np.testing.assert_allclose(values[i,:,p].mean(),summary.loc[(eid,policy),'mean'],atol=1e-12)
            assert int(arrays['late_failure'][i,:,p].sum())==summary.loc[(eid,policy),'late_failure_count']
    delta=values[:,:,mpb]-values[:,:,ts]
    draws=2000;seed=c['profile_bootstrap_seed'];rng=np.random.default_rng(seed)
    mean_boot=np.zeros(draws);failure_boot=np.zeros((draws,2))
    for e in range(81):
        ix=rng.integers(1024,size=(draws,1024))
        mean_boot+=delta[e,ix].mean(axis=1)/81
        for j,p in enumerate([mpb,ts]):
            failure_boot[:,j]+=arrays['late_failure'][e,ix,p].mean(axis=1)/81
    result=dict(cells=81,replications_per_cell=1024,T=20000,N=2,cv=.375,
        mean_regret={policy:float(values[:,:,p].mean()) for p,policy in enumerate(policies)},
        average_within_cell_median={policy:float(np.median(values[:,:,p],axis=1).mean()) for p,policy in enumerate(policies)},
        mean_difference=float(delta.mean()),
        mean_difference_ci_95=np.quantile(mean_boot,[.025,.975]).tolist(),
        relative_mean_increase_percent=float(100*delta.mean()/values[:,:,ts].mean()),
        stratified_mean_standard_error=float(np.sqrt(delta.var(axis=1,ddof=1).sum()/(1024*81**2))),
        average_cell_q95={p:float(summary.xs(p,level='policy').q95.mean()) for p in policies},
        average_cell_upper_10_percent_mean={p:float(summary.xs(p,level='policy').ES90.mean()) for p in policies},
        policy_diagnostics={},paired_failure_groups=[],bootstrap_draws=draws,bootstrap_seed=seed,
        interpretation='Finite-grid descriptive summaries, not environment-population guarantees. Conditional failure decompositions are descriptive, not causal.',
        intervals='Pointwise percentile bootstrap, resampling paired policy endpoints within each fixed, independently simulated environment.')
    for j,p in enumerate([mpb,ts]):
        failed=arrays['late_failure'][:,:,p]
        result['policy_diagnostics'][policies[p]]=dict(
            late_failure_count=int(failed.sum()),late_failure_percent=float(100*failed.mean()),
            late_failure_percent_ci_95=(100*np.quantile(failure_boot[:,j],[.025,.975])).tolist(),
            final_misidentification_percent=float(100*(~arrays['final_identified'][:,:,p]).mean()),
            wrong_post_warmup_leader_among_late_failures_percent=float(100*arrays['wrong_leader_after_warmup'][:,:,p][failed].mean()),
            final_misidentification_among_late_failures_percent=float(100*(~arrays['final_identified'][:,:,p][failed]).mean()),
            no_checkpoint_recovery_count=int(arrays['no_observed_recovery'][:,:,p].sum()),
            no_optimal_revisit_after_warmup_count=int(arrays['no_optimal_revisit_after_warmup'][:,:,p].sum()),
            mean_regret_among_late_failures=float(values[:,:,p][failed].mean()))
    for name,mask in [('neither',~arrays['late_failure'][:,:,mpb]&~arrays['late_failure'][:,:,ts]),
                      ('MPB_only',arrays['late_failure'][:,:,mpb]&~arrays['late_failure'][:,:,ts]),
                      ('TS_only',~arrays['late_failure'][:,:,mpb]&arrays['late_failure'][:,:,ts]),
                      ('both',arrays['late_failure'][:,:,mpb]&arrays['late_failure'][:,:,ts])]:
        result['paired_failure_groups'].append(dict(group=name,count=int(mask.sum()),
            percent=float(100*mask.mean()),conditional_mean_difference=float(delta[mask].mean()),
            contribution_to_full_grid_mean_difference=float((delta*mask).mean())))
    np.testing.assert_allclose(sum(r['contribution_to_full_grid_mean_difference'] for r in result['paired_failure_groups']),delta.mean(),atol=1e-12)
    for name in ['by_gap.csv','by_theta_1.csv']:
        f=pd.read_csv(a/name)
        np.testing.assert_allclose(f.mean_difference.mean(),delta.mean(),atol=1e-12)
    dest=a/'article_summary';dest.mkdir(exist_ok=True)
    atomic_json(dest/'statistics.json',result)
    pd.DataFrame(result['paired_failure_groups']).to_csv(dest/'paired_failure_groups.csv',index=False)
    np.savez_compressed(dest/'bootstrap_samples.npz',mean_difference=mean_boot,late_failure_rate=failure_boot)
    shutil.copy2(Path(__file__),dest/'analysis_source.py')
    atomic_json(dest/'provenance.json',dict(new_simulations=0,new_policy_selection=False,
        input_sha256=inputs,source_sha256=digest(Path(__file__)),bootstrap_draws=draws,bootstrap_seed=seed,
        checks='Published cell means and late-failure counts reproduced; both profile averages equal full-grid mean effect; failure-group contributions sum exactly to the full-grid mean effect.'))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
