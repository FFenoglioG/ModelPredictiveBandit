"""Regenerate every multi-arm report and atlas figure from the merged raw runs."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name]='1'
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/nig-multiarm-report-mpl')
os.environ.setdefault('MPLBACKEND','Agg')
import argparse
from contextlib import chdir
import html
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter, NullLocator
import nbformat
import numpy as np
import pandas as pd
from scipy import stats
from mpb.investigation.nig_multiarm_extension import OUT,SOURCES,folder,original,load
from mpb.investigation.nig_article_study import atomic_json,digest,fingerprint
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.investigation.nig_quieter_optimum_report import es90,hierarchical_interval
from report_two_arm_atlas_extension import execute_book


def execute(notebook,analysis):
    from IPython.core.interactiveshell import InteractiveShell
    InteractiveShell.clear_instance()
    with chdir(analysis):
        execute_book(notebook,analysis)
    return notebook


class SocketFreeNotebookClient:
    def __init__(self,book,**kwargs):
        self.book=book
    def execute(self,cwd=None,**kwargs):
        return execute(self.book,Path(cwd or '.'))


def export_html(analysis):
    from nbconvert import HTMLExporter
    book=nbformat.read(analysis/'report.ipynb',as_version=4)
    assert all(c.get('execution_count') is not None for c in book.cells if c.cell_type=='code')
    assert not any(o.output_type=='error' for c in book.cells if c.cell_type=='code' for o in c.outputs)
    body,_=HTMLExporter().from_notebook_node(book)
    (analysis/'report.html').write_text(body)


def audit_preflight(out):
    """Recover full-policy timing coverage from the actual prelaunch receipts."""
    records=[];seconds=0.;size=0.
    for key in SOURCES:
        cfg=load(folder(key,out)/'protocol.json')
        for path in sorted((folder(key,out)/'historical_replay/evaluation/raw').glob('*/*.json.gz')):
            row=receipt_read(path)
            env=next(e for e in cfg['environments'] if e['id']==row['environment'])
            n=sum(e['M']==env['M'] for e in cfg['environments'])*768
            per_pair=row['total_seconds']/row['replications']
            per_bytes=row['saved_bytes']/row['replications']
            seconds+=n*per_pair;size+=n*per_bytes
            records.append(dict(study=key,M=env['M'],seconds_per_pair=per_pair,
                policy_count=3 if key=='unrestricted' else 2,
                prelaunch_replay_receipt=str(path.relative_to(out)),bytes_per_pair=per_bytes))
    assert len(records)==4
    result=dict(status='verified',all_policies_exercised_before_evaluation=True,
        historical_replay_exact=load(Path(out)/'benchmark.json')['historical_replay_exact'],
        original_estimate_scope='The separate benchmark-phase timings included selected MPB and TS, but omitted the frozen transfer reference in the unrestricted groups. Full-horizon historical evaluation replays included all three policies before dispatch.',
        original_benchmark_preserved=True,all_policy_prelaunch_replay_timings=records,
        estimated_worker_seconds_from_full_policy_replays=seconds,
        estimated_four_worker_hours_from_full_policy_replays=seconds/4/3600,
        estimated_additional_bytes_from_full_policy_replays=size,
        original_storage_estimate_scope='The original estimate likewise used two-policy benchmark blocks in the unrestricted groups. The full-policy replay sizes are a conservative single-context estimate with greater per-pair container overhead.',
        limitation='One historical context per study and arm count; sequential preflight timing still does not predict parallel CPU contention exactly.')
    path=Path(out)/'benchmark_audit.json'
    if path.exists():
        prior=load(path)
        for field in ['all_policy_prelaunch_replay_timings','estimated_worker_seconds_from_full_policy_replays',
                      'estimated_additional_bytes_from_full_policy_replays']:
            assert prior[field]==result[field],field
    atomic_json(path,result)
    return result


def report_group(key,out=OUT):
    import nbclient
    import report_nig_appendix
    nbclient.NotebookClient=SocketFreeNotebookClient
    report_nig_appendix.execute_notebook=execute
    dest=folder(key,out)
    cfg=load(dest/'protocol.json')
    assert load(dest/'evaluation/progress.json')['status']=='complete'
    if key=='unrestricted':
        report_nig_appendix.report(load(Path(out)/key/'protocol.json'),cfg,dest)
    elif key=='restricted10':
        from mpb.investigation.nig_quieter_optimum_report import report
        report(dest)
    else:
        import report_nig_quieter_optimum_confirmation as confirmation
        confirmation.execute_notebook=execute
        confirmation.report(cfg,dest)
    completion=load(dest/'analysis/completion.json')
    completion.update(replications_per_environment=1024,historical_replications_per_environment=256,
        additional_replications_per_environment=768,T=200000)
    atomic_json(dest/'analysis/completion.json',completion)
    export_html(dest/'analysis')
    print(json.dumps(dict(event='report_complete',study=key)),flush=True)


def verify_merged(out=OUT):
    rows=[]
    for rel,sha in load(Path(out)/'extension_source_manifest.json').items():
        assert digest(ROOT/rel)==sha,rel
    first_new=min(p.stat().st_mtime for key in SOURCES
        for p in (folder(key,out)/'evaluation/raw').glob('*/0256.json.gz'))
    audit=audit_preflight(out)
    for item in audit['all_policy_prelaunch_replay_timings']:
        path=Path(out)/item['prelaunch_replay_receipt'];receipt=receipt_read(path)
        assert path.stat().st_mtime < first_new
        policies=receipt['policies'] if item['study']=='unrestricted' else receipt['recipes'][0]['policies']
        assert len(policies)==item['policy_count']==(3 if item['study']=='unrestricted' else 2)
    audit['all_policy_replay_receipts_predate_first_new_evaluation_receipt']=True
    atomic_json(Path(out)/'benchmark_audit.json',audit)
    for key in SOURCES:
        dest=folder(key,out);cfg=load(dest/'protocol.json');old=load(original(key)/'protocol.json')
        compare=json.loads(json.dumps(cfg));compare.pop('replication_extension');compare['evaluation']['replications']=256
        assert compare==old, 'Changes beyond replication count: '+key
        library=SOURCES[key]/'native/nig.dylib'
        assert digest(dest/'native/nig.dylib')==digest(library)
        manifest=load(SOURCES[key]/'source_manifest.json')
        for rel,sha in manifest.items():
            assert digest(ROOT/rel)==sha,rel
        for env in cfg['environments']:
            offset=0;historical=0;blocks=0;saved=0
            for path in sorted((dest/'evaluation/raw'/env['id']).glob('*.json.gz')):
                r=receipt_read(path);raw=dest/r['raw']
                assert r['first_replication']==offset and r['environment']==env['id']
                assert r['protocol_sha256']==fingerprint(cfg) and r['raw_sha256']==digest(raw)
                assert r['T']==200000 and r['source_sha256']==cfg['source_sha256']
                assert r.get('replay_verified',r.get('all_episode_posteriors_and_objectives_verified'))
                assert r.get('saved_array_bytes_verified',r.get('all_saved_array_bytes_verified'))
                with np.load(raw,allow_pickle=False) as z:
                    ids=z['replication_ids']
                    np.testing.assert_array_equal(ids,np.arange(offset,offset+r['replications']))
                    assert np.isfinite(z['final_regret']).all()
                if offset<256:
                    inherited=r['inheritance'];historical+=len(ids)
                    assert digest(ROOT/inherited['original_raw'])==r['raw_sha256']
                    assert digest(ROOT/inherited['original_receipt'])==inherited['original_receipt_sha256']
                    assert inherited['raw_bytes_unchanged']
                else:
                    assert 'inheritance' not in r
                blocks+=1;saved+=r['saved_bytes'];offset+=r['replications']
            assert offset==1024 and historical==256
            rows.append(dict(study=key,environment=env['id'],M=env['M'],replications=offset,
                historical=historical,additional=offset-historical,blocks=blocks,raw_bytes=saved))
    frame=pd.DataFrame(rows)
    assert len(frame)==88 and frame.replications.sum()==90112 and frame.additional.sum()==67584
    A=Path(out)/'analysis';A.mkdir(exist_ok=True)
    frame.to_csv(A/'merge_verification.csv',index=False)
    atomic_json(A/'merge_verification.json',dict(status='verified',environments=88,
        paired_contexts=90112,inherited_pairs=22528,new_pairs=67584,
        original_raw_bytes_unchanged=True,all_raw_and_receipt_hashes_verified=True,
        all_replication_ids_unique_and_contiguous=True,all_algorithm_settings_unchanged=True,
        frozen_simulation_sources_unchanged=True,benchmark_historical_replay=load(Path(out)/'benchmark.json')['historical_replay_exact'],
        all_policies_exercised_at_full_T_before_new_evaluation=True))
    return frame


def normalized_seeds(key,out):
    frame=pd.read_csv(folder(key,out)/'analysis/seed_level.csv.gz')
    if key=='unrestricted':
        frame=frame[frame.horizon==200000].copy()
    else:
        frame['M']=10 if key=='restricted10' else 20
    frame=frame.rename(columns={'late_failure_flag':'late_failure','final_identification':'final_correct_leader',
        'simulation_seconds':'native_seconds','late_optimal_pull_fraction':'late_optimal_fraction',
        'wrong_leader_at_warmup':'wrong_leader_at_reference','recovery_checkpoint':'first_recovery_checkpoint'})
    if 'late_failure' not in frame:
        # The original ten-arm report calls this diagnostic late_failure.
        raise ValueError(frame.columns.tolist())
    frame['study']=key
    frame['cohort']=np.where(frame.replication<256,'original256','additional768')
    return frame


def summaries(out):
    policies=[];contrasts=[];cells=[];cost=[]
    for key in SOURCES:
        frame=normalized_seeds(key,out)
        for (arms,name),part in frame.groupby(['M','policy'],sort=False):
            values=part.pivot(index='environment',columns='replication',values='regret').to_numpy()
            row=dict(study=key,M=arms,policy=name,environments=len(values),replications=values.shape[1],
                mean=values.mean(),mean_cell_median=np.median(values,axis=1).mean(),
                mean_cell_q90=np.percentile(values,90,axis=1).mean(),mean_cell_q95=np.percentile(values,95,axis=1).mean(),
                mean_cell_ES90=np.mean([es90(v) for v in values]),late_failure_rate=part.late_failure.mean())
            for metric in ['optimal_pull_fraction','late_optimal_fraction','final_correct_leader']:
                if metric in part:row[metric]=part[metric].mean()
            if 'wrong_leader_at_reference' in part:
                wrong=part.wrong_leader_at_reference.astype(bool)
                row['wrong_leader_at_reference_count']=int(wrong.sum())
                if 'recovery_censored' in part:
                    row['recovery_censored_given_wrong']=part.loc[wrong,'recovery_censored'].mean()
                elif 'recovered_by_horizon' in part:
                    row['recovery_censored_given_wrong']=1-part.loc[wrong,'recovered_by_horizon'].mean()
            policies.append(row)
            for cohort,group in part.groupby('cohort'):
                cost.append(dict(study=key,M=arms,policy=name,cohort=cohort,n=len(group),
                    mean_native_seconds=group.native_seconds.mean(),median_native_seconds=group.native_seconds.median(),
                    q95_native_seconds=group.native_seconds.quantile(.95)))
        for arms,part in frame.groupby('M'):
            paired=part.pivot(index=['environment','replication'],columns='policy',values='regret')
            names=[name for name in paired if name!='TS']
            for name in names:
                matrix=(paired[name]-paired.TS).unstack('replication')
                cfg=load(folder(key,out)/'protocol.json')
                if key!='unrestricted':
                    # Retain the original environment ordering so finite-draw
                    # bootstrap intervals agree with the component reports.
                    matrix=matrix.reindex([e['id'] for e in cfg['environments'] if e['M']==arms])
                D=matrix.to_numpy()
                inference=load(Path(out)/key/'protocol.json')['inference'] if key=='unrestricted' else cfg['inference']
                low,high=hierarchical_interval(D,inference['bootstrap_seed'],inference['bootstrap_draws'])
                # Conditional fixed-suite uncertainty: independent paired seeds
                # within each environment, with fixed equal environment weights.
                se=np.sqrt(D.var(axis=1,ddof=1).sum()/D.shape[1])/D.shape[0]
                half=stats.t.ppf(.975,D.shape[0]*(D.shape[1]-1))*se
                envhalf=stats.t.ppf(.975,len(D)-1)*D.mean(axis=1).std(ddof=1)/np.sqrt(len(D))
                contrasts.append(dict(study=key,M=arms,policy=name,baseline='TS',environments=len(D),replications=D.shape[1],
                    mean_difference=D.mean(),hierarchical_low=low,hierarchical_high=high,
                    fixed_suite_low=D.mean()-half,fixed_suite_high=D.mean()+half,
                    environment_t_low=D.mean()-envhalf,environment_t_high=D.mean()+envhalf,
                    paired_win_rate=(D<0).mean(),lower_mean_environments=int((D.mean(axis=1)<0).sum())))
                start=len(cells)
                for eid,sub in paired.groupby(level='environment'):
                    d=(sub[name]-sub.TS).to_numpy();half=stats.t.ppf(.975,len(d)-1)*stats.sem(d)
                    p=stats.ttest_1samp(d,0).pvalue
                    cells.append(dict(study=key,M=arms,environment=eid,policy=name,n=len(d),
                        mean_difference=d.mean(),ci_low=d.mean()-half,ci_high=d.mean()+half,
                        median_paired_difference=np.median(d),paired_win_rate=(d<0).mean(),pvalue=p))
                p=np.array([r['pvalue'] for r in cells[start:]]);order=np.argsort(p)
                adjusted=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
                for i,value in zip(order,adjusted):cells[start+i]['holm_pvalue']=value
    A=Path(out)/'analysis'
    for name,rows in [('policy_summary',policies),('paired_comparisons',contrasts),('environment_comparisons',cells),('computational_cost',cost)]:
        pd.DataFrame(rows).to_csv(A/(name+'.csv'),index=False)
    return pd.DataFrame(policies),pd.DataFrame(contrasts)


def save_figure(fig,path):
    for ext in ['png','pdf','svg']:
        fig.savefig(path.with_suffix('.'+ext),dpi=190)
    plt.close(fig)


def figures(out,P,C):
    A=Path(out)/'analysis';F=A/'figures';F.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    ten=pd.read_csv(folder('restricted10',out)/'analysis/curves.csv.gz')
    twenty=pd.read_csv(folder('restricted20',out)/'analysis/curves.csv')
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,layout='constrained')
    for col,arms in enumerate([10,20]):
        if arms==10:
            means=[];halves=[]
            for name in ['MPB','TS']:
                values=ten[ten.policy==name].pivot(index='environment',columns='t',values='mean')
                cp=values.columns.to_numpy();means.append(values.mean().to_numpy())
                halves.append(stats.t.ppf(.975,len(values)-1)*values.sem().to_numpy())
            difference=(ten.pivot(index=['environment','t'],columns='policy',values='mean').eval('MPB-TS')).unstack('t')
            delta=difference.mean().to_numpy();delta_half=stats.t.ppf(.975,len(difference)-1)*difference.sem().to_numpy()
            environments=10
        else:
            cp=twenty.decisions.to_numpy();means=[twenty.mpb,twenty.ts]
            halves=[twenty.mpb_half_width,twenty.ts_half_width]
            delta=twenty.difference;delta_half=twenty.difference_half_width;environments=30
        for name,color,mean,half in zip(['MPB','TS'],['#1f77b4','#e87512'],means,halves):
            axes[0,col].plot(cp,mean,label=name,color=color)
            axes[0,col].fill_between(cp,mean-half,mean+half,color=color,alpha=.15)
        axes[0,col].set_title(f'{arms} arms · {environments} environments');axes[0,col].legend()
        axes[1,col].plot(cp,delta,color='#1f77b4',linestyle='--')
        axes[1,col].fill_between(cp,delta-delta_half,delta+delta_half,color='#1f77b4',alpha=.15)
        axes[1,col].axhline(0,color='black',lw=.7);axes[1,col].set_xlabel('Completed decisions')
        axes[1,col].set_xticks([0,50000,100000,150000,200000])
        axes[1,col].xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        axes[1,col].xaxis.set_minor_locator(NullLocator())
        axes[1,col].tick_params(axis='x',labelsize=9)
    axes[0,0].set_ylabel('Mean cumulative regret');axes[1,0].set_ylabel('MPB minus TS regret')
    fig.suptitle('NIG with two noisier runners-up · 1,024 paired replications per environment\nPointwise 95% environment-level t intervals',fontsize=12)
    name='regret_trajectories_noisier_runners_up_10_20'
    save_figure(fig,F/name)
    # Preserve the established source filename as well as new vector exports.
    import shutil
    shutil.copy2(F/(name+'.png'),folder('restricted20',out)/'analysis'/(name+'.png'))
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    labels=['Unrestricted, 10 arms','Unrestricted, 20 arms','Noisier runners-up, 10 arms','Noisier runners-up, 20 arms']
    selected=C[C.policy.isin(['MPB_selected','MPB'])].reset_index(drop=True)
    for i,row in selected.iterrows():
        axes[0].errorbar(row.mean_difference,i,xerr=[[row.mean_difference-row.hierarchical_low],[row.hierarchical_high-row.mean_difference]],fmt='o',color='#7541a5',capsize=3)
    axes[0].axvline(0,color='black',lw=.7);axes[0].set_yticks(range(4),labels);axes[0].invert_yaxis()
    axes[0].set(xlabel='Mean paired MPB minus TS regret',title='95% hierarchical intervals')
    for key,arms,label in zip(['unrestricted','unrestricted','restricted10','restricted20'],[10,20,10,20],labels):
        part=P[(P.study==key)&(P.M==arms)&P.policy.isin(['MPB_selected','MPB','TS'])].copy()
        for _,r in part.iterrows():
            axes[1].scatter(r['mean'],r.mean_cell_ES90,marker='x' if r.policy=='TS' else 'o',label=label+(' · TS' if r.policy=='TS' else ' · MPB'))
    axes[1].set(xlabel='Mean regret',ylabel='Mean within-environment ES90',title='Average outcomes and upper-tail risk')
    axes[1].legend(fontsize=7,loc='lower right')
    save_figure(fig,F/'ensemble_comparison')
    cost=pd.read_csv(A/'computational_cost.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    groups=[('unrestricted',10),('unrestricted',20),('restricted10',10),('restricted20',20)]
    ticks=['Unrestricted\n10 arms','Unrestricted\n20 arms','Noisier runners-up\n10 arms','Noisier runners-up\n20 arms']
    for ax,metric,title in zip(axes,['late_failure_rate','final_correct_leader','mean_native_seconds'],
            ['Late failures (%)','Correct final leader (%)','Native seconds per episode\nAdditional 768 pairs only']):
        for name,offset,color in [('MPB',-.18,'#1f77b4'),('TS',.18,'#e87512')]:
            values=[]
            for key,arms in groups:
                table=cost[cost.cohort=='additional768'] if metric=='mean_native_seconds' else P
                policy='MPB_selected' if name=='MPB' and key=='unrestricted' else name
                row=table[(table.study==key)&(table.M==arms)&(table.policy==policy)].iloc[0]
                values.append(row[metric]*(100 if metric!='mean_native_seconds' else 1))
            ax.bar(np.arange(4)+offset,values,.35,label=name,color=color)
        ax.set_title(title);ax.set_xticks(range(4),ticks,rotation=35,ha='right',fontsize=8)
    axes[0].legend()
    save_figure(fig,F/'learning_and_cost')


def interpret(out,P,C):
    findings=[]
    for _,r in C[C.policy.isin(['MPB_selected','MPB'])].iterrows():
        if r.study=='unrestricted':
            table=pd.read_csv(folder(r.study,out)/'analysis/paired_comparisons.csv')
            row=table[(table.M==r.M)&(table.horizon==200000)&(table.policy=='MPB_selected')].iloc[0]
            expected=[row.mean_difference,row.ci_low,row.ci_high]
        else:
            name='interpretation.json' if r.study=='restricted10' else 'completion.json'
            data=load(folder(r.study,out)/'analysis'/name)
            mean=data['equal_weight_mean_regret_difference'] if r.study=='restricted10' else data['mean_difference']
            expected=[mean,*data['hierarchical_95_ci']]
        np.testing.assert_allclose([r.mean_difference,r.hierarchical_low,r.hierarchical_high],expected,rtol=1e-12,atol=1e-10)
        label='Unrestricted holdout' if r.study=='unrestricted' else 'Noisier-runner-up population'
        verdict='favors MPB' if r.hierarchical_high<0 else 'favors TS' if r.hierarchical_low>0 else 'spans zero'
        findings.append(f'{label}, {r.M} arms: MPB minus TS mean cumulative regret is {r.mean_difference:+.2f}, with a 95% hierarchical interval [{r.hierarchical_low:+.2f}, {r.hierarchical_high:+.2f}], which {verdict}.')
    conditional=[]
    for _,r in C[(C.study=='unrestricted')&(C.policy=='MPB_selected')].iterrows():
        verdict='favors TS' if r.fixed_suite_low>0 else 'favors MPB' if r.fixed_suite_high<0 else 'spans zero'
        conditional.append(f'{r.M} arms: [{r.fixed_suite_low:+.2f}, {r.fixed_suite_high:+.2f}], which {verdict}')
    findings.append('Conditional on the fixed unrestricted environment suites, the 95% paired mean intervals are '+
        '; '.join(conditional)+'. These quantify Monte Carlo variation on the tested suites; the hierarchical intervals above also account for sampling environments.')
    tail=[]
    for arms in [10,20]:
        part=P[(P.study=='unrestricted')&(P.M==arms)].set_index('policy')
        m,t=part.loc['MPB_selected'],part.loc['TS']
        tail.append(f'{arms} arms: average within-environment ES90 {m.mean_cell_ES90:,.1f} versus {t.mean_cell_ES90:,.1f}, and late failures {100*m.late_failure_rate:.2f}% versus {100*t.late_failure_rate:.2f}%')
    findings.append('Unrestricted tail risk (MPB versus TS): '+'; '.join(tail)+'. A late failure means at most 10% optimal-arm pulls in the last 2,000 decisions.')
    floor=pd.read_csv(folder('unrestricted',out)/'analysis/floor_diagnostics.csv')
    chosen=floor[floor.policy=='MPB_selected']
    count=int(chosen.exceeds_gate.sum())
    findings.append(f'The frozen unrestricted MPB exceeded its historical floor-binding gate in {count} of 48 evaluation environments. This is an evaluation diagnostic; no environment or replication was excluded and no setting was revised.')
    findings.append('All 88 existing environments now have 1,024 paired replications at T = 200,000. The original 256 pairs per environment are preserved byte for byte; 768 new pairs were added without retuning or changing environments.')
    findings.append('More replications improve precision conditional on these environments. Population uncertainty still depends on only 24 environments per unrestricted arm count, 10 restricted 10-arm environments, and 30 restricted 20-arm environments. Different scale floors, environment laws and gap distributions prevent attributing between-study differences solely to variance orientation or arm count. The restricted studies do not establish unrestricted superiority.')
    findings.append('Action and belief diagnostics, checkpoint-resolved recovery, and native cost accompany the outcome comparisons. Cost is reported separately for the historical and additional cohorts because their workloads and machines may differ. TS has no forced warm-up.')
    result=dict(status='complete',replications_per_environment=1024,T=200000,environments=88,
        total_pairs=90112,additional_pairs=67584,findings=findings)
    atomic_json(Path(out)/'analysis/interpretation.json',result)
    return result


def overview(out,P,C,info):
    A=Path(out)/'analysis'
    setup=dict(T=200000,N=2,replications=1024,original=256,additional=768,
        groups={'unrestricted10':24,'unrestricted20':24,'restricted10':10,'restricted20':30},
        policies='Unrestricted: frozen selected MPB, frozen two-arm transfer reference, TS. Restricted: frozen MPB and TS.',
        selected_MPB=dict(c=1.,G=20,unrestricted_floor=.004,restricted_floor=.625),
        reference=dict(c=1.125,G=50,floor=.625),TS='No forced warm-up',
        planning='Historical fully relaxed N=2 planning with largest-first-allocation execution and uniform exact ties. Empirical predicted rewards and the real posterior-mean-leader scale stay fixed during each solve; adaptive arm exploration and original native numerical selectors are unchanged.',
        inference='Equal environment weights; paired seeds; primary hierarchical environment/seed bootstrap, conditional fixed-suite and environment-level t sensitivity intervals. Holm families separated by study, M and policy. Earlier horizons and mechanism examples descriptive.',
        invariants='All priors, truth vectors, permutations/stack seed laws, solver libraries, planning and execution rules preserved. No Nash metrics. No calibration repeated.')
    if (Path(out)/'interruption_recovery.json').exists():
        setup['execution_recovery']=load(Path(out)/'interruption_recovery.json')
    atomic_json(A/'setup.json',setup)
    book=nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell('# NIG 10- and 20-arm replication extension\n\nQuestion: do the existing frozen-policy comparisons persist with 1,024 paired replications per environment? Only Monte Carlo replication count changes; no new population or tuning claim.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image\ndisplay(json.loads(Path('setup.json').read_text()))\ndisplay(json.loads(Path('merge_verification.json').read_text()))"),
        nbformat.v4.new_markdown_cell('## Full-horizon preflight\n\nAll policies were exercised in the historical evaluation replay before new evaluation blocks were dispatched. The initial separate timing and storage estimate omitted the unrestricted transfer reference; the audit preserves the initial estimate and reports full-policy prelaunch timings. Sequential timings also omit parallel resource contention.'),
        nbformat.v4.new_code_cell("display(json.loads(Path('../benchmark_audit.json').read_text()))\ndisplay(json.loads(Path('../execution_runtime.json').read_text()))"),
        nbformat.v4.new_markdown_cell('## Outcomes and paired inference\n\nQuantiles and ES90 are computed within each environment, then averaged equally. Negative paired differences favor MPB; hierarchical intervals resample environments and paired seeds. Fixed-suite intervals condition on these environments.'),
        nbformat.v4.new_code_cell("display(pd.read_csv('paired_comparisons.csv'))\ndisplay(pd.read_csv('policy_summary.csv'))\ndisplay(Image(filename='figures/ensemble_comparison.png'))\ndisplay(Image(filename='figures/regret_trajectories_noisier_runners_up_10_20.png'))"),
        nbformat.v4.new_markdown_cell('## Mechanisms, recovery and cost\n\nAll-arm action/belief, scale-floor, bonus, and checkpoint-resolved recovery diagnostics appear in the three executed component reports. TS samples freely from its first decision; its warm-up endpoint is a diagnostic reference only. Cost cohorts are kept separate.'),
        nbformat.v4.new_code_cell("display(pd.read_csv('computational_cost.csv'))\ndisplay(pd.read_csv('environment_comparisons.csv'))"),
        nbformat.v4.new_markdown_cell('## Interpretation and limitations\n\n'+'\n\n'.join(info['findings'])+'\n\nA controlled variance-orientation comparison with fixed means and gaps would test mechanism more directly. These fixed-policy evaluations provide no new tuning data.'),
    ],metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
    execute(book,A);nbformat.write(book,A/'report.ipynb');export_html(A)
    artifacts={str(p.relative_to(A)):digest(p) for p in sorted(A.rglob('*')) if p.is_file() and p.name!='completion.json'}
    atomic_json(A/'completion.json',dict(status='complete',replications=1024,environments=88,T=200000,
        paired_contexts=90112,new_pairs=67584,historical_pairs=22528,
        historical_raw_preserved=True,all_groups_complete=True,notebook_executed=True,
        all_component_notebooks_executed=True,artifact_sha256=artifacts))


def main(out=OUT,group=None):
    if group:
        report_group(group,out);return
    verify_merged(out)
    for key in SOURCES:
        subprocess.run([sys.executable,str(Path(__file__)),'--out',str(out),'--group',key],check=True)
    P,C=summaries(out);figures(out,P,C);info=interpret(out,P,C);overview(out,P,C,info)
    print(json.dumps(dict(event='all_reports_complete',**{k:v for k,v in load(Path(out)/'analysis/completion.json').items() if k!='artifact_sha256'})),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--group',choices=list(SOURCES))
    args=parser.parse_args();main(args.out,args.group)
