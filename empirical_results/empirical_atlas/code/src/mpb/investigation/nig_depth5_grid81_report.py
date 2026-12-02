"""Saved-result report for the fixed-parameter N2/N5/TS experiment."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from html import escape
import json
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from mpb.investigation.nig_article_study import atomic_json,digest,fingerprint
from mpb.investigation.nig_depth5_grid81 import DEFAULT,verify
from mpb.investigation.nig_fixed_optimal_grid81_report import summarize
from mpb.investigation.nig_map81_report import merge_csv
from mpb.investigation.nig_depth_variance_report import holm


def aggregate(cfg,out):
    out=Path(out);A=out/'analysis';ids=cfg['evaluation_ids'];specs=cfg['policies'];paths=[A/'contexts'/eid for eid in ids]
    for name in ['summary.csv','paired_comparisons.csv','curves.csv','seed_level.csv.gz','timing.csv.gz','scale_diagnostics.csv']:
        merge_csv([p/name for p in paths],A/name)
    summary=pd.read_csv(A/'summary.csv');comp=pd.read_csv(A/'paired_comparisons.csv')
    for _,g in comp.groupby(['policy','comparator','T']):comp.loc[g.index,'p_holm']=holm(g.p)
    comp['primary']=(comp.policy=='MPB_N5')&(comp.comparator=='MPB_N2')&(comp['T']==cfg['T'])
    comp.to_csv(A/'paired_comparisons.csv',index=False)
    samples=np.stack([np.load(p/'samples.npz')['regret'] for p in paths]);R=cfg['evaluation']['replications']
    np.savez_compressed(A/'regret_samples.npz',regret=samples,environment_ids=ids,policies=[p['name'] for p in specs],times=cfg['evaluation']['reporting_times'])
    B=cfg['inference']['bootstrap_draws'];rng=np.random.default_rng(cfg['inference']['bootstrap_seed'])
    pairs=[(0,2,'N2_minus_TS'),(1,2,'N5_minus_TS'),(1,0,'N5_minus_N2')]
    mean_boot=np.zeros((B,len(ids),3));median_boot=np.zeros_like(mean_boot);policy_boot=np.zeros((B,3))
    final=samples[:,:,:,-1]
    for e in range(len(ids)):
        ix=rng.integers(R,size=(B,R));v=final[e,ix];means=v.mean(axis=1);medians=np.median(v,axis=1)
        policy_boot+=means/len(ids)
        for j,(p,q,_) in enumerate(pairs):mean_boot[:,e,j]=means[:,p]-means[:,q];median_boot[:,e,j]=medians[:,p]-medians[:,q]
    global_rows=[]
    for p,spec in enumerate(specs):
        ss=summary[(summary.policy==spec['name'])&(summary['T']==cfg['T'])]
        row=dict(**spec,mean_regret=float(final[:,:,p].mean()),
                 mean_ci_low=float(np.quantile(policy_boot[:,p],.025)),mean_ci_high=float(np.quantile(policy_boot[:,p],.975)),
                 average_cell_median=float(ss.median_regret.mean()),average_cell_ES90=float(ss.ES90.mean()),
                 late_failure_probability=float(ss.late_failure_probability.mean()),optimal_pull_fraction=float(ss.optimal_pull_fraction.mean()),
                 final_identification=float(ss.final_identification.mean()),mean_native_seconds=float(ss.mean_native_seconds.mean()),
                 mean_decision_seconds=float(ss.mean_decision_seconds.mean()),mean_floor_binding=float(ss.floor_binding.mean()) if p<2 else None,
                 max_floor_binding=float(ss.floor_binding.max()) if p<2 else None,binding_over70_cells=int(ss.binding_over70.sum()))
        for q,label in [(2,'vs_TS'),(0,'vs_N2')]:
            d=policy_boot[:,p]-policy_boot[:,q]
            row['mean_difference_'+label]=float((final[:,:,p]-final[:,:,q]).mean())
            row[label+'_ci_low'],row[label+'_ci_high']=map(float,np.quantile(d,[.025,.975]))
        global_rows.append(row)
    global_summary=pd.DataFrame(global_rows);global_summary.to_csv(A/'global_summary.csv',index=False)
    metadata=pd.DataFrame(cfg['environments']);cells=pd.DataFrame(cfg['cells'])
    maps=[];regions=[];profiles=[]
    for j,(p,q,label) in enumerate(pairs):
        base=comp[(comp.policy==specs[p]['name'])&(comp.comparator==specs[q]['name'])&(comp['T']==cfg['T'])].merge(cells,on='environment',validate='one_to_one')
        for spec,alias in [(specs[p],'MPB'),(specs[q],'comparator')]:
            ss=summary[(summary.policy==spec['name'])&(summary['T']==cfg['T'])]
            columns=['mean_regret','median_regret','ES90','q95','floor_binding','late_failure_probability','optimal_pull_fraction']
            base=base.merge(ss[['environment',*columns]].rename(columns={k:alias+'_'+k for k in columns}),on='environment',validate='one_to_one')
        base['contrast']=label;maps.append(base)
        for region,mask in [('all',np.ones(len(metadata),bool)),('rho<1',metadata.rho<1),('rho=1',np.isclose(metadata.rho,1)),('rho>1',metadata.rho>1),('rho>1, gap>=.2',(metadata.rho>1)&(metadata.gap>=.2))]:
            e=np.flatnonzero(mask);ss=base[base.environment.isin(metadata.loc[e,'id'])];b=mean_boot[:,e,j].mean(axis=1)
            regions.append(dict(contrast=label,region=region,cells=len(e),mean_difference=float((final[e,:,p]-final[e,:,q]).mean()),
                ci_low=float(np.quantile(b,.025)),ci_high=float(np.quantile(b,.975)),
                average_cell_median_difference=float((np.median(final[e,:,p],axis=1)-np.median(final[e,:,q],axis=1)).mean()),
                lower_mean_cells=int((ss.mean_difference<0).sum()),lower_median_cells=int((ss.marginal_median_difference<0).sum()),
                significant_lower_mean_cells=int(((ss.mean_difference<0)&(ss.p_holm<.05)).sum())))
        for key,levels in [('gap',cfg['grid']['gaps']),('rho',cfg['grid']['variance_ratios'])]:
            for x in levels:
                e=np.flatnonzero(np.isclose(metadata[key],x));assert len(e)==9
                mb=mean_boot[:,e,j].mean(axis=1);db=median_boot[:,e,j].mean(axis=1)
                profiles.append(dict(contrast=label,axis=key,value=x,other_axis_cells=9,
                    mean_difference=float((final[e,:,p]-final[e,:,q]).mean()),mean_ci_low=float(np.quantile(mb,.025)),mean_ci_high=float(np.quantile(mb,.975)),
                    median_difference=float((np.median(final[e,:,p],axis=1)-np.median(final[e,:,q],axis=1)).mean()),median_ci_low=float(np.quantile(db,.025)),median_ci_high=float(np.quantile(db,.975))))
    maps=pd.concat(maps,ignore_index=True);maps.to_csv(A/'map_cells.csv',index=False)
    regions=pd.DataFrame(regions);regions.to_csv(A/'region_summary.csv',index=False)
    profiles=pd.DataFrame(profiles);profiles.to_csv(A/'axis_profiles.csv',index=False)
    atomic_json(A/'bootstrap_info.json',dict(draws=B,seed=cfg['inference']['bootstrap_seed'],intervals='Paired within-environment resampling; fixed equal-cell stratification. Marginal-profile intervals are pointwise, not simultaneous. Median profiles average within-cell marginal-median differences.'))
    return summary,comp,maps,samples,global_summary,regions,profiles


def plots(cfg,out,summary,comp,maps,samples,global_summary,regions,profiles):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);A=out/'analysis';D=A/'figures';D.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    names=[];colors={'MPB_N2':'#777777','MPB_N5':'#24699b','TS':'#ad6029'}
    labels={'MPB_N2':'MPB N=2','MPB_N5':'MPB N=5','TS':'TS'}
    def save(fig,name,vector=False):
        fig.savefig(D/(name+'.png'),dpi=175,bbox_inches='tight')
        if vector:fig.savefig(D/(name+'.svg'),bbox_inches='tight');fig.savefig(D/(name+'_preview.png'),dpi=115,bbox_inches='tight')
        plt.close(fig);names.append(name)
    for contrast,title in [('N5_minus_TS','NIG: N=5, c=1.125, σ\u0332=0.625'),('N5_minus_N2','NIG planning depth: N=5 minus N=2')]:
        fig,axes=plt.subplots(2,2,figsize=(11.6,8.1),layout='constrained')
        for row,key in enumerate(['gap','rho']):
            s=profiles[(profiles.contrast==contrast)&(profiles.axis==key)].sort_values('value')
            for col,metric in enumerate(['mean','median']):
                ax=axes[row,col];ax.plot(s.value,s[metric+'_difference'],'o-',color='#24699b',ms=4)
                ax.fill_between(s.value,s[metric+'_ci_low'],s[metric+'_ci_high'],color='#24699b',alpha=.17,lw=0)
                ax.axhline(0,color='gray',lw=.8);ax.set_xscale('log');ax.minorticks_off();ax.set_title('Mean performance' if col==0 else 'Median performance',fontweight='bold')
                ax.set_ylabel(('Mean' if col==0 else 'Average cell-median')+' '+('MPB − TS regret' if contrast=='N5_minus_TS' else 'N5 − N2 regret'))
                x=cfg['grid']['gaps' if key=='gap' else 'variance_ratios']
                ax.set_xticks(x,[f'{v:g}' for v in x] if key=='gap' else ['1/9','.192','1/3','.577','1','1.73','3','5.20','9'],fontsize=8.5)
                ax.set_xlabel('Mean gap Δ' if key=='gap' else 'Variance ratio ρ = σ₂²/σ₁²')
                if key=='rho':ax.axvline(1,color='#999999',lw=.8)
        fig.suptitle(title+f', T={cfg["T"]:,}, {cfg["evaluation"]["replications"]:,} replication seeds/cell',fontsize=12)
        fig.supxlabel('Fixed optimal-arm variance (1, ρ); G=50/arm; c and floor transferred from N2.\nEqual weight over nine values of the other axis. Shading: pointwise 95% paired bootstrap intervals.',fontsize=8)
        save(fig,'N5_gap_and_variance_ratio' if contrast=='N5_minus_TS' else 'depth_gap_and_variance_ratio',True)
        t=maps[maps.contrast==contrast];keys=['mean_difference','marginal_median_difference'];limit=max(abs(t[keys].to_numpy().ravel())) or 1.
        fig,axes=plt.subplots(1,2,figsize=(12,6.3),layout='constrained')
        for ax,key in zip(axes,keys):
            m=np.array([[t[np.isclose(t.rho,r)&np.isclose(t.gap,g)][key].iloc[0] for g in cfg['grid']['gaps']] for r in cfg['grid']['variance_ratios']])
            im=ax.imshow(m,origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
            for i in range(9):
                for j in range(9):ax.text(j,i,f'{m[i,j]:+.1f}',ha='center',va='center',fontsize=7,color='white' if abs(m[i,j])>.6*limit else '#172331')
            ax.set_xticks(range(9),[f'{g:g}' for g in cfg['grid']['gaps']],fontsize=8)
            ax.set_yticks(range(9),[f'{r:.3g}' for r in cfg['grid']['variance_ratios']]);ax.set_xlabel('Gap Δ');ax.set_ylabel('Variance ratio ρ')
            ax.set_title('Mean' if key=='mean_difference' else 'Median')
        fig.colorbar(im,ax=axes,shrink=.75,label=contrast.replace('_',' ')+' cumulative pseudo-regret')
        fig.suptitle(title+f' · T={cfg["T"]:,}, R={cfg["evaluation"]["replications"]:,}/cell',fontsize=11)
        save(fig,contrast+'_heatmaps',True)
    curves=pd.read_csv(A/'curves.csv');cases=[(.35,9.),(.1,1/9)]
    for name,keys,ylabel in [('regret_trajectories',['mean_regret'],'Cumulative pseudo-regret'),('paired_trajectories',['mean_difference_vs_TS'],'MPB − TS pseudo-regret'),
            ('optimal_actions',['next_optimal_probability'],'Probability of selecting optimal arm'),('arm_pulls',['optimal_pulls','inferior_pulls'],'Cumulative pulls'),
            ('posterior_means',['optimal_mean','inferior_mean'],'Posterior mean'),('posterior_uncertainty',['optimal_uncertainty','inferior_uncertainty'],'Posterior SD of arm mean'),
            ('leader_accuracy',['leader_accuracy'],'Posterior leader accuracy'),('shared_scale',['Z'],'Shared real-leader Z'),
            ('adaptive_gamma',['optimal_gamma','inferior_gamma'],'Adaptive gamma'),('exploration_bonus',['optimal_bonus','inferior_bonus'],'Exploration bonus')]:
        fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
        for ax,(gap,rho) in zip(axes,cases):
            eid=next(e['id'] for e in cfg['environments'] if np.isclose(e['gap'],gap) and np.isclose(e['rho'],rho))
            for spec in cfg['policies']:
                p=spec['name']
                if name in ['shared_scale','adaptive_gamma','exploration_bonus','paired_trajectories'] and p=='TS':continue
                s=curves[(curves.environment==eid)&(curves.policy==p)].sort_values('t')
                for k,key in enumerate(keys):ax.plot(s.t,s[key],color=colors[p],ls='-' if k==0 else '--',label=labels[p]+(' optimal' if len(keys)>1 and k==0 else ' inferior' if len(keys)>1 else ''))
                if name in ['regret_trajectories','paired_trajectories']:
                    prefix='regret' if name=='regret_trajectories' else 'difference';ax.fill_between(s.t,s[prefix+'_ci_low'],s[prefix+'_ci_high'],color=colors[p],alpha=.12)
            if name=='paired_trajectories':ax.axhline(0,color='gray',lw=.8)
            if name=='posterior_means':ax.axhline(gap/2,color='gray',lw=.7);ax.axhline(-gap/2,color='gray',lw=.7,ls='--')
            ax.set_title(f'Δ={gap:g}, ρ={rho:.3g}');ax.set_xlabel('Completed observations');ax.set_ylabel(ylabel);ax.legend(fontsize=7)
        save(fig,name)
    for name in ['regret_ecdf','paired_depth_distribution']:
        fig,axes=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
        for ax,(gap,rho) in zip(axes,cases):
            e=next(i for i,v in enumerate(cfg['environments']) if np.isclose(v['gap'],gap) and np.isclose(v['rho'],rho))
            if name=='regret_ecdf':
                for p,spec in enumerate(cfg['policies']):
                    v=samples[e,:,p,-1];ax.step(np.sort(v),np.arange(1,len(v)+1)/len(v),label=labels[spec['name']],color=colors[spec['name']])
                ax.set_xlabel('Final pseudo-regret');ax.set_ylabel('ECDF');ax.legend(fontsize=8)
            else:ax.hist(samples[e,:,1,-1]-samples[e,:,0,-1],bins=40,color='#24699b');ax.axvline(0,color='black',lw=.8);ax.set_xlabel('N5 − N2 pseudo-regret');ax.set_ylabel('Replications')
            ax.set_title(f'Δ={gap:g}, ρ={rho:.3g}')
        save(fig,name)
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained');g=global_summary
    for ax,key,label,scale in zip(axes,['mean_regret','late_failure_probability','mean_native_seconds'],['Equal-cell mean pseudo-regret','Late failure probability (%)','Native episode time (ms)'],[1,100,1000]):
        ax.bar(range(3),scale*g[key],color=[colors[p['name']] for p in cfg['policies']]);ax.set_xticks(range(3),['N=2','N=5','TS']);ax.set_ylabel(label)
    fig.suptitle('Paired evaluation: performance, late failure and recorded runtime');save(fig,'performance_and_cost')
    return names


def written_report(cfg,out,summary,comp,maps,samples,global_summary,regions,profiles,names):
    import nbformat as nb
    out=Path(out);A=out/'analysis';g=global_summary.set_index('name');n2=g.loc['MPB_N2'];n5=g.loc['MPB_N5'];ts=g.loc['TS']
    d=regions[(regions.contrast=='N5_minus_N2')&(regions.region=='all')].iloc[0]
    text=[
        f'The fully relaxed NIG policy is compared at planning horizons N2 and N5 on all 81 fixed-optimal-variance environments. Both use c=1.125, floor=.625, G50 observations per arm, shared NIG(0,1,3,2) priors and T={cfg["T"]:,}. TS has no forced warm-up. Every warm-up observation counts in time and regret.',
        'This is a transferred-parameter sensitivity study: the c/G setting came from the preceding N2 calibration, and was not retuned for N5. The environment construction was previously chosen after exploratory evidence. Conclusions are conditional on this domain and tuning. Final N2, N5 and TS share new paired reward stacks and random labels. Preflight and pilot are independent of final evaluation and do not select parameters, cells or sample size.',
        f'Final evaluation has {cfg["evaluation"]["replications"]:,} independent replications per cell. The sole algorithmic change is the planning horizon. The named N2/N5 solver preserves the original convexity guard, full enumeration of 2^N sequences when guarded, original constrained multistart IPOPT fallback otherwise, strict ascending-mask plan selector and largest-first-allocation execution. The N2 and TS implementations match the preceding backend on smoke bridges. Multistart NLP fallback is not a global certificate for nonconvex states.',
        f'Equal-cell mean pseudo-regret is {n5.mean_regret:.2f} for N5, {n2.mean_regret:.2f} for N2 and {ts.mean_regret:.2f} for TS. N5 minus N2 is {d.mean_difference:+.2f}, with paired stratified bootstrap 95% interval [{d.ci_low:.2f},{d.ci_high:.2f}]. N5 minus TS is {n5.mean_difference_vs_TS:+.2f} [{n5.vs_TS_ci_low:.2f},{n5.vs_TS_ci_high:.2f}].',
        f'N5 has lower sample means than N2 in {int(d.lower_mean_cells)}/81 cells and lower marginal medians in {int(d.lower_median_cells)}/81. {int(d.significant_lower_mean_cells)} paired mean comparisons favor N5 after Holm correction across the 81 primary depth tests. Separate families describe each horizon versus TS. Negative and uncertain effects remain in the full grid.',
        f'The grid-average late-failure probability, defined as at most 10% optimal pulls in the final min(2000,T) decisions, is {100*n5.late_failure_probability:.2f}% for N5, {100*n2.late_failure_probability:.2f}% for N2 and {100*ts.late_failure_probability:.2f}% for TS. Average cell ES90 is {n5.average_cell_ES90:.2f}, {n2.average_cell_ES90:.2f} and {ts.average_cell_ES90:.2f}, respectively. These distributional measures qualify the mean/median comparisons.',
        f'Mean post-warm-up floor binding is {100*n5.mean_floor_binding:.2f}% for N5 and {100*n2.mean_floor_binding:.2f}% for N2. Their maximum cell-average binding rates are {100*n5.max_floor_binding:.2f}% and {100*n2.max_floor_binding:.2f}%. Every candidate uses the fixed .625 floor. Native episode time under the shared workload averages {1000*n5.mean_native_seconds:.2f} ms for N5 and {1000*n2.mean_native_seconds:.2f} ms for N2; this is recorded workload timing, not an isolated hardware benchmark.',
        'The four-panel N5-versus-TS figure averages over nine ratios at each gap and nine gaps at each ratio. Median effects are differences of within-cell marginal medians, then averages. Shading is pointwise 95% paired bootstrap uncertainty, not a simultaneous band. The companion direct depth figure uses N5 minus N2. Full-cell maps, outcome ECDFs, paired distributions, allocations, posterior states, gamma, scale and recorded costs are supplied.',
        'Changing N can change which maximizing plan is selected, including among tied or nearly tied sequences. The same mask order and strict floating-point selector are retained at both horizons. No tie rule, dynamics or exploration formula is modified to favor a depth. Future N5-specific tuning requires a separate calibration and fresh evaluation, rather than a replacement chosen from these final results.'
    ]
    info=dict(status='complete',planning_horizons=[2,5],formulation_changes=0,interpretation=text,source_sha256=digest(Path(__file__)))
    atomic_json(A/'interpretation.json',info);(A/'interpretation.txt').write_text('\n\n'.join(text)+'\n')
    html=['<!doctype html><meta charset="utf-8"><title>NIG N2 versus N5: fixed tuning</title>',
        '<style>body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:0 22px;line-height:1.55;color:#172331}img{max-width:100%}table{display:block;overflow:auto;border-collapse:collapse;font-size:12px}td,th{padding:6px;border-bottom:1px solid #ddd}</style>',
        '<h1>NIG planning depth: N=2 versus N=5 at fixed tuning</h1>']
    html+=['<p>'+escape(p)+'</p>' for p in text]
    html+=['<h2>N5 versus TS</h2><img src="figures/N5_gap_and_variance_ratio.png">',
           '<h2>Direct planning-depth comparison</h2><img src="figures/depth_gap_and_variance_ratio.png">',
           '<p><a href="figures/N5_gap_and_variance_ratio.svg">N5 vector figure</a> · <a href="figures/depth_gap_and_variance_ratio.svg">Depth vector figure</a> · <a href="NIG_9x9_retuned_review.ipynb">Executed notebook</a></p>',
           '<h2>Independent evaluation summary</h2>',global_summary.round(5).to_html(index=False),
           '<h2>Variance-region contrasts</h2>',regions.round(5).to_html(index=False)]
    html+=['<img src="figures/'+name+'.png">' for name in names if name not in ['N5_gap_and_variance_ratio','depth_gap_and_variance_ratio']]
    html+=['<p><a href="summary.csv">Full summaries and quantiles</a> · <a href="paired_comparisons.csv">Paired effects and confidence intervals</a> · <a href="axis_profiles.csv">Marginal profiles and intervals</a> · <a href="scale_diagnostics.csv">Scale and checkpoint recovery</a> · <a href="../protocol.json">Frozen protocol</a></p>']
    (A/'report.html').write_text('\n'.join(html))
    setup=f'from pathlib import Path\nimport json,pandas as pd\nfrom IPython.display import display,Image\nOUT=Path({str(out)!r})\nA=OUT/"analysis"\ndisplay(json.loads((OUT/"protocol.json").read_text()))'
    cells=[nb.v4.new_markdown_cell('# NIG N2 versus N5: fixed transferred tuning\n\n'+'\n\n'.join(text[:3])),nb.v4.new_code_cell(setup),
        nb.v4.new_markdown_cell('## Performance and paired inference\n\n'+'\n\n'.join(text[3:5])),
        nb.v4.new_code_cell('display(pd.read_csv(A/"global_summary.csv"))\ndisplay(pd.read_csv(A/"region_summary.csv"))\ndisplay(Image(filename=str(A/"figures/N5_gap_and_variance_ratio.png")))\ndisplay(Image(filename=str(A/"figures/depth_gap_and_variance_ratio.png")))'),
        nb.v4.new_markdown_cell('## Distributions, actions, beliefs and scale\n\n'+'\n\n'.join(text[5:8])),
        nb.v4.new_code_cell('for name in '+repr([name for name in names if name not in ['N5_gap_and_variance_ratio','depth_gap_and_variance_ratio']])+':\n    display(Image(filename=str(A/"figures"/(name+".png"))))'),
        nb.v4.new_markdown_cell('## Full standard summaries and reproducibility\n\nEach cell has mean/CI, median, SD, six quantiles, ES90, paired effects/wins, allocation and posterior diagnostics, late failures, floor counters and cost. Recovery times use saved checkpoints. Current scope excludes Nash regret.'),
        nb.v4.new_code_cell('display(pd.read_csv(A/"summary.csv"))\ndisplay(pd.read_csv(A/"paired_comparisons.csv"))\ndisplay(pd.read_csv(A/"scale_diagnostics.csv"))'),
        nb.v4.new_markdown_cell('## Interpretation and next experiment\n\n'+'\n\n'.join(text[3:]))]
    book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    nb.write(book,A/'NIG_9x9_retuned_review.ipynb')
    return info


def report(out=DEFAULT,workers=6):
    out=Path(out);cfg=verify(out);A=out/'analysis';A.mkdir(exist_ok=True)
    progress=json.loads((out/'evaluation/progress.json').read_text())
    assert progress['status']=='complete' and progress['completed']==len(cfg['evaluation_ids'])*cfg['evaluation']['replications']
    records=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for i,future in enumerate(as_completed([pool.submit(summarize,(cfg,str(out),eid)) for eid in cfg['evaluation_ids']]),1):
            records.append(future.result());atomic_json(A/'progress.json',dict(status='running',completed=i,total=len(cfg['evaluation_ids'])))
    data=aggregate(cfg,out);names=plots(cfg,out,*data);written_report(cfg,out,*data,names)
    shutil.copy2(Path(__file__),A/'analysis_source.py')
    atomic_json(A/'completion.json',dict(status='report_generated',environments=len(records),replications=cfg['evaluation']['replications'],
        all_raw_hashes_verified=True,all_replication_ids_verified=True,solver_fallbacks=sum(r['solver_fallbacks'] for r in records),source_sha256=digest(Path(__file__))))
    atomic_json(A/'progress.json',dict(status='complete',completed=len(records),total=len(records)))
    return dict(report=str(A/'report.html'),N5_figure=str(A/'figures/N5_gap_and_variance_ratio.png'),depth_figure=str(A/'figures/depth_gap_and_variance_ratio.png'))
