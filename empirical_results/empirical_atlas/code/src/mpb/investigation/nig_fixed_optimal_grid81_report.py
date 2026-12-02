"""Fixed-optimal NIG c/G analysis with the original adaptive MPB formulation."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from html import escape
import json
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy import stats

from mpb.investigation.nig_article_study import atomic_json,digest,fingerprint,verify_frozen
from mpb.investigation.nig_fixed_optimal_grid81 import DEFAULT,open_raw
from mpb.investigation.nig_fine_floor import unpack_arrays
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.investigation.nig_depth_variance_report import mean_interval,es90,holm
from mpb.investigation.nig_map81_report import paired_summary,merge_csv


def summarize(payload):
    cfg,out,eid=payload;out=Path(out);selection=json.loads((out/'selection.json').read_text());specs=selection['evaluation_specs']
    env=next(e for e in cfg['environments'] if e['id']==eid);R=cfg['evaluation']['replications'];P=len(specs);times=cfg['evaluation']['reporting_times']
    dest=out/'analysis/contexts'/eid;dest.mkdir(parents=True,exist_ok=True)
    values=np.zeros((R,P,len(times)));floor=np.full_like(values,np.nan);late=np.zeros_like(values)
    seen=[];rows=[];cost=[];sums={};trajectories=[];fallbacks=0;scale_rows=[]
    for raw in sorted((out/'evaluation/raw'/eid).glob('*.npz.zst')):
        receipt=receipt_read(raw.with_suffix('.json.gz'))
        assert receipt['protocol_sha256']==fingerprint(cfg) and receipt['selection_sha256']==digest(out/'selection.json')
        assert receipt['source_sha256']==cfg['source_sha256'] and receipt['raw_sha256']==digest(raw)
        assert receipt['replay_verified'] and receipt['bytes_verified'] and receipt['action_pack_verified']
        with open_raw(raw) as z:a=unpack_arrays(z)
        ids=a['replication_ids'];seen.extend(ids.tolist());cp=a['observations'];perm=a['permutations'];positions=np.searchsorted(cp,times)
        assert np.array_equal(cp[positions],times)
        traj=[]
        for p,spec in enumerate(specs):
            counts=a[f'p{p}_counts'];states=a[f'p{p}_states'];mu=states[:,:,0];kap=states[:,:,1]
            sd=np.sqrt(states[:,:,3]/(states[:,:,2]-1));uncertainty=sd/np.sqrt(kap)
            leaders=np.take_along_axis(perm,np.argmax(np.take_along_axis(mu,perm[:,None,:],axis=2),axis=2),axis=1)
            actions=np.unpackbits(a[f'p{p}_action_bits'],count=cfg['T'],axis=1,bitorder='little')
            C=a[f'p{p}_coefficient'];Z=a[f'p{p}_Z'];warm=2*spec['G'];regret=env['gap']*counts[:,:,1]
            values[ids,p]=regret[:,positions];traj.append(regret)
            np.testing.assert_allclose(env['gap']*actions.sum(axis=1),a['final_regret'][:,p],rtol=0,atol=1e-10)
            next_opt=np.full((len(ids),len(cp)),np.nan);valid=cp<cfg['T'];next_opt[:,valid]=actions[:,cp[valid]]==0
            curves=dict(regret=regret,optimal_pulls=counts[:,:,0],inferior_pulls=counts[:,:,1],
                        optimal_mean=mu[:,:,0],inferior_mean=mu[:,:,1],optimal_sigma=sd[:,:,0],inferior_sigma=sd[:,:,1],
                        optimal_uncertainty=uncertainty[:,:,0],inferior_uncertainty=uncertainty[:,:,1],leader_accuracy=(leaders==0).astype(float),
                        next_optimal_probability=next_opt,coefficient=C,Z=Z,optimal_gamma=C/sd[:,:,0],inferior_gamma=C/sd[:,:,1],
                        optimal_bonus=C/np.sqrt(kap[:,:,0]),inferior_bonus=C/np.sqrt(kap[:,:,1]))
            if spec['name']!='TS':
                mechanism=a[f'p{p}_mechanism_counts'];denom=np.maximum(1,cp-warm)
                for key,v in [('floor_binding',mechanism[:,:,1:].sum(axis=2)),('correct_leader_fraction',mechanism[:,:,0]),
                              ('floor_correct_fraction',mechanism[:,:,1]),('floor_wrong_fraction',mechanism[:,:,2])]:
                    curves[key]=np.where(cp[None,:]>warm,v/denom,np.nan)
                floor[ids,p]=curves['floor_binding'][:,positions]
            if p not in sums:sums[p]={key:np.zeros(len(cp)) for key in curves}
            for key,matrix in curves.items():sums[p][key]+=matrix.sum(axis=0)
            for j,rep in enumerate(ids):
                if spec['name']!='TS':
                    valid_Z=(cp>=warm)&(cp<cfg['T']);sampled_Z=Z[j,valid_Z]
                    init=np.searchsorted(cp,warm);wrong=bool(leaders[j,init]!=0)
                    correct=cp[(cp>=warm)&(leaders[j]==0)]
                    scale_rows.append(dict(environment=eid,policy=spec['name'],G=spec['G'],replication=int(rep),
                        checkpoint_Z_min=float(sampled_Z.min()),checkpoint_Z_max=float(sampled_Z.max()),
                        checkpoint_Z_std=float(sampled_Z.std()),checkpoint_Z_cv=float(sampled_Z.std()/sampled_Z.mean()),
                        checkpoint_Z_equal_floor_fraction=float(np.mean(sampled_Z==spec['sigma_floor'])),
                        exact_floor_binding=float(mechanism[j,-1,1:].sum()/(cfg['T']-warm)),
                        wrong_after_warmup=wrong,final_leader_correct=bool(leaders[j,-1]==0),
                        first_correct_leader_checkpoint=int(correct[0]) if len(correct) else None,
                        checkpoint_recovery_delay=int(correct[0]-warm) if wrong and len(correct) else None))
                cost.append(dict(environment=eid,policy=spec['name'],replication=int(rep),
                                 **{key:float(a[f'p{p}_{key}'][j]) for key in ['decision_seconds','simulation_seconds','decision_calls','solver_fallbacks']}))
                fallbacks+=int(a[f'p{p}_solver_fallbacks'][j])
                for h,T in enumerate(times):
                    k=positions[h];late[rep,p,h]=np.mean(actions[j,max(0,T-2000):T]==0)
                    row=dict(environment=eid,replication=int(rep),policy=spec['name'],T=T,regret=float(regret[j,k]),
                             optimal_pull_fraction=float(counts[j,k,0]/T),late_optimal_fraction=float(late[rep,p,h]),
                             final_identification=bool(leaders[j,k]==0),final_action_optimal=bool(actions[j,T-1]==0),
                             optimal_mean=float(mu[j,k,0]),inferior_mean=float(mu[j,k,1]),
                             optimal_uncertainty=float(uncertainty[j,k,0]),inferior_uncertainty=float(uncertainty[j,k,1]))
                    if spec['name']!='TS':
                        init=np.searchsorted(cp,warm);row['wrong_after_warmup']=bool(leaders[j,init]!=0)
                        for key in ['floor_binding','correct_leader_fraction','floor_correct_fraction','floor_wrong_fraction']:row[key]=float(curves[key][j,k])
                    rows.append(row)
        trajectories.append((ids,np.stack(traj,axis=1)))
    assert sorted(seen)==list(range(R));full=np.zeros((R,P,len(cp)))
    for ids,values_ in trajectories:full[ids]=values_
    seed=pd.DataFrame(rows);timing=pd.DataFrame(cost);seed.to_csv(dest/'seed_level.csv.gz',index=False);timing.to_csv(dest/'timing.csv.gz',index=False)
    pd.DataFrame(scale_rows).to_csv(dest/'scale_diagnostics.csv',index=False)
    np.savez_compressed(dest/'samples.npz',regret=values,floor=floor,late=late,times=times)
    summary=[];comparisons=[];curves=[];ts=P-1;chosen=next(i for i,p in enumerate(specs) if p==selection['selected'])
    rng=np.random.default_rng(np.random.SeedSequence([cfg['inference']['bootstrap_seed'],int(eid[4:12],16)]))
    ix=rng.integers(R,size=(cfg['inference']['bootstrap_draws'],R))
    for p,spec in enumerate(specs):
        cost_=timing[timing.policy==spec['name']]
        for h,T in enumerate(times):
            x=values[:,p,h];mean,lo,hi=mean_interval(x);ss=seed[(seed.policy==spec['name'])&(seed['T']==T)]
            row=dict(environment=eid,policy=spec['name'],G=spec['G'],c=spec['c'],sigma_floor=spec['sigma_floor'],T=T,n=R,
                     mean_regret=mean,mean_ci_low=lo,mean_ci_high=hi,std=float(x.std(ddof=1)),median_regret=float(np.median(x)),
                     ES90=float(es90(x)),**{f'q{int(100*q)}':float(np.quantile(x,q)) for q in [.1,.25,.5,.75,.9,.95]},
                     late_failure_probability=float(np.mean(late[:,p,h]<=.1)),mean_native_seconds=float(cost_.simulation_seconds.mean()),
                     native_seconds_std=float(cost_.simulation_seconds.std(ddof=1)),total_native_seconds=float(cost_.simulation_seconds.sum()),
                     mean_decision_seconds=float(cost_.decision_seconds.sum()/cost_.decision_calls.sum()),solver_fallbacks=int(cost_.solver_fallbacks.sum()))
            for key in ['optimal_pull_fraction','late_optimal_fraction','final_identification','final_action_optimal','wrong_after_warmup',
                        'optimal_mean','inferior_mean','optimal_uncertainty','inferior_uncertainty','floor_binding',
                        'correct_leader_fraction','floor_correct_fraction','floor_wrong_fraction']:
                row[key]=float(ss[key].mean()) if key in ss and ss[key].notna().any() else None
            row['binding_over70']=bool(p!=ts and floor[:,p,h].mean()>.7);summary.append(row)
            targets=[(ts,'vs_TS')] if p!=ts else []
            if p==chosen:targets += [(q,'selected_vs_'+specs[q]['name']) for q in range(P-1) if q!=chosen]
            for q,label in targets:
                y=values[:,q,h];res=dict(environment=eid,policy=spec['name'],comparator=specs[q]['name'],comparison=label,T=T,**paired_summary(x,y))
                if T==cfg['T'] and (p==chosen or label!='vs_TS'):
                    bx=x[ix];by=y[ix];med=np.median(bx,axis=1)-np.median(by,axis=1);bm=(bx-by).mean(axis=1)
                    tail=es90(bx)-es90(by)
                    res.update(mean_bootstrap_ci_low=float(np.quantile(bm,.025)),mean_bootstrap_ci_high=float(np.quantile(bm,.975)),
                               median_ci_low=float(np.quantile(med,.025)),median_ci_high=float(np.quantile(med,.975)),
                               ES90_difference=float(es90(x)-es90(y)),ES90_ci_low=float(np.quantile(tail,.025)),ES90_ci_high=float(np.quantile(tail,.975)))
                comparisons.append(res)
        half=stats.t.ppf(.975,R-1)*full[:,p].std(axis=0,ddof=1)/np.sqrt(R);d=full[:,p]-full[:,ts]
        dh=stats.t.ppf(.975,R-1)*d.std(axis=0,ddof=1)/np.sqrt(R)
        for j,t in enumerate(cp):
            row=dict(environment=eid,policy=spec['name'],t=int(t),**{key:float(v[j]/R) for key,v in sums[p].items()},
                     regret_ci_low=float(full[:,p,j].mean()-half[j]),regret_ci_high=float(full[:,p,j].mean()+half[j]),
                     median_regret=float(np.median(full[:,p,j])),mean_difference_vs_TS=float(d[:,j].mean()),
                     difference_ci_low=float(d[:,j].mean()-dh[j]),difference_ci_high=float(d[:,j].mean()+dh[j]))
            row['mean_regret']=row.pop('regret');curves.append(row)
    for name,data in [('summary',summary),('paired_comparisons',comparisons),('curves',curves)]:pd.DataFrame(data).to_csv(dest/(name+'.csv'),index=False)
    return dict(environment=eid,replications_verified=R,solver_fallbacks=fallbacks)


def aggregate(cfg,out):
    out=Path(out);dest=out/'analysis';selection=json.loads((out/'selection.json').read_text());specs=selection['evaluation_specs']
    paths=[dest/'contexts'/eid for eid in cfg['evaluation_ids']]
    for name in ['summary.csv','paired_comparisons.csv','curves.csv','seed_level.csv.gz','timing.csv.gz','scale_diagnostics.csv']:merge_csv([p/name for p in paths],dest/name)
    summary=pd.read_csv(dest/'summary.csv');comp=pd.read_csv(dest/'paired_comparisons.csv')
    for _,g in comp.groupby(['policy','comparator','T']):comp.loc[g.index,'p_holm']=holm(g.p)
    comp['primary']=(comp.policy==selection['selected']['name'])&(comp.comparator=='TS')&(comp['T']==cfg['T'])
    comp.to_csv(dest/'paired_comparisons.csv',index=False)
    samples=np.stack([np.load(p/'samples.npz')['regret'] for p in paths])
    np.savez_compressed(dest/'regret_samples.npz',regret=samples,environment_ids=cfg['evaluation_ids'],policies=[p['name'] for p in specs],times=cfg['evaluation']['reporting_times'])
    primary=comp[comp.primary].merge(pd.DataFrame(cfg['cells']),on='environment',validate='one_to_one')
    for spec,alias in [(selection['selected'],'MPB'),(specs[-1],'TS'),(selection['reference'],'reference')]:
        s=summary[(summary.policy==spec['name'])&(summary['T']==cfg['T'])]
        cols=['mean_regret','median_regret','q95','ES90','late_failure_probability','floor_binding','binding_over70','optimal_pull_fraction','final_identification']
        primary=primary.merge(s[['environment',*cols]].rename(columns={k:alias+'_'+k for k in cols}),on='environment',validate='one_to_one')
    primary['mean_percent_difference']=100*primary.mean_difference/primary.TS_mean_regret
    primary['median_percent_difference']=100*primary.marginal_median_difference/primary.TS_median_regret
    primary.to_csv(dest/'map_cells.csv',index=False)
    rng=np.random.default_rng(cfg['inference']['bootstrap_seed']);B=cfg['inference']['bootstrap_draws'];R=cfg['evaluation']['replications']
    global_boot=np.zeros((B,len(specs)));region_boot=np.zeros((B,3,len(specs)))
    scopes=[lambda e:e['rho']<1,lambda e:e['rho']>1,lambda e:e['rho']==1]
    denominators=[sum(f(e) for e in cfg['environments']) for f in scopes]
    for i in range(len(paths)):
        ix=rng.integers(R,size=(B,R));v=samples[i,ix,:,-1].mean(axis=1);global_boot+=v/len(paths)
        for j,f in enumerate(scopes):
            if f(cfg['environments'][i]):region_boot[:,j]+=v/denominators[j]
    chosen=next(i for i,p in enumerate(specs) if p==selection['selected']);ref=next(i for i,p in enumerate(specs) if p==selection['reference']);ts=len(specs)-1
    global_rows=[]
    for p,spec in enumerate(specs):
        ss=summary[(summary.policy==spec['name'])&(summary['T']==cfg['T'])];cc=comp[(comp.policy==spec['name'])&(comp.comparator=='TS')&(comp['T']==cfg['T'])]
        d=global_boot[:,p]-global_boot[:,ts];dr=global_boot[:,p]-global_boot[:,ref]
        global_rows.append(dict(**spec,mean_regret=float(ss.mean_regret.mean()),mean_ci_low=float(np.quantile(global_boot[:,p],.025)),mean_ci_high=float(np.quantile(global_boot[:,p],.975)),
                                mean_difference_vs_TS=float((samples[:,:,p,-1]-samples[:,:,ts,-1]).mean()),
                                difference_ci_low=float(np.quantile(d,.025)),difference_ci_high=float(np.quantile(d,.975)),
                                mean_difference_vs_reference=float((samples[:,:,p,-1]-samples[:,:,ref,-1]).mean()),
                                reference_ci_low=float(np.quantile(dr,.025)),reference_ci_high=float(np.quantile(dr,.975)),
                                average_cell_median=float(ss.median_regret.mean()),average_cell_ES90=float(ss.ES90.mean()),
                                late_failure_probability=float(ss.late_failure_probability.mean()),optimal_pull_fraction=float(ss.optimal_pull_fraction.mean()),
                                posterior_leader_accuracy=float(ss.final_identification.mean()),max_floor_binding=float(ss.floor_binding.max()) if p!=ts else None,
                                binding_over70_cells=int(ss.binding_over70.sum()),mean_native_seconds=float(ss.mean_native_seconds.mean()),
                                lower_mean_cells=int((cc.mean_difference<0).sum()),lower_median_cells=int((cc.marginal_median_difference<0).sum()),
                                significant_lower_mean_cells=int(((cc.mean_difference<0)&(cc.p_holm<.05)).sum())))
    global_summary=pd.DataFrame(global_rows);global_summary.to_csv(dest/'global_summary.csv',index=False)
    same_G10=[p['name'] for p in specs if p['G']==10]
    if len(same_G10)>1:
        initial=summary[(summary.policy.isin(same_G10))&(summary['T']==cfg['T'])].pivot(index='environment',columns='policy',values='wrong_after_warmup')
        assert np.all(initial.max(axis=1)==initial.min(axis=1))
    matched={p['G']:i for i,p in enumerate(specs) if p['name']!='TS' and p['c']==selection['selected']['c'] and p['sigma_floor']==selection['selected']['sigma_floor']}
    warm_rows=[]
    for ga,gb in [(g,10) for g in cfg['screen']['G_values'] if g!=10]:
        for scope,boot in [('all',global_boot),('noisy_optimal',region_boot[:,0]),('noisy_inferior',region_boot[:,1]),('equal_variance',region_boot[:,2])]:
            d=boot[:,matched[ga]]-boot[:,matched[gb]]
            mask=np.array([scope=='all' or (scope=='noisy_optimal' and e['rho']<1) or (scope=='noisy_inferior' and e['rho']>1) or (scope=='equal_variance' and e['rho']==1) for e in cfg['environments']])
            point=float((samples[mask,:,matched[ga],-1]-samples[mask,:,matched[gb],-1]).mean())
            warm_rows.append(dict(scope=scope,G=ga,comparator_G=gb,mean_difference=point,
                                  bootstrap_ci_low=float(np.quantile(d,.025)),bootstrap_ci_high=float(np.quantile(d,.975))))
    pd.DataFrame(warm_rows).to_csv(dest/'matched_G_comparisons.csv',index=False)
    atomic_json(dest/'global_bootstrap_info.json',dict(draws=B,seed=cfg['inference']['bootstrap_seed'],scheme='Paired policy indices within each independent environment, stratified equal weight over all 81 cells.'))
    return summary,comp,primary,samples,global_summary


def plots(cfg,out,summary,comp,table,samples,global_summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    out=Path(out);dest=out/'analysis';figures=dest/'figures';figures.mkdir(exist_ok=True)
    selection=json.loads((out/'selection.json').read_text());best=selection['selected'];specs=selection['evaluation_specs']
    gaps=cfg['grid']['gaps'];ratios=cfg['grid']['variance_ratios'];plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name,vector=False):
        fig.savefig(figures/(name+'.png'),dpi=165,bbox_inches='tight')
        if vector:fig.savefig(figures/(name+'.svg'),bbox_inches='tight')
        plt.close(fig)
    def matrix(frame,key):
        return np.array([[frame[np.isclose(frame.rho,r)&np.isclose(frame.gap,g)][key].iloc[0] for g in gaps] for r in ratios])
    for relative in [True,False]:
        keys=['mean_percent_difference','median_percent_difference'] if relative else ['mean_difference','marginal_median_difference']
        limit=100 if relative else max(abs(table[keys].to_numpy().ravel()))
        fig,axes=plt.subplots(1,2,figsize=(13,6.8),layout='constrained')
        for metric,ax,key in zip(['Mean','Median'],axes,keys):
            m=matrix(table,key);im=ax.imshow(m,cmap='RdBu_r',vmin=-limit,vmax=limit,origin='lower',aspect='auto')
            ax.set_xticks(range(9),[f'{g:g}' for g in gaps]);ax.set_yticks(range(9),[f'{r:.3g}' for r in ratios]);ax.set_xlabel('Mean gap Δ');ax.set_ylabel('Variance ratio ρ = σ₂²/σ₁²')
            ax.set_title(metric+' cumulative pseudo-regret',fontweight='bold');ax.axhline(4.5,color='#333',lw=1.2)
            for i,r in enumerate(ratios):
                for j,g in enumerate(gaps):
                    cell=table[np.isclose(table.rho,r)&np.isclose(table.gap,g)].iloc[0];v=m[i,j]
                    mark='*' if metric=='Mean' and cell.p_holm<.05 else ''
                    label=f'{v:+.0f}%' if relative else f'{v:+.1f}'
                    ax.text(j,i,label+mark,ha='center',va='center',fontsize=8,color='white' if abs(v)>.55*limit else '#172331')
                    if cell.MPB_binding_over70 and not table.MPB_binding_over70.all():ax.add_patch(Rectangle((j-.46,i-.46),.92,.92,fill=False,edgecolor='#f5a623',lw=1.1))
        fig.colorbar(im,ax=axes,shrink=.72,label=('100 × (MPB − TS) / TS (%)' if relative else 'MPB − TS pseudo-regret'),extend='max' if relative else 'neither')
        fig.suptitle(f'Original NIG MPB versus Thompson Sampling · 9×9 fixed optimal-arm variance\n'
                     f'N=2 · G={best["G"]}/arm · c={best["c"]:g} · σ_floor={best["sigma_floor"]:g} · T={cfg["T"]:,} · R={cfg["evaluation"]["replications"]:,} paired',fontsize=13)
        binding_note='Orange outlines: floor binding >70%; floor is fixed at .625 and Z variation is audited.'
        fig.supxlabel('Blue: lower MPB regret. * Holm-adjusted paired mean p<.05 across 81 environments; median signs descriptive.\n'
                      +binding_note+' Both policies share NIG(0,1,3,2); TS has no forced warm-up.\n'
                      +('Colors saturate at ±100%; printed values are uncapped.' if relative else 'Common linear absolute-regret color scale.'),fontsize=8)
        save(fig,'mean_median_'+('percent' if relative else 'absolute'),True)
    names=[];curves=pd.read_csv(dest/'curves.csv');chosen=best['name'];ref=selection['reference']['name']
    cases=[table[np.isclose(table.gap,.35)&np.isclose(table.rho,9)].iloc[0],table[np.isclose(table.gap,.1)&np.isclose(table.rho,1/9)].iloc[0]]
    plot_specs=[('regret_trajectories',['mean_regret'],'Cumulative pseudo-regret'),('paired_trajectories',['mean_difference_vs_TS'],'MPB − TS regret'),
                ('optimal_actions',['next_optimal_probability'],'Probability of selecting optimal arm'),('arm_pulls',['optimal_pulls','inferior_pulls'],'Cumulative pulls'),
                ('posterior_means',['optimal_mean','inferior_mean'],'Posterior mean'),('posterior_uncertainty',['optimal_uncertainty','inferior_uncertainty'],'Posterior SD of arm mean'),
                ('leader_accuracy',['leader_accuracy'],'Posterior leader accuracy'),('adaptive_gamma',['optimal_gamma','inferior_gamma'],'Adaptive gamma'),
                ('exploration_bonus',['optimal_bonus','inferior_bonus'],'MPB exploration bonus'),
                ('adaptive_scale',['Z'],'Shared real-leader scale Z(k)')]
    for name,keys,ylabel in plot_specs:
        fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
        for ax,case in zip(axes,cases):
            policies=[chosen,'TS']
            if name in ['adaptive_gamma','exploration_bonus','paired_trajectories','adaptive_scale']:policies=[chosen]
            for label,color in zip(policies,['#2166ac','#b25d26']):
                s=curves[(curves.environment==case.environment)&(curves.policy==label)].sort_values('t')
                for j,key in enumerate(keys):
                    ax.plot(s.t,s[key],color=color,ls='-' if j==0 else '--',label=('MPB' if label==chosen else 'TS')+(' · optimal' if len(keys)>1 and j==0 else ' · inferior' if len(keys)>1 else ''))
                if name in ['regret_trajectories','paired_trajectories']:
                    prefix='regret' if name=='regret_trajectories' else 'difference';ax.fill_between(s.t,s[prefix+'_ci_low'],s[prefix+'_ci_high'],color=color,alpha=.2)
            if name=='posterior_means':ax.axhline(case.gap/2,color='gray',lw=.8);ax.axhline(-case.gap/2,color='gray',lw=.8,ls='--')
            if name=='paired_trajectories':ax.axhline(0,color='gray',lw=.8)
            ax.set_title(f'Δ={case.gap:g}, ρ={case.rho:.3g}');ax.set_xlabel('Completed observations');ax.set_ylabel(ylabel);ax.legend(fontsize=8)
        save(fig,name);names.append(name)
    policies=[p['name'] for p in specs];pi=policies.index(chosen);ti=policies.index('TS');ids=cfg['evaluation_ids']
    for name in ['regret_ecdf','paired_distribution']:
        fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
        for ax,case in zip(axes,cases):
            e=ids.index(case.environment);x=samples[e,:,pi,-1];y=samples[e,:,ti,-1]
            if name=='regret_ecdf':
                for label,v in [('MPB',x),('TS',y)]:ax.step(np.sort(v),np.arange(1,len(v)+1)/len(v),label=label)
                ax.legend();ax.set_xlabel('Final pseudo-regret');ax.set_ylabel('ECDF')
            else:ax.hist(x-y,bins=40,color='#5b7fa0');ax.axvline(0,color='black',lw=1);ax.set_xlabel('MPB − TS pseudo-regret');ax.set_ylabel('Replications')
            ax.set_title(f'Δ={case.gap:g}, ρ={case.rho:.3g}')
        save(fig,name);names.append(name)
    matched=global_summary[(global_summary.c==best['c'])&(global_summary.sigma_floor==best['sigma_floor'])&(global_summary.name!='TS')].sort_values('G')
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    axes[0].errorbar(matched.G,matched.mean_regret,yerr=[matched.mean_regret-matched.mean_ci_low,matched.mean_ci_high-matched.mean_regret],fmt='o-',capsize=4)
    axes[0].set_ylabel('Equal-cell mean pseudo-regret (95% CI)')
    axes[1].plot(matched.G,100*matched.late_failure_probability,'o-');axes[1].set_ylabel('Late failure probability (%)')
    axes[2].plot(matched.G,1e3*matched.mean_native_seconds,'o-');axes[2].set_ylabel('Recorded native episode time (ms)')
    for ax in axes:ax.set_xlabel('Warm-up observations per arm G');ax.set_xticks(cfg['screen']['G_values'])
    fig.suptitle(f'Independent matched initialization comparison · c={best["c"]:g}, floor={best["sigma_floor"]:g}')
    save(fig,'initialization_and_cost');names.append('initialization_and_cost')
    fig,ax=plt.subplots(figsize=(7,5),layout='constrained');m=matrix(table,'MPB_floor_binding');im=ax.imshow(100*m,origin='lower',cmap='YlOrBr',vmin=0,vmax=100,aspect='auto')
    for i in range(9):
        for j in range(9):ax.text(j,i,f'{100*m[i,j]:.0f}%',ha='center',va='center',fontsize=8)
    ax.set_xticks(range(9),[f'{g:g}' for g in gaps]);ax.set_yticks(range(9),[f'{r:.3g}' for r in ratios]);ax.set_xlabel('Mean gap Δ');ax.set_ylabel('Variance ratio ρ');ax.set_title('Exact mean post-warm-up floor binding · selected policy')
    fig.colorbar(im,ax=ax,label='% of post-warm-up decisions');save(fig,'floor_binding');names.append('floor_binding')
    screen=pd.read_csv(out/'screen/ranking.csv');cs=cfg['screen']['c_values'];floors=cfg['screen']['floors']
    fig,axes=plt.subplots(1,len(cfg['screen']['G_values']),figsize=(15,3.8),layout='constrained');vmin=screen.mean_regret.min();vmax=screen.mean_regret.max()
    for ax,G in zip(axes,cfg['screen']['G_values']):
        s=screen[screen.G==G]
        m=np.array([[s[np.isclose(s.c,c)&np.isclose(s.sigma_floor,f)].mean_regret.iloc[0] for c in cs] for f in floors])
        im=ax.imshow(m,origin='lower',aspect='auto',cmap='viridis_r',vmin=vmin,vmax=vmax)
        ax.set_xticks(range(len(cs)),[f'{c:g}' for c in cs],rotation=45);ax.set_yticks(range(len(floors)),[f'{f:g}' for f in floors]);ax.set_xlabel('c');ax.set_ylabel('sigma_floor');ax.set_title(f'G={G} per arm')
        for i in range(len(floors)):
            for j in range(len(cs)):ax.text(j,i,f'{m[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if m[i,j]>.6*vmax else 'black')
        ax.add_patch(Rectangle((cs.index(1.25)-.47,floors.index(.625)-.47),.94,.94,fill=False,edgecolor='#f39b21',lw=2))
    fig.colorbar(im,ax=axes,label='Equal-cell mean final pseudo-regret');fig.suptitle(f'Exploratory R={cfg["screen"]["replications"]} parameter screen · all 81 environments\nFloor fixed at .625; all 15 candidates retained for independent refinement')
    save(fig,'tuning_surface');names.insert(0,'tuning_surface')
    return names


def extreme_examples(cfg,out,samples):
    import matplotlib.pyplot as plt
    out=Path(out);dest=out/'analysis';selection=json.loads((out/'selection.json').read_text());specs=selection['evaluation_specs'];best=selection['selected']
    p=specs.index(best);ts=len(specs)-1;d=samples[:,:,p,-1]-samples[:,:,ts,-1];cases=[];rows=[]
    for name,flat in [('largest_advantage',np.argmin(d)),('largest_disadvantage',np.argmax(d))]:
        e,rep=np.unravel_index(flat,d.shape);env=cfg['environments'][e];raw=out/'evaluation/raw'/env['id']/f'{rep//8*8:04d}.npz.zst'
        with open_raw(raw) as z:a=unpack_arrays(z)
        r=a['replication_ids'].tolist().index(rep);cp=a['observations'];fig,axes=plt.subplots(3,1,figsize=(10,8),layout='constrained',sharex=True)
        for q,label,color in [(p,'MPB','#2166ac'),(ts,'TS','#b25d26')]:
            actions=np.unpackbits(a[f'p{q}_action_bits'][r],count=cfg['T'],bitorder='little');state=a[f'p{q}_states'][r]
            axes[0].plot(np.arange(1,cfg['T']+1),env['gap']*actions.cumsum(),label=label,color=color)
            for arm in range(2):axes[1].plot(cp,state[:,0,arm],label=label+(' · optimal' if arm==0 else ' · inferior'),color=color,ls='-' if arm==0 else '--')
            if q==p:
                C=a[f'p{q}_coefficient'][r]
                for arm in range(2):axes[2].plot(cp,C/np.sqrt(state[:,1,arm]),label='Optimal bonus' if arm==0 else 'Inferior bonus')
            for j,t in enumerate(cp):
                row=dict(kind=name,environment=env['id'],replication=int(rep),policy=label,t=int(t),regret=float(env['gap']*a[f'p{q}_counts'][r,j,1]),
                         optimal_mean=float(state[j,0,0]),inferior_mean=float(state[j,0,1]),next_action=int(actions[t]) if t<cfg['T'] else None)
                if q==p:row.update(Z=float(a[f'p{q}_Z'][r,j]),coefficient=float(a[f'p{q}_coefficient'][r,j]),
                                   first_allocation_optimal=float(a[f'p{q}_q'][r,j,0,0]),second_allocation_optimal=float(a[f'p{q}_q'][r,j,1,0]))
                rows.append(row)
        for ax,ylabel in zip(axes,['Cumulative pseudo-regret','Posterior means','MPB bonus']):ax.set_ylabel(ylabel);ax.legend(fontsize=8)
        axes[-1].set_xlabel('Completed observations');fig.suptitle(f'{name.replace("_"," ").capitalize()} · Δ={env["gap"]:g}, ρ={env["rho"]:.3g}\nPost hoc global paired extreme; illustrative, not a prevalence estimate')
        fig.savefig(dest/'figures'/(name+'.png'),dpi=150);plt.close(fig)
        cases.append(dict(kind=name,environment=env['id'],replication=int(rep),gap=env['gap'],rho=env['rho'],
                          MPB_regret=float(samples[e,rep,p,-1]),TS_regret=float(samples[e,rep,ts,-1]),difference=float(d[e,rep])))
    pd.DataFrame(rows).to_csv(dest/'extreme_episode_checkpoints.csv',index=False);atomic_json(dest/'extreme_episodes.json',cases);return cases


def written_report(cfg,out,summary,comp,table,samples,global_summary,names,extremes):
    import nbformat as nb
    out=Path(out);dest=out/'analysis';selection=json.loads((out/'selection.json').read_text());best=selection['selected']
    gs=global_summary.set_index('name');selected=gs.loc[best['name']];reference=gs.loc[selection['reference']['name']];ts=gs.loc['TS']
    G_comp=pd.read_csv(dest/'matched_G_comparisons.csv');regions=[]
    for label,mask in [('all',np.ones(len(table),bool)),('noisy optimal',table.rho<1),('equal variance',np.isclose(table.rho,1)),('noisy inferior',table.rho>1),('noisy inferior, gap >= .2',(table.rho>1)&(table.gap>=.2))]:
        s=table[mask];regions.append(dict(region=label,cells=len(s),lower_mean_cells=int((s.mean_difference<0).sum()),lower_median_cells=int((s.marginal_median_difference<0).sum()),
                                        significant_lower_mean_cells=int(((s.mean_difference<0)&(s.p_holm<.05)).sum()),
                                        MPB_mean=float(s.MPB_mean_regret.mean()),TS_mean=float(s.TS_mean_regret.mean()),reference_mean=float(s.reference_mean_regret.mean()),
                                        binding_over70_cells=int(s.MPB_binding_over70.sum())))
    region=pd.DataFrame(regions);region.to_csv(dest/'region_summary.csv',index=False)
    warm=G_comp[(G_comp.scope=='all')&(G_comp.G==20)&(G_comp.comparator_G==10)].iloc[0]
    selected_binding=summary[(summary.policy==best['name'])&(summary['T']==cfg['T'])].floor_binding
    theory=pd.DataFrame([dict(gap=gap,rho=rho,G=G,wrong_posterior_leader_probability=float(stats.norm.cdf(-gap*np.sqrt(G/(1+rho)))),
                              compulsory_warmup_regret=G*gap,extra_regret_vs_G10=(G-10)*gap)
                         for gap in cfg['grid']['gaps'] for rho in cfg['grid']['variance_ratios'] for G in cfg['screen']['G_values']])
    theory.to_csv(dest/'initialization_theory.csv',index=False)
    boundaries=', '.join(k for k,v in selection['boundary'].items() if v) or 'none'
    paragraphs=[
        f'The original leader-scale NIG MPB was calibrated on all 81 fixed-optimal-variance environments, then evaluated on {cfg["evaluation"]["replications"]:,} new paired draws per environment. '
        f'The frozen calibration choice is G={best["G"]} observations per arm, c={best["c"]:g}, sigma_floor={best["sigma_floor"]:g}, with N=2 and T={cfg["T"]:,}. '
        'The historical G10/c1.25/floor0.625 choice is retained as a matched reference. No settings were changed after the final outcomes.',
        'The user selected theta=(Delta/2,-Delta/2) and variances=(1,rho) after inspecting historical construction comparisons. Conclusions are conditional on this selected domain. '
        'The optimal-arm variance is one; rho>1 means the inferior arm is noisier, and rho<1 means the optimal arm is relatively noisier. '
        'The preceding nine gaps and nine ratios are retained. Both policies receive the same symmetric NIG(mu0=0,kappa0=1,alpha0=3,beta0=2) prior; no true variance ordering or prior tuning is supplied.',
        'The MPB formulation is unchanged: a(k) is the real posterior-mean leader, Z(k)=max(sigma_floor,sigma_hat_a(k)), and this numerical Z(k) stays fixed throughout each fully relaxed N2 solve. '
        'The adaptive bonus remains c Z(k) sqrt(log(k+1))/sqrt(kappa_i(predicted state)); predicted rewards, solver, clock and largest-first-allocation execution/tie rule are unchanged. '
        'G changes initialization only. Every warm-up observation counts in T and pseudo-regret. TS has no forced warm-up.',
        f'The prespecified screen compared {len(cfg["screen"]["candidates"])} settings at R={cfg["screen"]["replications"]}; '
        f'all 15 c/G settings were retained and refined using R={cfg["refine"]["replications"]} independent draws on every environment, with floor fixed at .625. '
        'Selection minimized equal-cell mean final pseudo-regret. Median improvements and blue-cell counts were not the objective. '
        f'The chosen setting lies on these tested boundaries: {boundaries}. This is a prespecified grid minimum, not proof of a continuous optimum.',
        f'In independent evaluation, equal-cell mean regret is {selected.mean_regret:.2f} for the selected MPB, {reference.mean_regret:.2f} for the historical reference and {ts.mean_regret:.2f} for TS. '
        f'Selected minus reference is {selected.mean_difference_vs_reference:+.2f}, with stratified paired bootstrap 95% interval '
        f'[{selected.reference_ci_low:.2f},{selected.reference_ci_high:.2f}]. Selected minus TS is {selected.mean_difference_vs_TS:+.2f} '
        f'[{selected.difference_ci_low:.2f},{selected.difference_ci_high:.2f}]. These averages weight this stated domain equally, not an arbitrary population of bandit problems.',
        f'MPB has lower sample mean regret than TS in {int(selected.lower_mean_cells)}/81 cells, and lower marginal medians in {int(selected.lower_median_cells)}/81. '
        f'{int(selected.significant_lower_mean_cells)} mean comparisons favor MPB after Holm correction across the 81 primary paired tests. '
        'All cell effects, intervals, quantiles, expected shortfall, paired win probabilities, allocations and computational cost remain available in the saved tables.',
        f'At the selected c/floor, changing G from 10 to 20 changes equal-cell mean regret by {warm.mean_difference:+.2f} '
        f'(independent paired bootstrap 95% interval [{warm.bootstrap_ci_low:.2f},{warm.bootstrap_ci_high:.2f}]). '
        'The matched G table also separates noisy-optimal, equal-variance and noisy-inferior regions. '
        'A longer warm-up spends extra pulls on the inferior arm, but can reduce the chance that the planning policy starts from a badly misleading mean. '
        'G=10 is therefore an initialization setting to assess empirically, not an automatically optimal convention. Final G comparisons do not trigger reselection.',
        'For this symmetric common prior, posterior-mean ordering after G observations per arm equals empirical-mean ordering. '
        'Since sigma1^2+sigma2^2=1+rho, the exact initial wrong-leader probability is Phi(-Delta sqrt(G/(1+rho))). '
        'At a fixed gap and G, this probability increases with rho. '
        'Compulsory warm-up pseudo-regret is exactly G Delta. Ratio-dependent recovery after those initial errors still matters, '
        'so an initialization-error calculation alone does not rank full-horizon policies. Both the probability of initially choosing the wrong leader and subsequent exploration/recovery can vary across rho.',
        f'The user explicitly allowed binding above 70% for this campaign. The selected floor exceeds that diagnostic threshold in {int(selected.binding_over70_cells)}/81 environments; '
        f'the largest environment mean binding is {100*selected.max_floor_binding:.2f}%. The figure flags this globally when every cell exceeds the threshold; otherwise affected cells receive orange outlines. '
        f'Across environments, the mean binding is {100*selected_binding.mean():.2f}% and the minimum is {100*selected_binding.min():.2f}%. '
        'When the floor binds, the shared numerical scale is the floor and the effective bonus multiplier is c times sigma_floor. '
        'The floor is fixed at .625 for every candidate; high floors and constant-scale variants were excluded. '
        'If it binds nearly always in a cell, that cell must not be interpreted as evidence for active variance adaptation. '
        'Checkpoint scale variation and binding with correct/wrong leaders are retained in scale_diagnostics.csv. No floor was raised after observing results.',
        'Mechanism diagnostics show selection probabilities, pull counts, posterior means/uncertainty, leader accuracy, gamma and bonus at saved checkpoints. '
        'The two fixed mechanism environments have gap=.35/rho=9 and gap=.1/rho=1/9. The full per-environment summaries retain all failures. '
        'Both global paired extremes are inspected as post hoc illustrations; their magnitudes are not estimates of failure prevalence. '
        'Recorded native runtime is measured under the campaign workload, rather than a fresh isolated hardware benchmark.',
        'The mean and median heatmaps refer to one variance construction and exactly the same frozen policy. '
        'The percentage figure makes relative effects readable; its color saturation at +/-100% is labelled and printed cell values remain uncapped. '
        'The companion figure uses absolute regret differences with one common linear scale. No environments are deleted.',
        'Use the independent evaluation to describe the selected setting, including unfavorable cells and the G tradeoff. '
        'A boundary selection or an uncertain comparison motivates a separately specified follow-up rather than silent grid expansion or retuning on these final outcomes. '
        'The priors and mathematical formulation remain fixed. No Nash metrics or new planning-depth experiment are included.'
    ]
    info=dict(status='complete',selected=best,reference=selection['reference'],grid=cfg['grid'],T=cfg['T'],N=2,
              prior=cfg['prior'],initialization=cfg['initialization'],randomness=cfg['randomness'],
              regions=regions,interpretation=paragraphs,extremes=extremes,boundary=selection['boundary'],
              source_sha256=digest(Path(__file__)),formulation_changes=0,authorization=cfg['floor_constraint']['user_override'])
    atomic_json(dest/'interpretation.json',info);(dest/'interpretation.txt').write_text('\n\n'.join(paragraphs)+'\n')
    html=['<!doctype html><meta charset="utf-8"><title>NIG 9x9 retuning: original MPB</title>',
          '<style>body{font:16px system-ui;max-width:1250px;margin:36px auto;padding:0 24px;line-height:1.55;color:#1d2933}img{max-width:100%}table{display:block;overflow:auto;border-collapse:collapse;font-size:12px}td,th{padding:6px;border-bottom:1px solid #ddd}p{max-width:1080px}</style>',
          '<h1>Original NIG MPB: fixed-optimal 9×9 c/G calibration</h1>',
          '<p>'+escape(paragraphs[0])+'</p>','<img src="figures/mean_median_percent.png">',
          '<p><a href="map_cells.csv">All 81 map cells</a> · <a href="figures/mean_median_percent.svg">Vector figure</a> · '
          '<a href="figures/mean_median_absolute.png">Companion maps in absolute regret units</a> · '
          '<a href="NIG_9x9_retuned_review.ipynb">Notebook</a></p>']
    html += ['<p>'+escape(p)+'</p>' for p in paragraphs[1:]]
    html += ['<h2>Independent evaluation summary</h2>',global_summary.round(4).to_html(index=False),
             '<h2>Full domain and variance regions</h2>',region.round(4).to_html(index=False),
             '<h2>Matched initialization comparisons</h2>',G_comp.round(4).to_html(index=False),
             '<h2>Exact warm-up error probability and compulsory cost</h2>',theory.round(4).to_html(index=False),
             '<h2>Mechanism, distributions and computational cost</h2>']
    html += ['<img src="figures/'+n+'.png">' for n in names]
    html += ['<h2>Post hoc extreme replications</h2>']
    for case in extremes:html += ['<p>'+escape(json.dumps(case))+'</p>','<img src="figures/'+case['kind']+'.png">']
    html += ['<h2>Standard final tables and reproducibility</h2><p><a href="summary.csv">Every environment and algorithm summary</a> · '
             '<a href="paired_comparisons.csv">Paired effects, intervals and win probabilities</a> · <a href="seed_level.csv.gz">All seed-level outcomes</a> · '
             '<a href="scale_diagnostics.csv">Scale variation and checkpoint recovery diagnostics</a> · '
             '<a href="../screen/ranking.csv">Screen ranking</a> · <a href="../refine/ranking.csv">Independent refinement ranking</a> · <a href="../protocol.json">Frozen protocol</a></p>',
             '<pre>'+escape(json.dumps(info,indent=2))+'</pre>']
    (dest/'report.html').write_text('\n'.join(html))
    setup=f'from pathlib import Path\nimport json,pandas as pd\nfrom IPython.display import display,Image\nOUT=Path({str(out)!r})\nA=OUT/"analysis"\ninfo=json.loads((A/"interpretation.json").read_text())\ndisplay(json.loads((OUT/"protocol.json").read_text()))'
    cells=[nb.v4.new_markdown_cell('# Original NIG MPB: 9×9 retuning\n\n'+paragraphs[0]),nb.v4.new_code_cell(setup),
           nb.v4.new_markdown_cell('## Setup, fixed formulation and calibration\n\n'+'\n\n'.join(paragraphs[1:4])),
           nb.v4.new_code_cell('display(pd.read_csv(OUT/"screen/ranking.csv"))\ndisplay(pd.read_csv(OUT/"refine/ranking.csv"))'),
           nb.v4.new_markdown_cell('## Independent performance and paired inference\n\n'+'\n\n'.join(paragraphs[4:6])),
           nb.v4.new_code_cell('display(Image(filename=str(A/"figures/mean_median_percent.png")))\ndisplay(pd.read_csv(A/"region_summary.csv"))\ndisplay(pd.read_csv(A/"paired_comparisons.csv"))'),
           nb.v4.new_markdown_cell('## Initialization and binding\n\n'+'\n\n'.join(paragraphs[6:9])),
           nb.v4.new_code_cell('display(pd.read_csv(A/"matched_G_comparisons.csv"))\ndisplay(pd.read_csv(A/"initialization_theory.csv"))\ndisplay(Image(filename=str(A/"figures/initialization_and_cost.png")))\ndisplay(Image(filename=str(A/"figures/floor_binding.png")))'),
           nb.v4.new_markdown_cell('## Action, belief, mechanism and failure diagnostics\n\n'+paragraphs[9]),
           nb.v4.new_code_cell('for name in '+repr(names[:-2])+':\n    display(Image(filename=str(A/"figures"/(name+".png"))))\nfor name in ["largest_advantage","largest_disadvantage"]:\n    display(Image(filename=str(A/"figures"/(name+".png"))))\ndisplay(pd.read_csv(A/"extreme_episode_checkpoints.csv"))'),
           nb.v4.new_markdown_cell('## Standard final summary and computational cost\n\nEach environment has means/CIs, medians, SD, six quantiles, ES90, paired effects/win probabilities, optimal pulls, final action probability, posterior accuracy/uncertainty, floor counters and recorded runtime. N is fixed; current scope excludes Nash regret.'),
           nb.v4.new_code_cell('display(pd.read_csv(A/"global_summary.csv"))\ndisplay(pd.read_csv(A/"summary.csv"))\ndisplay(pd.read_csv(A/"scale_diagnostics.csv"))'),
           nb.v4.new_markdown_cell('## Interpretation and next experiment\n\n'+'\n\n'.join(paragraphs[10:]))]
    notebook=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    nb.write(notebook,dest/'NIG_9x9_retuned_review.ipynb');return info


def report(out=DEFAULT,workers=6):
    out=Path(out);cfg=verify_frozen(out);dest=out/'analysis';dest.mkdir(exist_ok=True)
    assert json.loads((out/'evaluation/progress.json').read_text())['status']=='complete'
    records=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for i,f in enumerate(as_completed([pool.submit(summarize,(cfg,str(out),eid)) for eid in cfg['evaluation_ids']]),1):
            records.append(f.result());atomic_json(dest/'progress.json',dict(status='running',completed=i,total=len(cfg['environments'])))
    summary,comp,table,samples,global_summary=aggregate(cfg,out)
    names=plots(cfg,out,summary,comp,table,samples,global_summary);extremes=extreme_examples(cfg,out,samples)
    info=written_report(cfg,out,summary,comp,table,samples,global_summary,names,extremes)
    shutil.copy2(Path(__file__),dest/'analysis_source.py')
    atomic_json(dest/'completion.json',dict(status='report_generated',all_raw_hashes_verified=True,all_replication_ids_verified=True,
                                           environments=len(records),replications=cfg['evaluation']['replications'],
                                           solver_fallbacks=sum(r['solver_fallbacks'] for r in records),source_sha256=digest(Path(__file__))))
    atomic_json(dest/'progress.json',dict(status='complete',completed=len(records),total=len(records)))
    return dict(selected=info['selected'],report=str(dest/'report.html'))
