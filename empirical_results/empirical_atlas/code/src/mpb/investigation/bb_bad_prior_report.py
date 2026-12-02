"""Saved-output analysis and figures for the paired BB bad-prior pilot."""
from pathlib import Path
import json
import os
import shutil
import numpy as np
import pandas as pd
from scipy import stats
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[3]/'.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from mpb.investigation.bb_bad_prior_pilot import ROOT,DEFAULT,PATTERNS,LABELS,condition_config
from mpb.investigation.bb_uniform_comparison import POLICIES,load_raw,verify,seeds_for
from mpb.investigation.bb_paper_study import digest,fingerprint,atomic_json
from mpb.investigation.bb_uniform_comparison_presentation import html_document,table

NAMES=['Bound-selected MPB','Calibrated MPB','Thompson Sampling']
COLORS=['#1765a6','#18856b','#d15b23']
CONTRASTS=[(0,1,'bound_minus_calibrated'),(0,2,'bound_minus_TS'),(1,2,'calibrated_minus_TS')]


def interval(y):
    y=np.asarray(y,float)
    mean=y.mean(axis=0);half=stats.t.ppf(.975,len(y)-1)*y.std(axis=0,ddof=1)/np.sqrt(len(y))
    return mean,mean-half,mean+half


def wilson(events,n):
    z=stats.norm.ppf(.975);p=events/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0.,mid-half),min(1.,mid+half)


def metrics(a,e,T,window):
    obs=a['observations'];n=a['counts'];s=a['successes'];alpha=a['state_alpha'];beta=a['state_beta']
    total=alpha+beta;mu=alpha/total;sd=np.sqrt(mu*(1-mu)/(total+1))
    perm=a['permutation'];leader=perm[mu[:,:,perm].argmax(axis=-1)]
    regret=n[:,:,1]*(e['theta'][0]-e['theta'][1]);correct=(leader==0).astype(float)
    selection=np.diff(n[:,:,0],axis=1,prepend=np.zeros_like(n[:,:1,0]))/np.r_[1,np.diff(obs)][None,:]
    valid=(obs>=20)&(obs<T);bonus=np.full((2,len(obs),2),np.nan)
    bonus[:,valid]=a['coefficient'][:,valid,None]/np.sqrt(total[:2,valid]+1)
    gamma=bonus/sd[:2]
    stage=mu[:2]+bonus
    planning=np.full_like(stage,np.nan)
    q=a['q'][:,valid];rho=s[:2,valid]/n[:2,valid]
    derivative=(rho*total[:2,valid]-alpha[:2,valid])/(total[:2,valid]+q[:,:,0])**2
    derivative-=a['coefficient'][:,valid,None]/(2*(total[:2,valid]+q[:,:,0]+1)**1.5)
    planning[:,valid]=stage[:,valid]+q[:,:,1]*derivative
    late_index=int(np.flatnonzero(obs==T-window)[0]);at20=int(np.flatnonzero(obs==20)[0])
    late=(n[:,-1,0]-n[:,late_index,0])/window
    ever=np.maximum.accumulate(correct[:,at20:],axis=1)
    first=[]
    for p in range(3):
        hits=obs[at20:][correct[p,at20:]>0]
        first.append(int(hits[0]) if len(hits) else T+1)
    curves=dict(regret=regret,correct=correct,optimal_selection=selection,mean=mu,std=sd,
        inferior_pulls=n[:,:,1],gap_mse=(mu[:,:,0]-mu[:,:,1]-(e['theta'][0]-e['theta'][1]))**2,
        bonus=bonus,gamma=gamma,stage_advantage=stage[:,:,1]-stage[:,:,0],
        planning_advantage=planning[:,:,1]-planning[:,:,0],q0_optimal=a['q'][:,:,:,0][:,:,0])
    endpoint=dict(final_regret=regret[:,-1],late_optimal_fraction=late,late_failure=(late<=.1).astype(float),
        final_correct=correct[:,-1],wrong_at_20=1-correct[:,at20],first_correct=np.array(first),
        ever_correct=ever[:,-1],final_optimal_fraction=n[:,-1,0]/T,
        final_gap_mse=curves['gap_mse'][:,-1],simulation_seconds=a['simulation_seconds'],decision_seconds=a['decision_seconds'])
    return curves,endpoint


def analyze(out=DEFAULT):
    cfg=verify(ROOT,out);R=cfg['replications'];T=cfg['T'];E=len(cfg['environments'])
    assert json.loads((out/'evaluation/progress.json').read_text())['status']=='complete'
    dest=out/'analysis';dest.mkdir(exist_ok=True)
    summaries=[];pairs=[];seeds=[];curves_saved={};endpoints={};receipt_hashes=[]
    bank_hashes={};bootstrap=[]
    rng=np.random.default_rng(cfg['inference']['bootstrap_seed'])
    weights=rng.multinomial(R,np.ones(R)/R,size=cfg['inference']['bootstrap_draws'])
    for ei,e in enumerate(cfg['environments']):
        arrays={};ep={};condition_hash=fingerprint(condition_config(cfg,e))
        for r in range(R):
            path=out/'evaluation/raw'/e['id']/f'{r:04d}.npz';receipt=json.loads(path.with_suffix('.json').read_text())
            assert receipt['raw_sha256']==digest(path) and receipt['protocol_sha256']==condition_hash
            assert receipt['source_sha256']==cfg['source_sha256'] and receipt['library_sha256']==cfg['library_sha256']
            assert receipt['seeds']==seeds_for(cfg,'evaluation',e,r)
            assert all(x['verified'] for x in receipt['replay']) and receipt['lossless_roundtrip_verified']
            if r in bank_hashes:assert bank_hashes[r]==receipt['bank_sha256']
            bank_hashes[r]=receipt['bank_sha256']
            receipt_hashes.append(digest(path.with_suffix('.json')))
            a=load_raw(path,e,T,True);obs=a['observations'];cv,ends=metrics(a,e,T,cfg['diagnostics']['late_window'])
            np.testing.assert_allclose(ends['final_regret'],receipt['final_regret'],rtol=1e-12)
            np.testing.assert_array_equal(a['actions'][0,:20],a['actions'][1,:20])
            assert a['decision_calls'].tolist()==[T-20,T-20,T]
            for p in range(3):
                np.testing.assert_allclose(ends['late_optimal_fraction'][p],(a['actions'][p,-2000:]==0).mean(),atol=1e-12)
                np.testing.assert_allclose(ends['final_regret'][p],(a['actions'][p]==1).sum()*(e['theta'][0]-e['theta'][1]),atol=1e-9)
                seeds.append(dict(environment=e['id'],pattern=e['pattern'],strength=e['strength'],replication=r,policy=POLICIES[p],
                    **{key:float(value[p]) for key,value in ends.items()}))
            for key,value in cv.items():arrays.setdefault(key,[]).append(value)
            for key,value in ends.items():ep.setdefault(key,[]).append(value)
        for key,values in arrays.items():
            values=np.asarray(values)
            for part,value in zip(['mean','low','high'],interval(values)):
                curves_saved.setdefault(key+'_'+part,[]).append(value)
        ep={key:np.asarray(value) for key,value in ep.items()}
        for key,values in ep.items():endpoints.setdefault(key,[]).append(values)
        for pi,policy in enumerate(POLICIES):
            y=ep['final_regret'][:,pi];mean,lo,hi=interval(y)
            failures=int(ep['late_failure'][:,pi].sum());flo,fhi=wilson(failures,R)
            row=dict(environment=e['id'],pattern=e['pattern'],strength=e['strength'],policy=policy,n=R,
                mean=mean,ci_low=lo,ci_high=hi,std=y.std(ddof=1),maximum=y.max(),
                failures=failures,failure_rate=failures/R,failure_low=flo,failure_high=fhi,
                final_identification=ep['final_correct'][:,pi].mean(),wrong_at_20=ep['wrong_at_20'][:,pi].mean(),
                late_optimal_fraction=ep['late_optimal_fraction'][:,pi].mean(),
                final_optimal_fraction=ep['final_optimal_fraction'][:,pi].mean(),
                final_inferior_fraction=1-ep['final_optimal_fraction'][:,pi].mean(),
                simulation_seconds=ep['simulation_seconds'][:,pi].mean(),decision_seconds=ep['decision_seconds'][:,pi].mean())
            row.update({f'q{q}':np.quantile(y,q/100) for q in [10,25,50,75,90,95,99]})
            summaries.append(row)
        for l,r,name in CONTRASTS:
            d=ep['final_regret'][:,l]-ep['final_regret'][:,r];mean,lo,hi=interval(d)
            blo,bhi=np.quantile(weights@d/R,[.025,.975])
            events=ep['late_failure'][:,l]-ep['late_failure'][:,r];emean,elo,ehi=interval(events)
            pairs.append(dict(environment=e['id'],pattern=e['pattern'],strength=e['strength'],contrast=name,
                mean=mean,ci_low=lo,ci_high=hi,median_paired=np.median(d),win_probability=(d<0).mean(),
                standardized_effect=mean/d.std(ddof=1) if d.std(ddof=1)>0 else np.nan,
                failure_difference=emean,failure_difference_low=elo,failure_difference_high=ehi))
            bootstrap.append(dict(environment=e['id'],contrast=name,mean=mean,low=blo,high=bhi,draws=len(weights)))
    ep={key:np.asarray(value) for key,value in endpoints.items()}
    np.savez_compressed(dest/'endpoints.npz',**ep)
    np.savez_compressed(dest/'curves.npz',observations=obs,**{key:np.asarray(value) for key,value in curves_saved.items()})
    for name,rows in [('policy_summary',summaries),('paired_comparisons',pairs),('seed_level',seeds),('bootstrap_check',bootstrap)]:
        pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False)
    controls=[]
    for ei,e in enumerate(cfg['environments']):
        if e['pattern']=='correct':continue
        ci=next(i for i,x in enumerate(cfg['environments']) if x['strength']==e['strength'] and x['pattern']=='correct')
        for pi,policy in enumerate(POLICIES):
            d=ep['final_regret'][ei,:,pi]-ep['final_regret'][ci,:,pi];mean,lo,hi=interval(d)
            controls.append(dict(environment=e['id'],pattern=e['pattern'],strength=e['strength'],policy=policy,
                mean=mean,ci_low=lo,ci_high=hi))
    pd.DataFrame(controls).to_csv(dest/'wrong_minus_correct.csv',index=False)
    mixture=[]
    for strength in [2,10,100]:
        ci=next(i for i,e in enumerate(cfg['environments']) if e['strength']==strength and e['pattern']=='correct')
        wi=next(i for i,e in enumerate(cfg['environments']) if e['strength']==strength and e['pattern']=='underestimate_best')
        for other in [1,2]:
            correct=ep['final_regret'][ci,:,0]-ep['final_regret'][ci,:,other]
            wrong=ep['final_regret'][wi,:,0]-ep['final_regret'][wi,:,other]
            feasible=correct.mean()>0 and wrong.mean()<0
            threshold=correct.mean()/(correct.mean()-wrong.mean()) if feasible else np.nan
            if feasible:
                cb=weights@correct/R;wb=weights@wrong/R
                lower,upper=np.quantile(cb/(cb-wb),[.025,.975])
            else:lower=upper=np.nan
            mixture.append(dict(strength=strength,comparison='bound_minus_'+POLICIES[other],
                correct_mean_difference=correct.mean(),wrong_mean_difference=wrong.mean(),
                feasible_crossover=feasible,wrong_prior_fraction_threshold=threshold,
                bootstrap_low=lower,bootstrap_high=upper))
    pd.DataFrame(mixture).to_csv(dest/'illustrative_mixture.csv',index=False)
    atomic_json(dest/'data_validation.json',dict(status='passed',paired_replications=E*R,policy_episodes=E*R*3,
        all_raw_hashes_checked=True,all_action_regrets_and_late_allocations_checked=True,
        pairing_across_priors_verified=True,TS_decision_calls_equal_T=True,MPB_initial_observations_identical=True,
        receipts_fingerprint=fingerprint(receipt_hashes),analysis_source_sha256=digest(__file__)))
    return cfg


def save(fig,dest,name):
    (dest/'fig').mkdir(exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(dest/'fig'/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def time_axis(ax,log=False):
    if log:ax.set_xscale('symlog',linthresh=20);ax.set_xticks([0,20,100,1000,20000])
    else:ax.set_xticks([0,5000,10000,15000,20000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k' if x>=1000 else f'{x:g}'))
    ax.set_xlim(0,20000);ax.set_xlabel('Completed decisions');ax.grid(alpha=.18)


def figures(out,cfg,s,paired,controls,d,ep):
    dest=out/'analysis';envs=cfg['environments'];obs=d['observations']
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,4,figsize=(13.4,3.7),layout='constrained')
    for ax,pattern,label in zip(axes,PATTERNS,LABELS):
        for pi,policy in enumerate(POLICIES):
            z=s[(s.pattern==pattern)&(s.policy==policy)].sort_values('strength')
            ax.errorbar(z.strength,z['mean'],yerr=[z['mean']-z.ci_low,z.ci_high-z['mean']],
                color=COLORS[pi],marker='o',ms=3,capsize=3,label=NAMES[pi])
        ax.set(xscale='log',xticks=[2,10,100],xticklabels=['2','10','100'],xlabel=r'Prior strength $\alpha+\beta$',
            title=label,ylim=(-30,2050));ax.grid(alpha=.18)
    axes[0].set_ylabel('Mean cumulative pseudo-regret at T = 20,000');axes[0].legend(fontsize=7)
    save(fig,dest,'mean_regret')
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.8),layout='constrained')
    for pi,ax in enumerate(axes):
        z=s[s.policy==POLICIES[pi]].set_index('environment').loc[[e['id'] for e in envs]]
        rates=100*z.failure_rate.to_numpy().reshape(3,4);counts=z.failures.to_numpy(int).reshape(3,4)
        im=ax.imshow(rates,origin='lower',vmin=0,vmax=100,cmap='Blues',aspect='auto')
        for i in range(3):
            for j in range(4):ax.text(j,i,f'{counts[i,j]}/128',ha='center',va='center',fontsize=9,color='white' if rates[i,j]>55 else 'black')
        ax.set(xticks=range(4),xticklabels=['Correct','Best too low','Inferior too high','Both wrong'],yticks=range(3),
            yticklabels=['2','10','100'],title=NAMES[pi],ylabel='Prior strength')
        ax.tick_params(axis='x',labelrotation=25)
    fig.colorbar(im,ax=axes,shrink=.8,label='Observed late-failure rate (%)')
    save(fig,dest,'late_failures')
    for metric,filename,ylabel,log in [('regret','regret_curves','Mean cumulative pseudo-regret',False),
                                     ('correct','identification','Probability posterior leader is optimal',True)]:
        fig,axes=plt.subplots(3,4,figsize=(13.6,8),layout='constrained')
        for ei,(ax,e) in enumerate(zip(axes.ravel(),envs)):
            for pi in range(3):
                mean,lo,hi=[d[metric+'_'+part][ei,pi] for part in ['mean','low','high']]
                if metric=='correct':lo=np.maximum(lo,0);hi=np.minimum(hi,1)
                ax.plot(obs,mean,color=COLORS[pi],label=NAMES[pi]);ax.fill_between(obs,lo,hi,color=COLORS[pi],alpha=.13)
            ax.set_title(f"{LABELS[PATTERNS.index(e['pattern'])]} · strength {e['strength']}",fontsize=9)
            time_axis(ax,log)
            if metric=='regret':ax.set_ylim(-30,2050)
            else:ax.set_ylim(-.02,1.02)
            if ei%4==0:ax.set_ylabel(ylabel)
        axes[0,0].legend(fontsize=7);save(fig,dest,filename)
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.8),layout='constrained')
    for ax,pattern,label in zip(axes,PATTERNS[1:],LABELS[1:]):
        for pi,policy in enumerate(POLICIES):
            z=controls[(controls.pattern==pattern)&(controls.policy==policy)].sort_values('strength')
            ax.errorbar(z.strength,z['mean'],yerr=[z['mean']-z.ci_low,z.ci_high-z['mean']],color=COLORS[pi],marker='o',ms=3,capsize=3,label=NAMES[pi])
        ax.axhline(0,color='black',lw=.8);ax.set(xscale='log',xticks=[2,10,100],xticklabels=['2','10','100'],xlabel='Prior strength',title=label)
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Paired regret increase over correct prior');axes[0].legend(fontsize=7)
    save(fig,dest,'cost_of_wrong_prior')
    fig,axes=plt.subplots(1,4,figsize=(13.4,3.8),layout='constrained')
    for pi,pattern in enumerate(PATTERNS):
        ei=next(i for i,e in enumerate(envs) if e['pattern']==pattern and e['strength']==100);ax=axes[pi]
        for p in range(3):
            x=np.sort(ep['final_regret'][ei,:,p])
            ax.step(np.r_[0,x,2000],np.r_[0,np.arange(1,len(x)+1)/len(x),1],where='post',color=COLORS[p],label=NAMES[p])
        ax.set(title=LABELS[pi],xlabel='Final pseudo-regret',xlim=(0,2000),ylim=(0,1.02));ax.grid(alpha=.18)
    axes[0].set_ylabel('Empirical cumulative probability');axes[0].legend(fontsize=7)
    save(fig,dest,'strong_prior_distributions')
    fig,axes=plt.subplots(1,4,figsize=(13.4,3.8),layout='constrained')
    for ax,pattern,label in zip(axes,PATTERNS,LABELS):
        for ci,(_,_,name) in enumerate(CONTRASTS):
            z=paired[(paired.pattern==pattern)&(paired.contrast==name)].sort_values('strength')
            ax.errorbar(z.strength,z['mean'],yerr=[z['mean']-z.ci_low,z.ci_high-z['mean']],color=COLORS[ci],marker='o',capsize=3,label=name.replace('_',' '))
        ax.axhline(0,color='black',lw=.8);ax.set(xscale='log',xticks=[2,10,100],xticklabels=['2','10','100'],title=label,xlabel='Prior strength')
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Paired mean regret difference');axes[0].legend(fontsize=7)
    save(fig,dest,'paired_differences')
    # Fixed diagnostic condition, declared by its design role, not by its outcome.
    ei=next(i for i,e in enumerate(envs) if e['pattern']=='underestimate_best' and e['strength']==100)
    fig,axes=plt.subplots(3,3,figsize=(12,9.4),layout='constrained')
    for p in range(3):
        axes[0,0].plot(obs[1:],d['optimal_selection_mean'][ei,p,1:],color=COLORS[p],label=NAMES[p])
        axes[0,1].plot(obs,d['mean_mean'][ei,p,:,0],color=COLORS[p],label=NAMES[p])
        axes[0,2].plot(obs,d['std_mean'][ei,p,:,0],color=COLORS[p],label=NAMES[p])
        axes[1,0].plot(obs,d['inferior_pulls_mean'][ei,p],color=COLORS[p],label=NAMES[p])
        axes[2,0].plot(obs,d['mean_mean'][ei,p,:,1],color=COLORS[p],label=NAMES[p])
        axes[2,1].plot(obs,d['std_mean'][ei,p,:,1],color=COLORS[p],label=NAMES[p])
    for p in range(2):
        axes[1,1].plot(obs,d['bonus_mean'][ei,p,:,0],color=COLORS[p],label=NAMES[p]+': best')
        axes[1,1].plot(obs,d['bonus_mean'][ei,p,:,1],color=COLORS[p],ls='--',label=NAMES[p]+': inferior')
        axes[1,2].plot(obs,d['planning_advantage_mean'][ei,p],color=COLORS[p],label=NAMES[p])
        axes[2,2].plot(obs,d['gamma_mean'][ei,p,:,0],color=COLORS[p],label=NAMES[p]+': best')
        axes[2,2].plot(obs,d['gamma_mean'][ei,p,:,1],color=COLORS[p],ls='--',label=NAMES[p]+': inferior')
    titles=['Optimal-arm allocation within each interval','Posterior mean of optimal arm','Posterior SD of optimal mean',
            'Cumulative inferior-arm observations','Exploration bonuses','Inferior minus optimal planning score',
            'Posterior mean of inferior arm','Posterior SD of inferior mean','Exploration multipliers (gamma)']
    for ax,title in zip(axes.ravel(),titles):time_axis(ax,True);ax.set_title(title,fontsize=10);ax.legend(fontsize=6.5)
    axes[0,1].axhline(.6,color='black',ls=':',lw=1);axes[1,2].axhline(0,color='black',lw=.8)
    axes[2,0].axhline(.5,color='black',ls=':',lw=1)
    axes[1,1].set_yscale('log');axes[2,2].set_yscale('log')
    fig.suptitle('Mechanism: underestimated best arm, prior strength 100')
    save(fig,dest,'mechanism')
    # Retrospective extremes, both directions retained and explicitly labelled.
    difference=ep['final_regret'][:,:,0]-ep['final_regret'][:,:,2]
    examples=[]
    for tag,index in [('largest_bound_benefit',np.unravel_index(np.argmin(difference),difference.shape)),
                      ('largest_bound_cost',np.unravel_index(np.argmax(difference),difference.shape))]:
        ei,rep=map(int,index);e=envs[ei];a=load_raw(out/'evaluation/raw'/e['id']/f'{rep:04d}.npz',e,cfg['T'],True)
        cv,ends=metrics(a,e,cfg['T'],2000)
        fig,axes=plt.subplots(2,2,figsize=(10,6.4),layout='constrained')
        for p in range(3):
            axes[0,0].plot(obs,cv['regret'][p],color=COLORS[p],label=NAMES[p])
            axes[0,1].plot(obs,cv['mean'][p,:,0],color=COLORS[p],label=NAMES[p]+': best')
            axes[0,1].plot(obs,cv['mean'][p,:,1],color=COLORS[p],ls='--',label=NAMES[p]+': inferior')
            axes[1,0].plot(obs,cv['std'][p,:,0],color=COLORS[p],label=NAMES[p]+': best')
            axes[1,0].plot(obs,cv['std'][p,:,1],color=COLORS[p],ls='--',label=NAMES[p]+': inferior')
        for p in range(2):
            axes[1,1].plot(obs,cv['stage_advantage'][p],color=COLORS[p],label=NAMES[p]+': stage')
            axes[1,1].plot(obs,cv['planning_advantage'][p],color=COLORS[p],ls='--',label=NAMES[p]+': planning')
        axes[0,1].axhline(.6,color='black',ls=':',lw=.8);axes[0,1].axhline(.5,color='black',ls=':',lw=.8)
        axes[1,1].axhline(0,color='black',lw=.8)
        for ax,title in zip(axes.ravel(),['Cumulative pseudo-regret','Posterior means (dotted: truths)','Posterior mean uncertainty','Inferior minus optimal scores']):
            time_axis(ax,True);ax.set_title(title);ax.legend(fontsize=6.5)
        fig.suptitle(f"{tag.replace('_',' ').capitalize()} versus TS: {e['id']}, replicate {rep}\nRetrospective extreme; all runs retained")
        save(fig,dest,tag);examples.append(dict(kind=tag,environment=e['id'],replication=rep,bound_minus_TS=float(difference[ei,rep])))
    atomic_json(dest/'selected_examples.json',examples)


def report(out=DEFAULT):
    cfg=verify(ROOT,out);dest=out/'analysis'
    s=pd.read_csv(dest/'policy_summary.csv');paired=pd.read_csv(dest/'paired_comparisons.csv');controls=pd.read_csv(dest/'wrong_minus_correct.csv')
    with np.load(dest/'curves.npz') as z:d={k:z[k] for k in z.files}
    with np.load(dest/'endpoints.npz') as z:ep={k:z[k] for k in z.files}
    figures(out,cfg,s,paired,controls,d,ep)
    setup=table(['Prior pattern','Strength','Prior means','Alpha','Beta','Bound cv'],[
        [LABELS[PATTERNS.index(e['pattern'])],e['strength'],str(e['prior_means']),str(e['prior']['alpha']),str(e['prior']['beta']),f"{e['bound']['cv']:.6f}"] for e in cfg['environments']])
    summary=table(['Prior pattern','Strength','Policy','Mean regret [95% CI]','Median','q95','q99','Late failures /128','Late optimal fraction'],[
        [LABELS[PATTERNS.index(r.pattern)],r.strength,NAMES[POLICIES.index(r.policy)],f'{r.mean:.1f} [{r.ci_low:.1f}, {r.ci_high:.1f}]',
         f'{r.q50:.1f}',f'{r.q95:.1f}',f'{r.q99:.1f}',str(r.failures),f'{100*r.late_optimal_fraction:.1f}%'] for r in s.itertuples()])
    comparisons=table(['Pattern','Strength','Comparison','Mean difference [95% CI]','Probability first has lower regret'],[
        [r.pattern,r.strength,r.contrast,f'{r.mean:.1f} [{r.ci_low:.1f}, {r.ci_high:.1f}]',f'{100*r.win_probability:.1f}%'] for r in paired.itertuples()])
    fig=lambda name,caption:f'<figure><img src="fig/{name}.png" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
    interpretation=[]
    for pattern in PATTERNS:
        z=s[(s.pattern==pattern)&(s.strength==100)].set_index('policy').loc[POLICIES]
        interpretation.append(f"{LABELS[PATTERNS.index(pattern)]}, strength 100: mean regrets "
            +', '.join(f'{v:.1f}' for v in z['mean'])+'; late-failure counts '+', '.join(str(int(v)) for v in z.failures)
            +' for bound-selected MPB, calibrated MPB and TS, respectively.')
    conclusion='\n\n'.join(interpretation)
    strong=s[(s.strength==100)&(s.pattern=='underestimate_best')].set_index('policy')
    interpretation_text=(f"At strength 100, calibrated MPB resamples the best arm zero times after its required warm-up in every underestimated-best run; "
        "TS never samples the best arm in those recorded episodes. The same occurs when both prior means are wrong. "
        f"Bound-selected MPB identifies the best arm by the horizon in {100*strong.loc['MPB_bound','final_identification']:.1f}% of these runs, "
        f"but selects it in only {100*strong.loc['MPB_bound','late_optimal_fraction']:.1f}% of late decisions. "
        "Thus improved belief recovery coexists with almost balanced continued sampling. The sufficient coefficient of about 157.38 is highly conservative at this horizon. "
        "With weaker priors, bound-selected MPB has higher mean regret in every tested mean pattern. Overestimating only the inferior arm is corrected by the other policies even at strength 100; underestimating the best arm is the critical failure mechanism in this pilot.")
    mixture=pd.read_csv(dest/'illustrative_mixture.csv')
    cross=mixture[mixture.strength==100].wrong_prior_fraction_threshold.to_numpy()
    mixture_text=(f"As an explicitly hypothetical mixture of only correct priors and underestimated-best priors at strength 100, "
        f"bound-selected MPB has lower mean regret once the bad-prior fraction exceeds approximately {100*cross[0]:.1f}% versus calibrated MPB "
        f"or {100*cross[1]:.1f}% versus TS. These crossovers use the paired pilot means; they are not estimates of how often bad priors occur. "
        "Both policies have lower estimated mean regret than bound-selected MPB at strengths 2 and 10 for either endpoint of this mixture.")
    atomic_json(dest/'interpretation.json',dict(strong_prior_results=interpretation,mechanism=interpretation_text,illustrative_mixture=mixture_text,
        limitations='Exploratory pilot at one true mean pair, one magnitude of prior error, three strengths and one horizon. No scenario prevalence inference. Bound coefficient changes with prior strength; mean-error comparisons within each strength hold it fixed.'))
    body='\n\n'.join([
        '# BB pilot: wrong prior means and prior strength',
        '## Question and frozen design',
        'Does bound-selected MPB recover from confidently wrong Beta priors, and what does its exploration cost when prior means are correct?',
        'Two Bernoulli arms have true means 0.6 and 0.5. There are 128 paired replications per condition, 12 conditions, and T=20,000. '
        'All policies receive the same Beta prior within each condition. Both MPBs use the existing fully relaxed N=2 planner and G=10 observations per arm. '
        'TS acts from decision one without forced warm-up. Initialization is included in pseudo-regret and the horizon.',
        'The calibrated coefficient cv=0.375 comes from the existing separate-seed T=20,000 calibration and is transferred without retuning. '
        'The bound coefficient is the sufficient theorem threshold for each known prior mass at a=1.01, rounded upward. '
        'It uses no true mean information and stays fixed across the four mean patterns at a given strength. Correct prior means are oracle controls shared by all policies.',
        setup,
        'Reward stacks, arm-label permutations and each policy RNG stream are paired across all prior conditions within a replication. '
        'The 128 replication indices are independent; the 12 conditions sharing an index are not independent. Smoke, benchmark and evaluation seed namespaces are disjoint.',
        '## Performance and paired comparisons',
        fig('mean_regret','Full-episode mean pseudo-regret with pointwise 95% intervals. Both MPB warm-ups are fixed at G=10. Bound cv varies by prior strength as specified before evaluation.'),
        fig('regret_curves','All 12 conditions, with every evaluation run retained. Bands are pointwise mean intervals.'),
        fig('paired_differences','Within-condition paired policy differences; negative values favor the first policy. Intervals are pointwise 95%, not simultaneous.'),comparisons,
        '## Outcome distributions and persistent failures',
        'A severe late failure means at most 10% optimal-arm selections in the final 2,000 decisions. Zero observed events do not imply zero risk; Wilson intervals are saved in policy_summary.csv. '
        'A policy that continues to split allocations can avoid this severe-failure definition while still incurring substantial regret.',
        fig('late_failures','Observed failure counts out of 128 per condition; common 0–100% color scale.'),
        fig('strong_prior_distributions','Empirical regret distributions at prior strength 100. The pilot has limited resolution in extreme quantiles.'),summary,
        '## Recovery, actions and belief evolution',
        fig('identification','Current posterior leader correctness. This need not imply persistent recovery or optimal action selection; TS has its own unforced observation history.'),
        fig('mechanism','Diagnostic condition: underestimate the optimal arm with strength 100. Selection is averaged over each checkpoint interval. Bonus and planning-score diagnostics use saved predecision states.'),
        'Posterior means, posterior standard deviations, gamma, exploration bonuses, allocation plans and marginal planning scores are retained in curves.npz and the raw archives. '
        'The planning scores include the continuation derivative of the exact N=2 objective. No greedy policy substitutes for the planner.',
        '## Cost of incorrect prior information',
        fig('cost_of_wrong_prior','Within-policy wrong-prior regret minus its matched correct-prior control at the same strength. Reward stacks and policy RNG streams are shared; pointwise paired 95% intervals.'),
        'These differences measure the effect of changing the specified prior means at fixed strength. Comparing strengths changes prior concentration and, for bound-selected MPB, its theorem-selected coefficient.',
        '## Individual favorable and adverse trajectories',
        fig('largest_bound_benefit','Retrospective largest bound-selected MPB benefit versus TS; selected from all saved runs and not representative of its frequency.'),
        fig('largest_bound_cost','Retrospective largest bound-selected MPB cost versus TS. Both directions of the comparison are retained.'),
        '## Statistical uncertainty, reproducibility and computational cost',
        'Mean differences use paired Student-t intervals. A 2,000-draw paired bootstrap is saved as an uncertainty check. No confirmatory significance claims or pooling of correlated prior conditions is used. '
        'Each generated episode is replayed from its reward bank: every action/reward, saved posterior state, feasible plan, objective and execution rule is checked. Raw outputs are saved before analysis.',
        table(['Policy','Mean episode time (ms)','Mean decision time (microseconds)'],[
            [NAMES[p],f"{1000*ep['simulation_seconds'][:,:,p].mean():.3f}",f"{1e6*ep['decision_seconds'][:,:,p].mean()/(cfg['T']-(20 if p<2 else 0)):.3f}"] for p in range(3)]),
        'Timings are from the native implementation in a parallel pilot; they are not a depth-scaling benchmark. No Nash metrics are calculated.',
        '## Interpretation and limits',interpretation_text,conclusion,mixture_text,
        'This is an exploratory pilot at one true mean pair, one magnitude of prior error, three strengths and one horizon. '
        'The correct-prior controls quantify exploration costs. The scenario grid does not specify how often bad priors occur in applications. '
        'Calibrated MPB means the transferred existing calibration, not a policy retuned optimally for these bad priors. '
        'Any promising mechanism should be confirmed using fresh seeds, additional error magnitudes and longer horizons before making general claims.'
    ])
    files=['report.ipynb','policy_summary.csv','paired_comparisons.csv','wrong_minus_correct.csv','illustrative_mixture.csv','bootstrap_check.csv','seed_level.csv','curves.npz','../protocol.json']
    extra=table(['Artifact','Download'],[[f,f'<a href="{f}">Open</a>'] for f in files])
    html_document(body,dest,dest/'report.html',extra)
    import nbformat as nbf
    nb=nbf.v4.new_notebook();cells=[]
    md=lambda text:cells.append(nbf.v4.new_markdown_cell(text))
    code=lambda text:cells.append(nbf.v4.new_code_cell(text))
    md('# BB wrong-prior pilot\n\nProspective exploratory paired evaluation: 12 conditions, 128 replications each, T=20,000. G=10 for both MPBs; TS has no forced warm-up.\n\n'+cfg['research_question'])
    code(f"from pathlib import Path\nimport json,numpy as np,pandas as pd\nfrom IPython.display import display,Image\nA=Path({str(dest)!r})\ncfg=json.loads((A.parent/'protocol.json').read_text())\nprint(cfg['prior_design'],cfg['bound_selection'],cfg['calibration'])\ndisplay(pd.DataFrame(cfg['environments'])[['id','theta','prior_means','strength','prior']])\ns=pd.read_csv(A/'policy_summary.csv')\np=pd.read_csv(A/'paired_comparisons.csv')")
    md('## Performance and statistical comparison\nPointwise paired intervals; no confirmatory significance claims.')
    code("display(s)\ndisplay(p)\ndisplay(pd.read_csv(A/'bootstrap_check.csv'))\nfor name in ['mean_regret','regret_curves','paired_differences']:display(Image(filename=str(A/'fig'/f'{name}.png')))")
    md('## Distributions and failures\nLate failure: at most 10% optimal-arm selections in the final 2,000 decisions. Zero observed events does not establish zero risk.')
    code("for name in ['late_failures','strong_prior_distributions']:display(Image(filename=str(A/'fig'/f'{name}.png')))\ndisplay(s[['environment','policy','q10','q25','q50','q75','q90','q95','q99','failures','failure_low','failure_high']])")
    md('## Actions, beliefs, recovery and planning mechanism\nPosterior identification and late action allocation are separate outcomes. The planner is unchanged.')
    code("for name in ['identification','mechanism','largest_bound_benefit','largest_bound_cost']:display(Image(filename=str(A/'fig'/f'{name}.png')))\ndisplay(s[['environment','policy','wrong_at_20','final_identification','final_optimal_fraction','late_optimal_fraction']])")
    md('## Correct-prior controls and computational cost\nAcross-condition comparisons preserve replication pairing. No planning-depth or arm-count sweep is performed.')
    code("display(pd.read_csv(A/'wrong_minus_correct.csv'))\ndisplay(Image(filename=str(A/'fig/cost_of_wrong_prior.png')))\ndisplay(s[['environment','policy','simulation_seconds','decision_seconds']])")
    md('## Interpretation\n\n'+interpretation_text+'\n\n'+conclusion+'\n\n'+mixture_text+'\n\nOne truth and one error magnitude; pilot precision is limited. No probability distribution over prior errors is assumed. Bound calibration changes with strength and is fixed across mean patterns within strength. The calibrated coefficient was not retuned for this pilot.')
    nb.cells=cells;nb.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3');nbf.write(nb,dest/'report.ipynb')
    target=out/'source_snapshot/src/mpb/investigation/bb_bad_prior_report.py';shutil.copy2(__file__,target)
    atomic_json(dest/'analysis_manifest.json',dict(source=str(Path(__file__).relative_to(ROOT)),sha256=digest(__file__)))
    print(dest/'report.html',flush=True)

