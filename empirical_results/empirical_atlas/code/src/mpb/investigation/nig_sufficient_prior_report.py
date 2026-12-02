"""NIG-only saved-output analysis of finite sufficient exploration."""
from pathlib import Path
import base64,json,os,shutil
import numpy as np
import pandas as pd
from scipy import stats
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[3]/'.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpb.investigation.nig_sufficient_prior_pilot import (ROOT,DEFAULT,POLICIES,PATTERNS,LABELS,
    specs,verify,load_raw,policy_view,make_bank,validate_episode,atomic_json,digest,fingerprint)

NAMES=['Bound-selected MPB','Calibrated MPB','TS']
COLORS=['#1765a6','#18856b','#d15b23']
PAIRS=[(0,1,'bound_minus_calibrated'),(0,2,'bound_minus_TS'),(1,2,'calibrated_minus_TS')]


def interval(x):
    x=np.asarray(x,float);mean=x.mean(axis=0);half=stats.t.ppf(.975,len(x)-1)*x.std(axis=0,ddof=1)/np.sqrt(len(x))
    return mean,mean-half,mean+half


def wilson(events,n):
    z=stats.norm.ppf(.975);p=events/n;denom=1+z*z/n
    mid=(p+z*z/(2*n))/denom;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0.,mid-half),min(1.,mid+half)


def metrics(a,e,bank):
    obs=a['observations'];T=int(obs[-1]);counts=a['counts'];state=a['states']
    mu=state[:,:,0,:];kap=state[:,:,1,:];sigma=np.sqrt(state[:,:,3,:]/(state[:,:,2,:]-1));uncertainty=sigma/np.sqrt(kap)
    perm=a['permutation'];leader=perm[mu[:,:,perm].argmax(axis=-1)];correct=(leader==0).astype(float)
    regret=counts@(max(e['theta'])-np.array(e['theta']))
    selection=np.diff(counts[:,:,0],axis=1,prepend=np.zeros_like(counts[:,:1,0]))/np.r_[1,np.diff(obs)][None,:]
    bonus=a['coefficient'][:,:,None]/np.sqrt(kap);gamma=a['coefficient'][:,:,None]/sigma
    valid=(obs>=100)&(obs<T);binding=np.full_like(a['Z'],np.nan);binding[:2,valid]=a['Z'][:2,valid]<=.625
    sums=np.vstack([np.zeros(2),bank.cumsum(axis=0)])
    empirical=np.array([np.column_stack([sums[counts[p,:,arm],arm] for arm in range(2)]) for p in range(3)])
    empirical=np.divide(empirical,counts,out=np.zeros_like(empirical),where=counts>0)
    q=a['q'];stage=mu+bonus
    derivative=kap*(empirical-mu)/(kap+q[:,:,0])**2-a['coefficient'][:,:,None]/(2*(kap+q[:,:,0])**1.5)
    planning=stage+q[:,:,1]*derivative
    late=(a['actions'][:,-2000:]==0).mean(axis=1);at100=np.searchsorted(obs,100)
    first=[]
    for p in range(3):
        hits=obs[at100:][correct[p,at100:]>0];first.append(int(hits[0]) if len(hits) else T+1)
    curves=dict(regret=regret,regret_minus_TS=regret-regret[2],correct=correct,optimal_selection=selection,
        optimal_pulls=counts[:,:,0],inferior_pulls=counts[:,:,1],mean=mu,sigma_hat=sigma,uncertainty=uncertainty,
        Z=a['Z'],bonus=bonus,gamma=gamma,floor_binding=binding,
        stage_advantage=stage[:,:,1]-stage[:,:,0],planning_advantage=planning[:,:,1]-planning[:,:,0],q0_optimal=q[:,:,0,0])
    ends=dict(final_regret=regret[:,-1],late_optimal_fraction=late,late_failure=(late<=.1).astype(float),
        final_correct=correct[:,-1],wrong_after_warmup=1-correct[:,at100],first_correct=np.array(first),
        final_optimal_fraction=counts[:,-1,0]/T,final_uncertainty_best=uncertainty[:,-1,0],final_uncertainty_inferior=uncertainty[:,-1,1],
        final_sigma_best=sigma[:,-1,0],final_sigma_inferior=sigma[:,-1,1],
        checkpoint_floor_binding=np.r_[binding[:2,valid].mean(axis=1),np.nan],
        simulation_seconds=a['simulation_seconds'],decision_seconds=a['decision_seconds'],
        seconds_per_decision=a['decision_seconds']/a['decision_calls'])
    return curves,ends


def analyze(out=DEFAULT):
    cfg=verify(out);R=cfg['replications'];dest=out/'analysis';dest.mkdir(exist_ok=True)
    assert json.loads((out/'evaluation/progress.json').read_text())['status']=='complete'
    curve_rows={};end_rows={};summaries=[];pairs=[];seedrows=[]
    banks=[np.load(out/'evaluation/banks'/f'{r:04d}.npy') for r in range(R)]
    weights=np.random.default_rng(cfg['inference']['bootstrap_seed']).multinomial(R,np.full(R,1/R),size=2000)
    for ei,e in enumerate(cfg['environments']):
        arrays={};ends={}
        for r in range(R):
            path=out/'evaluation/raw'/e['id']/f'{r:04d}.npz';rec=json.loads(path.with_suffix('.json').read_text())
            assert rec['raw_sha256']==digest(path) and rec['protocol_sha256']==fingerprint(cfg)
            a=load_raw(path);obs=a['observations'];curves,ep=metrics(a,e,banks[r])
            np.testing.assert_allclose(ep['final_regret'],rec['final_regret'],atol=1e-10)
            np.testing.assert_allclose(ep['final_regret'],np.sum(a['actions']==1,axis=1)*.1,atol=1e-10)
            assert a['decision_calls'].tolist()==[cfg['T']-100,cfg['T']-100,cfg['T']]
            for p,policy in enumerate(POLICIES):
                seedrows.append(dict(environment=e['id'],pattern=e['pattern'],strength=e['strength'],replication=r,policy=policy,
                    **{key:float(value[p]) for key,value in ep.items()}))
            for key,value in curves.items():arrays.setdefault(key,[]).append(value)
            for key,value in ep.items():ends.setdefault(key,[]).append(value)
        ep={k:np.array(v) for k,v in ends.items()}
        for key,value in arrays.items():
            for part,y in zip(['mean','low','high'],interval(value)):curve_rows.setdefault(key+'_'+part,[]).append(y)
        for key,value in ep.items():end_rows.setdefault(key,[]).append(value)
        for p,policy in enumerate(POLICIES):
            y=ep['final_regret'][:,p];mean,lo,hi=interval(y);f=int(ep['late_failure'][:,p].sum());flo,fhi=wilson(f,R)
            row=dict(environment=e['id'],pattern=e['pattern'],strength=e['strength'],policy=policy,n=R,c=specs(e)[p]['c'],
                mean=mean,ci_low=lo,ci_high=hi,std=y.std(ddof=1),maximum=y.max(),
                failures=f,failure_rate=f/R,failure_low=flo,failure_high=fhi,
                final_identification=ep['final_correct'][:,p].mean(),wrong_after_warmup=ep['wrong_after_warmup'][:,p].mean(),
                late_optimal_fraction=ep['late_optimal_fraction'][:,p].mean(),final_optimal_fraction=ep['final_optimal_fraction'][:,p].mean(),
                final_inferior_fraction=1-ep['final_optimal_fraction'][:,p].mean(),
                checkpoint_floor_binding=ep['checkpoint_floor_binding'][:,p].mean(),
                simulation_seconds=ep['simulation_seconds'][:,p].mean(),simulation_seconds_std=ep['simulation_seconds'][:,p].std(ddof=1),
                seconds_per_decision=ep['seconds_per_decision'][:,p].mean(),
                final_uncertainty_best=ep['final_uncertainty_best'][:,p].mean(),final_uncertainty_inferior=ep['final_uncertainty_inferior'][:,p].mean(),
                final_sigma_best=ep['final_sigma_best'][:,p].mean(),final_sigma_inferior=ep['final_sigma_inferior'][:,p].mean())
            row.update({f'q{q}':np.quantile(y,q/100) for q in [10,25,50,75,90,95,99]});summaries.append(row)
        for l,r,name in PAIRS:
            delta=ep['final_regret'][:,l]-ep['final_regret'][:,r];mean,lo,hi=interval(delta)
            blo,bhi=np.quantile(weights@delta/R,[.025,.975]);fm,fl,fh=interval(ep['late_failure'][:,l]-ep['late_failure'][:,r])
            pairs.append(dict(environment=e['id'],pattern=e['pattern'],strength=e['strength'],contrast=name,
                mean=mean,ci_low=lo,ci_high=hi,bootstrap_low=blo,bootstrap_high=bhi,median_paired=np.median(delta),
                marginal_median_difference=np.median(ep['final_regret'][:,l])-np.median(ep['final_regret'][:,r]),
                win_probability=(delta<0).mean(),standardized_effect=mean/delta.std(ddof=1) if delta.std(ddof=1)>0 else np.nan,
                failure_difference=fm,failure_difference_low=fl,failure_difference_high=fh))
        print('Analyzed '+e['id'],flush=True)
    ep={k:np.array(v) for k,v in end_rows.items()}
    np.savez_compressed(dest/'endpoints.npz',**ep)
    np.savez_compressed(dest/'curves.npz',observations=obs,**{k:np.array(v) for k,v in curve_rows.items()})
    controls=[]
    for ei,e in enumerate(cfg['environments']):
        if e['pattern']=='correct':continue
        ci=next(i for i,x in enumerate(cfg['environments']) if x['pattern']=='correct' and x['strength']==e['strength'])
        for p,policy in enumerate(POLICIES):
            mean,lo,hi=interval(ep['final_regret'][ei,:,p]-ep['final_regret'][ci,:,p])
            controls.append(dict(environment=e['id'],pattern=e['pattern'],strength=e['strength'],policy=policy,mean=mean,ci_low=lo,ci_high=hi))
    for name,rows in [('policy_summary',summaries),('paired_comparisons',pairs),('seed_level',seedrows),('wrong_minus_correct',controls)]:pd.DataFrame(rows).to_csv(dest/(name+'.csv'),index=False)
    delta=ep['final_regret'][:,:,0]-ep['final_regret'][:,:,2];examples=[]
    for kind,flat in [('largest_bound_benefit',delta.argmin()),('largest_bound_cost',delta.argmax())]:
        ei,r=np.unravel_index(flat,delta.shape);examples.append(dict(kind=kind,environment=cfg['environments'][ei]['id'],environment_index=int(ei),replication=int(r),difference=float(delta[ei,r])))
    atomic_json(dest/'selected_examples.json',examples)
    atomic_json(dest/'data_validation.json',dict(status='passed',contexts=12*R,episodes=36*R,all_raw_hashes_checked=True,
        all_action_regrets_reconstructed=True,TS_unforced_verified=True,MPB_G50_verified=True,bootstrap_draws=2000))


def save(fig,dest,name):
    (dest/'fig').mkdir(exist_ok=True)
    for ext in ['png','pdf','svg']:fig.savefig(dest/'fig'/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def time_axis(ax,log=True):
    if log:
        ax.set_xscale('symlog',linthresh=100);ax.set_xticks([0,100,1000,20000],['0','100','1k','20k'])
    else:ax.set_xticks([0,5000,10000,15000,20000],['0','5k','10k','15k','20k'])
    ax.set_xlim(0,20000);ax.set_xlabel('Completed decisions');ax.grid(alpha=.18)


def legend(fig,axes):
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncols=3,frameon=False)


def load_analysis(out=DEFAULT):
    cfg=verify(out);dest=out/'analysis';s=pd.read_csv(dest/'policy_summary.csv');p=pd.read_csv(dest/'paired_comparisons.csv')
    with np.load(dest/'curves.npz') as z:d={k:z[k] for k in z.files}
    with np.load(dest/'endpoints.npz') as z:ep={k:z[k] for k in z.files}
    return cfg,s,p,d,ep


def figures(out=DEFAULT):
    cfg,s,p,d,ep=load_analysis(out);dest=out/'analysis';envs=cfg['environments'];obs=d['observations']
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,4,figsize=(13.4,3.9),layout='constrained')
    for ax,pattern,label in zip(axes,PATTERNS,LABELS):
        for pi,policy in enumerate(POLICIES):
            z=s[(s.pattern==pattern)&(s.policy==policy)].sort_values('strength')
            ax.errorbar(z.strength,z['mean'],yerr=[z['mean']-z.ci_low,z.ci_high-z['mean']],marker=['o','s','^'][pi],ms=4,capsize=3,color=COLORS[pi],label=NAMES[pi])
        ax.set(xscale='log',xticks=[1,10,100],xticklabels=['1','10','100'],xlabel=r'Prior mean precision $\kappa_0$',title=label,ylim=(-25,2050));ax.grid(alpha=.18)
    axes[0].set_ylabel('Mean cumulative pseudo-regret');legend(fig,axes)
    fig.suptitle('NIG prior pilot · T = 20,000 · 128 paired runs · common G = 50 and scale floor 0.625',fontsize=12)
    save(fig,dest,'mean_regret')
    fig,axes=plt.subplots(1,3,figsize=(11.8,4),layout='constrained')
    for pi,ax in enumerate(axes):
        z=s[s.policy==POLICIES[pi]].set_index('environment').loc[[e['id'] for e in envs]]
        counts=z.failures.to_numpy(int).reshape(3,4);rates=counts/128*100
        im=ax.imshow(rates,origin='lower',vmin=0,vmax=100,cmap='Blues',aspect='auto')
        for i in range(3):
            for j in range(4):ax.text(j,i,f'{counts[i,j]}/128',ha='center',va='center',color='white' if rates[i,j]>55 else 'black')
        ax.set(xticks=range(4),xticklabels=['Correct','Best too low','Inferior too high','Both wrong'],yticks=range(3),yticklabels=['1','10','100'],ylabel=r'$\kappa_0$',title=NAMES[pi]);ax.tick_params(axis='x',rotation=20)
    fig.colorbar(im,ax=axes,shrink=.8,label='Observed late-failure rate (%)');save(fig,dest,'late_failures')
    for key,name,ylabel in [('regret','regret_curves','Mean pseudo-regret'),('regret_minus_TS','regret_difference_curves','Mean paired regret difference vs TS'),('correct','identification','Optimal posterior leader probability')]:
        fig,axes=plt.subplots(3,4,figsize=(13.4,8.2),layout='constrained')
        for ei,(ax,e) in enumerate(zip(axes.flat,envs)):
            for pi in range(3):
                if key=='regret_minus_TS' and pi==2:continue
                y,lo,hi=[d[key+'_'+part][ei,pi] for part in ['mean','low','high']]
                if key=='correct':lo=np.maximum(lo,0);hi=np.minimum(hi,1)
                ax.plot(obs,y,color=COLORS[pi],label=NAMES[pi]);ax.fill_between(obs,lo,hi,color=COLORS[pi],alpha=.13)
            if key=='regret_minus_TS':ax.axhline(0,color='black',lw=.7)
            if key=='correct':ax.set_ylim(-.02,1.02)
            ax.set_title(f"{LABELS[PATTERNS.index(e['pattern'])]} · kappa {e['strength']}",fontsize=9)
            time_axis(ax,key=='correct')
            if ei%4==0:ax.set_ylabel(ylabel)
        legend(fig,axes);save(fig,dest,name)
    for paired in [False,True]:
        fig,axes=plt.subplots(3,4,figsize=(14.2,8.1),layout='constrained')
        for ei,(ax,e) in enumerate(zip(axes.flat,envs)):
            for pi in range(3):
                if paired and pi==2:continue
                x=ep['final_regret'][ei,:,pi].copy()
                if paired:x-=ep['final_regret'][ei,:,2]
                x.sort();ax.step(np.r_[x[0],x],np.r_[0,np.arange(1,129)/128],where='post',color=COLORS[pi],label=NAMES[pi])
            if paired:ax.axvline(0,color='black',lw=.7)
            ax.set_title(f"{LABELS[PATTERNS.index(e['pattern'])]} · kappa {e['strength']}",fontsize=9)
            ax.set_xlabel('Regret difference vs TS' if paired else 'Final pseudo-regret',fontsize=9);ax.set_ylim(-.02,1.02);ax.grid(alpha=.18)
            ax.tick_params(labelsize=9)
            if ei%4==0:ax.set_ylabel('Empirical cumulative probability')
        legend(fig,axes);save(fig,dest,'paired_distributions' if paired else 'regret_distributions')
    ei=next(i for i,e in enumerate(envs) if e['id']=='underestimate_best_k100')
    panels=[('optimal_pulls',None,'Cumulative optimal-arm pulls'),('inferior_pulls',None,'Cumulative inferior-arm pulls'),('optimal_selection',None,'Optimal-arm fraction per saved interval'),
            ('mean',0,'Posterior mean: best arm'),('mean',1,'Posterior mean: inferior arm'),('correct',None,'Optimal posterior leader probability'),
            ('sigma_hat',0,'Estimated observation std: best arm'),('sigma_hat',1,'Estimated observation std: inferior arm'),('Z',None,'Shared exploration scale Z'),
            ('uncertainty',0,'Posterior mean std: best arm'),('uncertainty',1,'Posterior mean std: inferior arm'),('floor_binding',None,'Checkpoint floor-binding fraction'),
            ('bonus',0,'Exploration bonus: best arm'),('bonus',1,'Exploration bonus: inferior arm'),('gamma',0,'Effective gamma: best arm'),('gamma',1,'Effective gamma: inferior arm')]
    fig,axes=plt.subplots(4,4,figsize=(14.2,11.5),layout='constrained')
    for ax,(key,arm,title) in zip(axes.flat,panels):
        for pi in range(3):
            if key in ['Z','floor_binding','bonus','gamma'] and pi==2:continue
            y=d[key+'_mean'][ei,pi]
            if arm is not None:y=y[:,arm]
            ax.plot(obs,y,color=COLORS[pi],label=NAMES[pi])
        if key=='mean':ax.axhline(envs[ei]['theta'][arm],color='black',lw=.7)
        if key=='sigma_hat':ax.axhline(1,color='black',lw=.7)
        if key in ['bonus','gamma','uncertainty']:ax.set_yscale('log')
        if key in ['floor_binding','correct']:ax.set_ylim(-.02,1.02)
        time_axis(ax);ax.set_title(title,fontsize=10)
    legend(fig,axes);fig.suptitle('Underestimated best arm · kappa 100 · means across 128 paired runs');save(fig,dest,'mechanism')
    for example in json.loads((dest/'selected_examples.json').read_text()):
        e=envs[example['environment_index']];r=example['replication'];a=load_raw(out/'evaluation/raw'/e['id']/f'{r:04d}.npz')
        curves,_=metrics(a,e,np.load(out/'evaluation/banks'/f'{r:04d}.npy'))
        panels=[('regret',None,'Cumulative pseudo-regret'),('mean',0,'Posterior mean: best arm'),('mean',1,'Posterior mean: inferior arm'),
                ('sigma_hat',0,'Estimated observation std: best arm'),('Z',None,'Shared exploration scale Z'),('bonus',0,'Exploration bonus: best arm'),
                ('stage_advantage',None,'Inferior minus best stage index'),('planning_advantage',None,'Inferior minus best plan derivative'),('q0_optimal',None,'First relaxed allocation to best arm')]
        fig,axes=plt.subplots(3,3,figsize=(12.5,9),layout='constrained')
        for ax,(key,arm,title) in zip(axes.flat,panels):
            for pi in range(3):
                if key in ['Z','bonus','stage_advantage','planning_advantage','q0_optimal'] and pi==2:continue
                y=curves[key][pi]
                if arm is not None:y=y[:,arm]
                ax.plot(obs,y,color=COLORS[pi],label=NAMES[pi],lw=1)
            if key=='mean':ax.axhline(e['theta'][arm],color='black',lw=.7)
            if key=='sigma_hat':ax.axhline(1,color='black',lw=.7)
            if key in ['stage_advantage','planning_advantage']:ax.axhline(0,color='black',lw=.7)
            if key=='q0_optimal':ax.axhline(.5,color='black',lw=.7)
            if key=='bonus':ax.set_yscale('log')
            time_axis(ax);ax.set_title(title,fontsize=10)
        legend(fig,axes);fig.suptitle(f"Retrospective {example['kind'].replace('_',' ')} · {e['id']} · run {r}");save(fig,dest,example['kind'])


def interpretation(cfg,s,p):
    def row(env,policy):return s[(s.environment==env)&(s.policy==policy)].iloc[0]
    b=row('underestimate_best_k100','MPB_bound');c=row('underestimate_best_k100','MPB_calibrated');t=row('underestimate_best_k100','TS')
    bc=row('correct_k100','MPB_bound');cc=row('correct_k100','MPB_calibrated');tc=row('correct_k100','TS')
    midb=row('underestimate_best_k10','MPB_bound');midc=row('underestimate_best_k10','MPB_calibrated');midt=row('underestimate_best_k10','TS')
    pair=p[(p.environment=='underestimate_best_k100')&(p.contrast=='bound_minus_calibrated')].iloc[0]
    return [
        f"The severe mean-prior error reproduces the qualitative BB trade-off in this NIG pilot. At kappa_0=100, underestimating the best arm gives mean regret {b['mean']:.2f} for bound MPB, {c['mean']:.2f} for calibrated MPB and {t['mean']:.2f} for TS. Late failures are {int(b.failures)}/128, {int(c.failures)}/128 and {int(t.failures)}/128. Bound minus calibrated mean regret is {pair['mean']:.2f}, with pointwise paired 95% CI [{pair.ci_low:.2f}, {pair.ci_high:.2f}]. Both errors produce the same failure ranking. Overestimating only the inferior arm is corrected by every method in this pilot.",
        f"The benefit has a substantial cost. With correctly centered means at kappa_0=100, mean regret is {bc['mean']:.2f} for bound MPB, {cc['mean']:.2f} for calibrated MPB and {tc['mean']:.2f} for TS. Under the underestimated-best-arm prior, bound MPB identifies the correct posterior leader in {100*b.final_identification:.1f}% of runs, yet selects the best arm in only {100*b.late_optimal_fraction:.2f}% of the last 2,000 decisions. Continuing inferior-arm exploration after learning the ranking explains much of its regret. Stability across prior-mean patterns at fixed kappa does not imply stability across precision strengths.",
        f"The intermediate precision case distinguishes NIG from a blanket failure narrative. At kappa_0=10 with the best arm underestimated, bound MPB has mean regret {midb['mean']:.2f} and {int(midb.failures)}/128 late failures; calibrated MPB has {midc['mean']:.2f} and {int(midc.failures)}/128; TS has {midt['mean']:.2f} and {int(midt.failures)}/128. Thus the bound is unnecessary for the observed protection in this condition. At kappa_0=100, calibrated MPB's best-arm observation-scale estimate averages {c.final_sigma_best:.3f} at T, while the true standard deviation is 1; this inflation alone does not cause recovery. Its bonus uses the current leader's scale Z, and its uncorrected mean bias still suppresses best-arm sampling.",
        "This comparison evaluates a finite sufficient calibration under declared class bounds, with G=50 and floor=0.625 shared by both MPBs. It does not minimize E[L^2], approximate the infimum 16 sigma_max^2, or show that the sufficient threshold is necessary. The class assumptions sigma_max<=1 and absolute mean-prior error<=1 must be available for the stated calibration guarantee; the coefficients are not estimated from rewards. One gap, one variance setting, fixed variance priors and 128 replications limit generalization. Zero observed events does not establish zero risk. A natural next NIG-specific experiment would vary variance-prior accuracy separately while freezing the mean-prior design; no such runs are included here."]


def report(out=DEFAULT):
    cfg,s,p,d,ep=load_analysis(out);dest=out/'analysis';texts=interpretation(cfg,s,p)
    atomic_json(dest/'interpretation.json',dict(paragraphs=texts))
    cs=[e['bound']['c'] for e in cfg['environments'][::4]]
    setup=("Two Gaussian arms have true means theta=(0.05,-0.05), variances (1,1), and gap 0.1. "
        "Prior mean pairs are (0.05,-0.05), (-0.95,-0.05), (0.05,0.95), and (-0.95,0.95). "
        "Each pair is crossed with equal per-arm kappa_0 in {1,10,100}; alpha_0=3 and beta_0=2 remain fixed. "
        "Thus prior expected observation variance is 1 in every condition, and only mean precision changes. "
        "Correctly centered means are oracle controls supplied equally to all three policies. Each of 12 conditions has 128 paired replications, T=20,000 and N=2. "
        "Both MPBs receive G=50 warm-up observations per arm, included in T and regret. TS is unforced and acts from decision one.")
    method=(f"Calibrated MPB retains c=1.125 and floor=0.625 from the original independent NIG calibration. Bound MPB uses the same floor and G, "
        f"a=2.01, and the sufficient threshold with class bounds sigma_max<=1 and |mu_0,i-theta_i|<=1, so B0<=p=max_i kappa_0,i. "
        f"The resulting c values are {cs[0]:.6f}, {cs[1]:.6f} and {cs[2]:.6f}. They are fixed across all mean patterns at each precision, including correct-prior controls. "
        "The same constrained fully relaxed N=2 optimizer, Bayesian updates and largest-first-allocation execution are used. "
        "The shared numerical scale Z=max(floor,sigma_hat_a) uses the real posterior-mean leader and stays fixed within each solve. "
        "The index is mu_i(x)+c Z sqrt(log(k+1)/kappa_i), with k=completed decisions+1. "
        "The supplied formulation permits the existing smallest-permuted-label rule for leader ties; execution allocation ties use independent uniform randomization.")
    pairing=("Per-arm Gaussian reward stacks are shared by own pull count across policies and all prior cells within each replicate. "
        "Random labels are shared; policy RNG streams are independent. SeedSequence base 2026111661, evaluation phase 303, truth hash, replicate and purpose identify all streams. "
        "No new empirical tuning was performed. Mean and difference intervals are pointwise t intervals, paired for contrasts; 2,000 paired bootstrap draws check differences. "
        "Failure intervals are Wilson intervals. Conditions sharing a replicate are not treated as independent pooled observations. This is exploratory evidence, not simultaneous confirmatory inference.")
    summarycols=['environment','policy','c','mean','ci_low','ci_high','q50','q95','failures','late_optimal_fraction']
    table=s[s.strength==100][summarycols].round(4).to_html(index=False,border=0)
    sections=[('NIG sufficient exploration conditions and finite-horizon performance',setup+'\n\n'+method+'\n\n'+pairing),
        ('Performance and paired statistical comparison',texts[0]),
        ('Distributions and late failures','Late failure is at most 10% optimal-arm selections in the final 2,000 decisions. Zero events has a per-condition Wilson 95% upper endpoint of 2.91% at 128 runs.'),
        ('Actions, beliefs and recovery',texts[1]+'\n\n'+texts[2]),
        ('Individual favorable and adverse runs','The examples are the retrospective largest benefit and largest cost of bound MPB relative to TS over all 12 conditions. Both are retained; they are not representative averages. The planning-derivative panel includes the second-stage contribution to the marginal first-stage objective, not a one-hot candidate comparison.'),
        ('Scope, reproducibility and next question',texts[3])]
    images={1:['mean_regret','regret_curves','regret_difference_curves'],2:['late_failures','regret_distributions','paired_distributions'],3:['identification','mechanism'],4:['largest_bound_benefit','largest_bound_cost']}
    import html
    parts=['<!doctype html><html><head><meta charset="utf-8"><title>NIG sufficient exploration pilot</title><style>body{font:17px/1.55 Georgia,serif;color:#152b39;background:#f7f8fa;margin:auto;max-width:1350px;padding:40px}h1,h2{font-family:system-ui,sans-serif}h1{font-size:30px}h2{margin-top:50px}figure{margin:24px 0}img{width:100%;background:white}figcaption{font-size:14px;color:#526572}table{font:12px/1.5 system-ui,sans-serif;border-collapse:collapse;background:white}td,th{border-bottom:1px solid #ddd;padding:8px;text-align:right}.scroll{overflow-x:auto}a{color:#1765a6}</style></head><body>']
    for i,(title,body) in enumerate(sections):
        level=1 if i==0 else 2;parts.append(f'<h{level}>{html.escape(title)}</h{level}>')
        for paragraph in body.split('\n\n'):parts.append('<p>'+html.escape(paragraph)+'</p>')
        for name in images.get(i,[]):
            encoded=base64.b64encode((dest/'fig'/f'{name}.png').read_bytes()).decode()
            caption=name.replace('_',' ')+'. '+('Pointwise 95% intervals.' if name in ['mean_regret','regret_curves','regret_difference_curves','identification'] else '')
            parts.append(f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{encoded}"><figcaption>{html.escape(caption)}</figcaption></figure>')
        if i==2:parts.append('<div class="scroll">'+table+'</div>')
        if i==3:parts.append('<p>Action selection is averaged over each saved interval. Posterior identification is current, not permanent. Floor binding is measured at saved optimizer checkpoints. Bonus, effective gamma and posterior uncertainty use logarithmic vertical axes.</p>')
    parts.append('<h2>Saved artifacts</h2><ul>')
    for f in ['report.ipynb','policy_summary.csv','paired_comparisons.csv','wrong_minus_correct.csv','seed_level.csv','endpoints.npz','curves.npz','../protocol.json']:parts.append(f'<li><a href="{f}">{f}</a></li>')
    parts.append('</ul></body></html>');(dest/'report.html').write_text('\n'.join(parts))
    import nbformat as nbf
    nb=nbf.v4.new_notebook();cells=[]
    md=lambda x:cells.append(nbf.v4.new_markdown_cell(x))
    code=lambda x:cells.append(nbf.v4.new_code_cell(x))
    md('# NIG sufficient exploration and finite-horizon performance\n\n'+setup+'\n\n'+method+'\n\n'+pairing)
    code(f"from pathlib import Path\nimport json,numpy as np,pandas as pd\nfrom IPython.display import display,Image\nA=Path({str(dest)!r})\ncfg=json.loads((A.parent/'protocol.json').read_text())\ns=pd.read_csv(A/'policy_summary.csv')\np=pd.read_csv(A/'paired_comparisons.csv')\ndisplay(pd.DataFrame(cfg['environments'])[['id','theta','variances','strength','prior','bound']])")
    md('## Performance and paired comparisons\nAll conditions retained. Coefficients and prior conditions frozen before this pilot.')
    code("display(s[['environment','policy','c','mean','ci_low','ci_high','std','q10','q25','q50','q75','q90','q95','q99']])\ndisplay(p)\nfor name in ['mean_regret','regret_curves','regret_difference_curves']:display(Image(filename=str(A/'fig'/f'{name}.png')))")
    md('## Distributions and failures\nLate failure: at most 10% optimal pulls in final 2,000 decisions. Event intervals are pointwise Wilson intervals.')
    code("for name in ['late_failures','regret_distributions','paired_distributions']:display(Image(filename=str(A/'fig'/f'{name}.png')))\ndisplay(s[['environment','policy','failures','failure_rate','failure_low','failure_high']])")
    md('## Actions, beliefs and planning mechanism\nBoth arms are tracked. Current posterior leader is distinct from permanent recovery. The selection curve is an interval average. Floor binding is a saved-checkpoint fraction. N=2 is fixed; fully relaxed planning has no one-hot candidate values. Both favorable and adverse single runs are retrospective extremes.')
    code("for name in ['identification','mechanism','largest_bound_benefit','largest_bound_cost']:display(Image(filename=str(A/'fig'/f'{name}.png')))\ndisplay(s[['environment','policy','final_identification','wrong_after_warmup','final_optimal_fraction','final_inferior_fraction','late_optimal_fraction','final_sigma_best','final_sigma_inferior','checkpoint_floor_binding']])\nprint((A/'selected_examples.json').read_text())")
    md('## Prior controls and computational cost\nWrong-minus-correct comparisons retain replicate pairing. Timing variability is across replications; timings are native decision and simulation measurements. No Nash metrics, arm-count sweep or depth sweep are included under current scope.')
    code("display(pd.read_csv(A/'wrong_minus_correct.csv'))\ndisplay(s[['environment','policy','simulation_seconds','simulation_seconds_std','seconds_per_decision']])\nprint((A.parent/'evaluation/progress.json').read_text())")
    md('## Final summary')
    code("display(s[['environment','policy','mean','ci_low','ci_high','q50','q95','failures','final_optimal_fraction','late_optimal_fraction','final_uncertainty_best','final_uncertainty_inferior','simulation_seconds']])\ndisplay(p[['environment','contrast','mean','ci_low','ci_high','win_probability']])")
    md('## Interpretation\n\n'+'\n\n'.join(texts))
    nb.cells=cells;nb.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3');nbf.write(nb,dest/'report.ipynb')
    print(dest/'report.html',flush=True)
