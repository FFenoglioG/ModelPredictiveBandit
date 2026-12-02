"""Saved-data report for the prospective quieter-optimum NIG study.

Adapted from nig_random_environments_report; historical reports are unchanged.
All inputs, metadata, warm-up clocks and population labels use this protocol.
"""
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mpb.investigation.nig_article_study import atomic_json, digest, fingerprint
from mpb.investigation.nig_joint_tuning import receipt_read


def es90(values):
    x = np.sort(np.asarray(values))[::-1]
    mass = .1*len(x)
    n = int(mass)
    return float((x[:n].sum()+(mass-n)*x[n])/mass)


def hierarchical_interval(differences, seed, draws=2000):
    rng = np.random.default_rng(seed)
    E,R = differences.shape
    estimates = []
    for start in range(0,draws,50):
        B = min(50,draws-start)
        env = rng.integers(E,size=(B,E))
        rep = rng.integers(R,size=(B,E,R))
        estimates.extend(differences[env[:,:,None],rep].mean(axis=(1,2)))
    return np.quantile(estimates,[.025,.975]).tolist()


def report(out):
    out = Path(out).resolve()
    cfg = json.loads((out/'protocol.json').read_text())
    progress = json.loads((out/'evaluation/progress.json').read_text())
    target=len(cfg['environments'])*cfg['evaluation']['replications']
    assert progress['status']=='complete' and progress['completed']==progress['total']==target
    analysis = out/'analysis'
    figures = analysis/'figures'
    figures.mkdir(parents=True,exist_ok=True)
    rows, summaries, comparisons, curves, diagnostics = [], [], [], [], []
    env_means, difference_curves, final_differences, all_regrets = [], [], [], []
    example_data = {}
    cp = None
    for env in cfg['environments']:
        eid = env['id']
        parts = [[],[]]
        regrets, rep_ids, perms = [], [], []
        paths = sorted((out/'evaluation/raw'/eid).glob('*.json.gz'))
        for path in paths:
            receipt = receipt_read(path)
            assert receipt['protocol_sha256']==fingerprint(cfg)
            raw = out/receipt['raw']
            assert digest(raw)==receipt['raw_sha256']
            with np.load(raw,allow_pickle=False) as z:
                current_cp = z['observations']
                if cp is None: cp = current_cp.copy()
                np.testing.assert_array_equal(current_cp,cp)
                regrets.append(z['final_regret'])
                rep_ids.append(z['replication_ids'])
                perms.append(z['permutations'])
                for p in range(2):
                    parts[p].append({k[3:]:z[k] for k in z.files if k.startswith(f'p{p}_')})
        replication = np.concatenate(rep_ids)
        np.testing.assert_array_equal(replication,np.arange(cfg['evaluation']['replications']))
        perm = np.concatenate(perms)
        final = np.concatenate(regrets)
        gap = max(env['theta'])-np.array(env['theta'])
        optimal = env['optimal_arm']
        d = final[:,0]-final[:,1]
        final_differences.append(d)
        all_regrets.append(final)
        se = d.std(ddof=1)/np.sqrt(len(d))
        half = stats.t.ppf(.975,len(d)-1)*se
        pvalue = float(2*stats.t.sf(abs(d.mean()/se),len(d)-1)) if se else float(d.mean()==0)
        compare = dict(environment=eid,index=env['index'],top_gap=env['top_gap'],
            variance_ratio=env['runner_up_to_optimal_variance_ratio'],
            mean_difference=float(d.mean()),ci_low=float(d.mean()-half),ci_high=float(d.mean()+half),
            median_difference=float(np.median(final[:,0])-np.median(final[:,1])),
            median_paired_difference=float(np.median(d)),paired_win_probability=float(np.mean(d<0)),
            standardized_paired_effect=float(d.mean()/d.std(ddof=1)) if d.std(ddof=1) else 0.,pvalue=pvalue)
        trajectories, examples = [], []
        for p,name in enumerate(['MPB','TS']):
            a = {k:np.concatenate([item[k] for item in parts[p]]) for k in parts[p][0]}
            counts, state = a['counts'],a['states']
            trajectory = counts@gap
            np.testing.assert_allclose(trajectory[:,-1],final[:,p],rtol=1e-12,atol=1e-10)
            trajectories.append(trajectory)
            mu = state[:,:,0,:]
            ordered_mu = np.take_along_axis(mu,perm[:,None,:],axis=2)
            leaders = np.take_along_axis(perm,ordered_mu.argmax(axis=2),axis=1)
            uncertainty = np.sqrt(state[:,:,3,:]/(state[:,:,1,:]*(state[:,:,2,:]-1)))
            late = (a['actions'][:,-cfg['diagnostics']['late_window']:]==optimal).mean(axis=1)
            warm_index = int(np.flatnonzero(cp==env['M']*cfg['G'])[0])
            wrong_warm = leaders[:,warm_index]!=optimal
            for r in range(len(final)):
                recovery = cp[(cp>=env['M']*cfg['G'])&(leaders[r]==optimal)]
                recovered = bool(len(recovery)) if wrong_warm[r] else True
                rows.append(dict(environment=eid,index=env['index'],replication=int(replication[r]),
                    policy=name,regret=float(final[r,p]),optimal_pull_fraction=float(counts[r,-1,optimal]/cfg['T']),
                    late_optimal_fraction=float(late[r]),late_failure=bool(late[r]<=.1),
                    final_identification=bool(leaders[r,-1]==optimal),wrong_leader_at_warmup=bool(wrong_warm[r]),
                    recovery_checkpoint=float(recovery[0]) if wrong_warm[r] and len(recovery) else None,
                    recovery_censored=bool(wrong_warm[r] and not recovered),
                    floor_fraction=float(a['mechanism'][r,1]/a['mechanism'][r,0]) if p==0 else None,
                    mean_Z=float(a['mechanism'][r,-1]) if p==0 else None,
                    decision_seconds=float(a['decision_seconds'][r]),simulation_seconds=float(a['simulation_seconds'][r]),
                    decision_calls=int(a['decision_calls'][r])))
            summary = dict(environment=eid,index=env['index'],policy=name,n=len(final),
                mean=float(final[:,p].mean()),std=float(final[:,p].std(ddof=1)),median=float(np.median(final[:,p])),
                ES90=es90(final[:,p]),optimal_pull_fraction=float(counts[:,-1,optimal].mean()/cfg['T']),
                late_failure_fraction=float(np.mean(late<=.1)),final_identification=float(np.mean(leaders[:,-1]==optimal)),
                mean_simulation_seconds=float(a['simulation_seconds'].mean()),mean_decision_seconds=float(a['decision_seconds'].sum()/a['decision_calls'].sum()))
            h = stats.t.ppf(.975,len(final)-1)*summary['std']/np.sqrt(len(final))
            summary.update(ci_low=summary['mean']-h,ci_high=summary['mean']+h)
            summary.update({f'q{q}':float(np.percentile(final[:,p],q)) for q in [10,25,50,75,90,95]})
            summaries.append(summary)
            if p==0:
                compare['floor_fraction'] = float(np.mean(a['mechanism'][:,1]/a['mechanism'][:,0]))
                compare['floor_over_70_percent'] = compare['floor_fraction']>.7
            mean_path = trajectory.mean(axis=0)
            half_path = stats.t.ppf(.975,len(final)-1)*trajectory.std(axis=0,ddof=1)/np.sqrt(len(final))
            bonus = np.zeros_like(mu)
            gamma = np.zeros_like(mu)
            if p==0:
                bonus = a['coefficient'][:,:,None]/np.sqrt(state[:,:,1,:])
                sigma = np.sqrt(state[:,:,3,:]/(state[:,:,2,:]-1))
                gamma = a['coefficient'][:,:,None]/sigma
            for j,t in enumerate(cp):
                curves.append(dict(environment=eid,index=env['index'],policy=name,t=int(t),
                    mean=float(mean_path[j]),median=float(np.median(trajectory[:,j])),
                    ci_low=float(mean_path[j]-half_path[j]),ci_high=float(mean_path[j]+half_path[j]),
                    optimal_identification=float(np.mean(leaders[:,j]==optimal))))
                for arm in range(env['M']):
                    interval_pulls = counts[:,j,arm]-counts[:,j-1,arm] if j else np.zeros(len(final))
                    interval = int(t-cp[j-1]) if j else 1
                    diagnostics.append(dict(environment=eid,index=env['index'],policy=name,t=int(t),arm=arm,
                        theta=env['theta'][arm],variance=env['variances'][arm],
                        mean_pulls=float(counts[:,j,arm].mean()),interval_action_fraction=float(interval_pulls.mean()/interval),
                        posterior_mean=float(mu[:,j,arm].mean()),posterior_uncertainty=float(uncertainty[:,j,arm].mean()),
                        gamma=float(np.nanmean(gamma[:,j,arm])) if np.isfinite(gamma[:,j,arm]).any() else None,
                        bonus=float(np.nanmean(bonus[:,j,arm])) if np.isfinite(bonus[:,j,arm]).any() else None))
            examples.append(dict(counts=counts[0],states=state[0],uncertainty=uncertainty[0],
                bonus=bonus[0],gamma=gamma[0],Z=a['Z'][0],coefficient=a['coefficient'][0]))
        env_means.append(np.stack(trajectories,axis=1).mean(axis=0))
        difference_curves.append((trajectories[0]-trajectories[1]).mean(axis=0))
        example_data[eid] = examples
        comparisons.append(compare)
    comparison = pd.DataFrame(comparisons)
    order = np.argsort(comparison.pvalue.to_numpy())
    adjusted = np.maximum.accumulate(comparison.pvalue.to_numpy()[order]*(len(order)-np.arange(len(order))))
    comparison.loc[order,'holm_pvalue'] = np.minimum(1,adjusted)
    comparison['mean_conclusion'] = np.where(comparison.holm_pvalue<.05,
        np.where(comparison.mean_difference<0,'MPB','TS'),'unresolved')
    pd.DataFrame(rows).to_csv(analysis/'seed_level.csv.gz',index=False)
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(analysis/'policy_summary.csv',index=False)
    comparison.to_csv(analysis/'paired_comparisons.csv',index=False)
    curve_frame = pd.DataFrame(curves)
    curve_frame.to_csv(analysis/'curves.csv.gz',index=False)
    diagnostic_frame = pd.DataFrame(diagnostics)
    diagnostic_frame.to_csv(analysis/'belief_action_diagnostics.csv.gz',index=False)
    pd.DataFrame([dict(environment=e['id'],index=e['index'],theta=json.dumps(e['theta']),
        variances=json.dumps(e['variances']),optimal_arm=e['optimal_arm'],top_gap=e['top_gap'])
        for e in cfg['environments']]).to_csv(analysis/'environments.csv',index=False)
    D = np.stack(final_differences)
    assert D.shape==(len(cfg['environments']),cfg['evaluation']['replications'])
    interval = hierarchical_interval(D,cfg['inference']['bootstrap_seed'],cfg['inference']['bootstrap_draws'])
    rng=np.random.default_rng(cfg['inference']['bootstrap_seed']+1)
    fixed=[]
    for _ in range(cfg['inference']['bootstrap_draws']):
        sampled=rng.integers(D.shape[1],size=D.shape)
        fixed.append(np.take_along_axis(D,sampled,axis=1).mean())
    env_mean=D.mean(axis=1)
    env_half=stats.t.ppf(.975,len(D)-1)*env_mean.std(ddof=1)/np.sqrt(len(D))
    seed_frame=pd.DataFrame(rows)
    wide=seed_frame.pivot(index=['environment','replication'],columns='policy')
    failed=wide.late_failure.MPB|wide.late_failure.TS
    paired=wide.regret.MPB-wide.regret.TS
    tail=dict(either_policy_late_failure_pairs=int(failed.sum()),
        late_failure_definition='At most 10% true-optimal choices in the last 2000 decisions.',
        failure_pair_signed_contribution=float(paired[failed].sum()/len(paired)),
        other_pair_signed_contribution=float(paired[~failed].sum()/len(paired)),
        caveat='Outcome-defined descriptive accounting using all 2560 pairs as denominator; no primary comparison excludes any pair.')
    interpretation = dict(status='complete',environments=len(D),paired_replications_per_environment=D.shape[1],
        T=cfg['T'],N=cfg['N'],G=cfg['G'],c=cfg['policies'][0]['c'],sigma_floor=cfg['policies'][0]['sigma_floor'],prior=[0,1,3,2],
        equal_weight_mean_regret_difference=float(D.mean()),hierarchical_95_ci=interval,
        fixed_suite_paired_bootstrap_95_ci=np.quantile(fixed,[.025,.975]).tolist(),
        environment_t_95_ci=[float(env_mean.mean()-env_half),float(env_mean.mean()+env_half)],
        policy_ensemble_means=seed_frame.groupby('policy').regret.mean().to_dict(),
        policy_late_failure_counts=seed_frame.groupby('policy').late_failure.sum().astype(int).to_dict(),
        tail_accounting=tail,
        mean_conclusions=comparison.mean_conclusion.value_counts().to_dict(),
        paired_win_probability=float(np.mean(D<0)),floor_over70_environments=int(comparison.floor_over_70_percent.sum()),
        inference_scope=cfg['inference']['scope'])
    atomic_json(analysis/'interpretation.json',interpretation)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(figures/f'{name}.png',bbox_inches='tight')
        plt.close(fig)
    paths = []
    fig,ax = plt.subplots(2,1,figsize=(10,8),sharex=True)
    for p,name in enumerate(['MPB','TS']):
        x = np.stack(env_means)[:,p,:]
        mean = x.mean(axis=0)
        h = stats.t.ppf(.975,len(x)-1)*x.std(axis=0,ddof=1)/np.sqrt(len(x))
        ax[0].plot(cp,mean,label=name)
        ax[0].fill_between(cp,mean-h,mean+h,alpha=.15)
    x = np.stack(difference_curves)
    h = stats.t.ppf(.975,len(x)-1)*x.std(axis=0,ddof=1)/np.sqrt(len(x))
    ax[1].plot(cp,x.mean(axis=0),color='#7445a5')
    ax[1].fill_between(cp,x.mean(axis=0)-h,x.mean(axis=0)+h,alpha=.2,color='#7445a5')
    ax[1].axhline(0,color='black',lw=.8)
    ax[0].set(ylabel='Mean cumulative pseudo-regret',title='Equal-weight random-environment comparison; pointwise 95% environment-level t intervals')
    ax[0].legend()
    ax[1].set(xlabel='Completed decisions',ylabel='MPB minus TS regret')
    save(fig,'ensemble_trajectories');paths.append('ensemble_trajectories')
    fig,ax = plt.subplots(1,2,figsize=(13,7))
    ax[0].errorbar(comparison.mean_difference,comparison['index'],
        xerr=[comparison.mean_difference-comparison.ci_low,comparison.ci_high-comparison.mean_difference],fmt='o',ms=3)
    ax[0].axvline(0,color='black',lw=.8)
    ax[0].set(xlabel='Paired mean MPB minus TS (95% pointwise CI)',ylabel='Environment index')
    sc = ax[1].scatter(comparison.top_gap,comparison.mean_difference,c=np.log2(comparison.variance_ratio),cmap='coolwarm')
    ax[1].axhline(0,color='black',lw=.8)
    ax[1].set(xlabel='Best versus second-best true mean gap',ylabel='Mean MPB minus TS regret',title='Exploratory association; no causal attribution')
    fig.colorbar(sc,ax=ax[1],label='log2(runner-up / optimal observation variance)')
    save(fig,'per_environment_comparison');paths.append('per_environment_comparison')
    final = np.concatenate(all_regrets)
    fig,ax = plt.subplots(1,2,figsize=(12,4))
    for p,name in enumerate(['MPB','TS']):
        vals = np.sort(final[:,p])
        ax[0].plot(vals,np.arange(1,len(vals)+1)/len(vals),label=name)
    vals = np.sort(D.ravel())
    ax[1].plot(vals,np.arange(1,len(vals)+1)/len(vals))
    ax[1].axvline(0,color='black',lw=.8)
    ax[0].set(xlabel='Final cumulative pseudo-regret',ylabel='ECDF',title=f"Equal-weight mixture of {len(cfg['environments'])} restricted environments")
    ax[0].legend()
    ax[1].set(xlabel='Paired MPB minus TS regret',ylabel='ECDF')
    save(fig,'outcome_distributions');paths.append('outcome_distributions')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for p,name in enumerate(['MPB','TS']):
        sub=summary_frame[summary_frame.policy==name].sort_values('index')
        axes[0].plot(sub['index'],sub.ES90,marker='o',label=name)
        axes[1].plot(sub['index'],sub.late_failure_fraction*100,marker='o',label=name)
    axes[0].set(xlabel='Environment index',ylabel='Mean regret in the worst 10% of runs (ES90)')
    axes[1].set(xlabel='Environment index',ylabel='Severe late-failure runs (%)')
    axes[0].legend();axes[1].legend()
    save(fig,'tails_and_failures');paths.append('tails_and_failures')
    fig,axes=plt.subplots(5,2,figsize=(13,14))
    for ax,env in zip(axes.flat,cfg['environments']):
        final_diag=diagnostic_frame[(diagnostic_frame.environment==env['id'])&(diagnostic_frame.t==cfg['T'])]
        for p,name in enumerate(['MPB','TS']):
            values=final_diag[final_diag.policy==name].sort_values('arm')
            ax.bar(np.arange(env['M'])+(p-.5)*.35,values.mean_pulls/cfg['T'],width=.35,label=name)
        ax.set(title=f"Environment {env['index']}; optimal arm {env['optimal_arm']}",xlabel='Physical arm',ylabel='Mean final pull fraction')
    axes.flat[0].legend()
    save(fig,'all_environment_allocations');paths.append('all_environment_allocations')
    for page in range((len(cfg['environments'])+9)//10):
        fig,axes = plt.subplots(5,2,figsize=(13,15))
        for ax,env in zip(axes.flat,cfg['environments'][page*10:(page+1)*10]):
            for name in ['MPB','TS']:
                frame = curve_frame[(curve_frame.environment==env['id'])&(curve_frame.policy==name)]
                ax.plot(frame.t,frame['mean'],label=name)
                ax.fill_between(frame.t,frame.ci_low,frame.ci_high,alpha=.15)
            ax.set(title=f"Environment {env['index']}; top gap {env['top_gap']:.4f}",xlabel='Decisions',ylabel='Mean regret')
        axes.flat[0].legend()
        name=f'all_environment_curves_{page+1}'
        save(fig,name);paths.append(name)
    selected = [int(comparison.mean_difference.idxmin()),int(comparison.mean_difference.idxmax())]
    for choice in selected:
        env = cfg['environments'][choice]
        fig,axes = plt.subplots(3,2,figsize=(13,12))
        for p,name in enumerate(['MPB','TS']):
            ex = example_data[env['id']][p]
            for arm in range(10):
                axes[0,p].plot(cp,ex['counts'][:,arm],label=f'{arm}'+(' *' if arm==env['optimal_arm'] else ''))
                axes[1,p].plot(cp,ex['states'][:,0,arm])
                axes[1,p].axhline(env['theta'][arm],lw=.5,alpha=.25)
                axes[2,p].plot(cp,ex['uncertainty'][:,arm])
            axes[0,p].set(title=f'{name}, environment {env["index"]}, replication 0',ylabel='Cumulative arm pulls')
            axes[1,p].set(ylabel='Posterior means; true means faint')
            axes[2,p].set(ylabel='Posterior mean uncertainty',xlabel='Completed decisions',yscale='log')
        axes[0,0].legend(ncol=5,fontsize=7)
        name=f'mechanism_environment_{env["index"]}'
        save(fig,name);paths.append(name)
        ex = example_data[env['id']][0]
        fig,axes = plt.subplots(3,1,figsize=(11,10),sharex=True)
        axes[0].plot(cp,ex['Z']);axes[0].axhline(.625,color='gray',ls='--');axes[0].set(ylabel='Shared Z(k)')
        for arm in range(10):
            axes[1].plot(cp,ex['gamma'][:,arm])
            axes[2].plot(cp,ex['bonus'][:,arm])
        axes[1].set(ylabel='Adaptive gamma_i')
        axes[2].set(ylabel='Exploration bonus',xlabel='Completed decisions')
        name=f'bonus_environment_{env["index"]}'
        save(fig,name);paths.append(name)
    text = (f"The equal-weight mean MPB-minus-TS final pseudo-regret is {D.mean():.3f}, "
        f"with hierarchical 95% interval [{interval[0]:.3f}, {interval[1]:.3f}]. "
        f"Holm-adjusted per-environment mean conclusions: {interpretation['mean_conclusions']}. "
        "Negative differences favor MPB. Mean, median and tail rankings should be read together. "
        f"Severe late-failure counts: {interpretation['policy_late_failure_counts']}. "
        f"The failure-pair and remaining-pair signed contributions to the full mean difference are {tail['failure_pair_signed_contribution']:.3f} and {tail['other_pair_signed_contribution']:.3f}. These are descriptive outcome-defined groups, not causal effects. "
        "Ten independent environments limit population precision; the sampling law preserves a uniform optimal variance and conditionally draws two noisier runners-up. Earlier results were used to motivate this population, so unrestricted superiority is not tested. "
        "All ten prespecified draws are retained. This regime was motivated by prior results, with no new tuning. The displayed mechanism examples use replication zero from the "
        "environments with the lowest and highest observed mean differences; they are selected diagnostics. "
        "Recovery is checkpoint resolved and censored at T. A logical follow-up is a fresh controlled comparison "
        "of the gap/variance configurations associated with the strongest differences, retaining the frozen policy.")
    (analysis/'interpretation.txt').write_text(text+'\n')
    sections = [('Setup and reproducibility',f'<pre>{html.escape(json.dumps({k:cfg[k] for k in ["T","N","G","generation","prior","policies","formulation","inference"]},indent=2))}</pre>'),
        ('Performance and statistical comparisons',comparison.to_html(index=False)),
        ('Outcome distributions, tails and computational cost',summary_frame.to_html(index=False)),
        ('Interpretation and next experiment',f'<p>{html.escape(text)}</p>')]
    body = ''.join(f'<h2>{title}</h2>{content}' for title,content in sections)
    body += ''.join(f'<h2>{name.replace("_"," ")}</h2><img src="figures/{name}.png" style="max-width:100%">' for name in paths)
    (analysis/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>NIG random environments</title>'
        '<style>body{font:15px system-ui;max-width:1300px;margin:40px auto}table{font-size:11px}pre{white-space:pre-wrap}</style>'
        '<h1>Ten fresh NIG environments: optimum quieter than both runners-up</h1>'+body)
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell('# Ten fresh NIG environments: optimum quieter than both runners-up\n\nProspective evaluation of frozen G20/c1 MPB versus TS in the specified restricted population. Every saved pair was independently replayed before analysis.'),
        nbformat.v4.new_code_cell('from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image\n'
            f'analysis = Path({str(analysis)!r})\nprotocol = json.loads((analysis.parent/"protocol.json").read_text())\n'
            'display({k:protocol[k] for k in ["T","N","G","generation","prior","policies","formulation","inference"]})')]
    for title,file in [('Performance and paired statistical comparisons','paired_comparisons.csv'),
                       ('Outcome distributions, tails, allocations, failures and cost','policy_summary.csv')]:
        nb.cells += [nbformat.v4.new_markdown_cell('## '+title),
            nbformat.v4.new_code_cell(f'display(pd.read_csv(analysis/{file!r}))')]
    nb.cells += [nbformat.v4.new_markdown_cell('## Ensemble uncertainty and tail accounting'),
        nbformat.v4.new_code_cell('display(json.loads((analysis/"interpretation.json").read_text()))')]
    nb.cells += [nbformat.v4.new_markdown_cell('## Action and belief evolution\n\nAll arms and checkpoints are available below; action fractions describe intervals between checkpoints. Native optimized plans are retained only at saved checkpoints. No intervening plans are imputed.'),
        nbformat.v4.new_code_cell('diagnostics = pd.read_csv(analysis/"belief_action_diagnostics.csv.gz")\ndisplay(diagnostics.head(30))'),
        nbformat.v4.new_markdown_cell('## Regret trajectories, distributions and mechanism diagnostics\n\nEnsemble curve bands are pointwise environment-level t intervals; final ensemble inference uses the hierarchical bootstrap. Per-environment bands are paired-run pointwise summaries. The strongest favorable and unfavorable environments are selected for mechanism inspection, with replication zero fixed within each.')]
    for name in paths:
        nb.cells.append(nbformat.v4.new_code_cell(f'display(Image(filename=str(analysis/"figures/{name}.png")))'))
    nb.cells += [nbformat.v4.new_markdown_cell('## Interpretation and next experiment'),
        nbformat.v4.new_code_cell('print((analysis/"interpretation.txt").read_text())\ndisplay(json.loads((analysis/"interpretation.json").read_text()))')]
    nb.metadata.kernelspec = dict(name='python3',display_name='Python 3',language='python')
    NotebookClient(nb,timeout=120,kernel_name='python3').execute(cwd=str(out))
    nbformat.write(nb,analysis/'report.ipynb')
    atomic_json(analysis/'completion.json',dict(status='complete',protocol_sha256=fingerprint(cfg),
        verified_pairs=int(D.size),figures=len(paths),notebook_executed=True))
    return interpretation
