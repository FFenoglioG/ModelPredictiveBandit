"""Generate study tables, plot and analysis notebook from saved paired simulations."""
import json
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/depth-pilot-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run import OUT, ROOT, FIELDS, WITNESS, T, MASTER, design, extract, validate
from shared_prior import design_shared, STAGES

def read_ids(file):return json.loads((OUT/file).read_text())

def summarize(e,stage,m):
    ct,w=extract(e,stage)
    R=len(ct)
    gap=e['means'][0]-e['means'][1]
    result=ct[:,:,-1]*gap
    d=(ct[:,0,-1]-ct[:,1,-1])*gap
    se=d.std(ddof=1)/np.sqrt(R)
    crit=student.ppf(1-.025/m,R-1)
    divergent=np.isfinite(w[:,0])
    # Zero empirical variance is described as observed identity, without a zero-width population interval.
    half=crit*se if se>0 else np.nan
    row=dict(id=e['id'],family=e['family'],design=e['label'],orientation=e.get('orientation',''),phase=stage,G=e['G'],gap=gap,
        mean_arm0=e['means'][0],mean_arm1=e['means'][1],var0=e['variances'][0],var1=e['variances'][1],
        prior0=e['prior'][0],prior1=e['prior'][1],prior_mass=e['mass'],replications=R,
        strict_runs=int(divergent.sum()),unique_first=int((w[:,2]==1).sum()),first_toward_optimal=int((w[:,1]==1).sum()),
        median_first_round=np.nanmedian(w[:,0]) if divergent.any() else np.nan,
        n1=result[:,0].mean(),n2=result[:,1].mean(),benefit=d.mean(),lo=d.mean()-half,hi=d.mean()+half,
        percent=100*d.mean()/result[:,0].mean(),wins=int((d>0).sum()),losses=int((d<0).sum()),ties=int((d==0).sum()),
        max_benefit=d.max(),worst_benefit=d.min(),without_largest=np.mean(np.delete(d,np.argmax(d))),
        median1=np.median(result[:,0]),median2=np.median(result[:,1]),p95_1=np.quantile(result[:,0],.95),
        p95_2=np.quantile(result[:,1],.95),fail1=np.sum(ct[:,0,3]>=1800),fail2=np.sum(ct[:,1,3]>=1800))
    for j,h in [(4,500),(5,2000),(6,10000)]:row[f'benefit_t{h}']=gap*(ct[:,0,j]-ct[:,1,j]).mean()
    if 'confirm' in stage:
        rng=np.random.default_rng([MASTER,81,e['id']])
        boots=np.concatenate([d[rng.integers(R,size=(100,R))].mean(axis=-1) for _ in range(120)])
        row['boot_lo'],row['boot_hi']=np.quantile(boots,[.025,.975]) if se else [np.nan,np.nan]
    return row

def check_witness(e,stage,rows):
    """Independently regenerate empirical and posterior statistics from reward-stack prefixes."""
    ct,w=extract(e,stage)
    bb=e['family']=='BB'
    from mpb.bb.exact_n2 import solve_exact_n2 as bb_reference
    from mpb.nig.exact_n2 import solve_exact_n2 as nig_reference
    for rep in np.flatnonzero(w[:,2]==1)[:20]:
        x=dict(zip(WITNESS,w[rep]))
        n=np.rint(w[rep,9:11]-e['mass']).astype(int)
        rng=np.random.default_rng([MASTER,STAGES[stage][0],e['id'],int(rep),0])
        bank=(rng.random((T,2))<e['means'] if bb else rng.normal(e['means'],np.sqrt(e['variances']),(T,2)))
        emp=np.array([bank[:n[i],i].mean() for i in [0,1]])
        mass=n+e['mass']
        mu=(np.array(e['prior'])*e['mass']+n*emp)/mass
        np.testing.assert_allclose(mu,w[rep,7:9],atol=2e-12)
        np.testing.assert_allclose(emp,w[rep,11:13],atol=2e-12)
        C=e['c']*np.sqrt(np.log(n.sum()+2))
        if not bb:
            postbeta=2+.5*np.array([((bank[:n[i],i]-emp[i])**2).sum() for i in [0,1]])+.5*e['mass']*n/mass*(emp-e['prior'])**2
            sd=np.sqrt(postbeta/(2+n/2))
            if abs(mu[0]-mu[1])>1e-12:C*=max(e['floor'],sd[np.argmax(mu)])
            else:C=x['C'] # Real-round leader tie convention is already recorded.
        np.testing.assert_allclose(C,x['C'],atol=2e-12)
        ref=(bb_reference(mu*mass,(1-mu)*mass,emp,C) if bb else nig_reference(mu,mass,emp,C))
        np.testing.assert_allclose(ref.objective,max(x['value0'],x['value1']),atol=1e-11,rtol=1e-12)
        arm=int(x['n1_arm']); assert np.argmax(ref.allocations[0])==1-arm
        assert x[f'value{1-arm}']>x[f'value{arm}']+1e-10
        rows.append(dict(id=e['id'],rep=int(rep),**x))

def plot(frame):
    fig,ax=plt.subplots(figsize=(9, max(3.9,.45*len(frame)+1.4)),layout='constrained')
    labels=[]
    for y,r in enumerate(frame.itertuples()):
        label=f'{r.family}   G={r.G}   ·   '
        if r.design=='paper':label+='paper BB midpoint 0.875'
        elif r.design=='shared_prior':label+=f'shared prior, means {r.mean_arm0:g}, {r.mean_arm1:g}'
        else:label+=('underestimated better arm' if r.orientation=='underestimated_best' else 'reversed priors')
        labels.append(label)
        color='#15635c' if r.benefit>0 else '#97492e'
        if np.isfinite(r.lo):
            ax.errorbar(r.benefit,y,xerr=[[r.benefit-r.lo],[r.hi-r.benefit]],fmt='o',ms=5,capsize=3,color=color)
        else:ax.scatter(0,y,facecolors='none',edgecolors='#666',s=30)
    ax.axvline(0,color='#939393',lw=.8)
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.set_xlabel('Mean cumulative pseudo-regret saved by strict two-step planning')
    ax.set_title('Independent follow-up at 20,000 pulls',loc='left')
    fig.supxlabel('4,096 pairs per row. Intervals are adjusted across all follow-ups. Open circles denote identical paired endpoints.',fontsize=9)
    ax.spines[['top','right','left']].set_visible(False)
    fig.savefig(OUT/'confirmation.png',dpi=155)
    plt.close(fig)

def notebook(report):
    import base64
    def md(s):return dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True))
    def code(src):
        env={'pd':pd}
        body=src.replace('from IPython.display import display, Image','from IPython.display import Image')
        outs=[]
        from IPython.display import Image
        def display(val):
            d={'image/png':base64.b64encode(val.data).decode()} if isinstance(val,Image) else {'text/html':val._repr_html_(),'text/plain':str(val)}
            outs.append(dict(output_type='display_data',metadata={},data=d))
        env['display']=display
        exec(body,env)
        return dict(cell_type='code',execution_count=1+len([c for c in cells if c['cell_type']=='code']),source=src.splitlines(keepends=True),metadata={},outputs=outs)
    cells=[md('# When does a second planning step strictly change the first arm?\nBoth policies use the same reward stacks, labels, priors and warm-up. The one-step policy maximizes the current optimistic index. The two-step policy keeps that action if its half of the first-stage simplex contains an optimum within 1e-10 relative/absolute tolerance. Both use the paper’s exploration settings. Each decision horizon is 20,000. The primary metric is the unconditional mean of paired cumulative pseudo-regret differences, N=1 minus N=2.'),
        md('## Search and held-out selection\nThe initial 170 environments combine the 62 paper environments with targeted prior errors. The 86 supplementary environments change reward distributions alone. Pilot draws (128 and 256 per cell respectively) and the 4,096-pair confirmations use separate seed namespaces. Study definitions, selection rules and full results are provided in protocol.json, shared_protocol.json, paper_control_rule.txt and screen.csv.')]
    cells.append(code("from IPython.display import display, Image\ndisplay(Image(filename='confirmation.png'))"))
    cells.append(md('## Paired performance and strict first divergences\nPositive benefit favors N=2. Values lo and hi are simultaneous 95% Bonferroni-adjusted paired t intervals. Empty bounds indicate zero observed variation.'))
    cells.append(code("import pandas as pd\nfrom IPython.display import display\na=pd.read_csv('confirm.csv')\ndisplay(a[['id','family','G','prior0','prior1','mean_arm0','mean_arm1','unique_first','n1','n2','benefit','lo','hi','wins','losses']])".replace('from IPython.display import display\n','')))
    cells.append(md('## Independently checked first-reversal examples\nValues are the maxima over plans that can execute each arm first, including 50/50 first allocations. The check regenerates each reward-stack prefix and compares the winning value and action against the existing whole-simplex solver.'))
    cells.append(code("import pandas as pd\nw=pd.read_csv('witnesses.csv').groupby('id').head(1)\ndisplay(w[['id','round','index0','index1','value0','value1','emp0','emp1']])"))
    cells.append(md('## Interpretation\n'+report))
    (OUT/'analysis.ipynb').write_text(json.dumps(dict(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},nbformat=4,nbformat_minor=4),indent=1))

if __name__=='__main__':
    os.chdir(OUT)
    initial=design(); shared=design_shared()
    all_cases={e['id']:e for e in initial+shared}
    ids=read_ids('selection.json')+read_ids('paper_selection.json')+read_ids('shared_selection.json')
    screen=pd.DataFrame([summarize(e,phase,1) for phase,cases in [('screen',initial),('shared_screen',shared)] for e in cases])
    screen.to_csv(OUT/'screen.csv',index=False)
    confirmed=[];witnesses=[]
    for eid in ids:
        e=all_cases[eid]; stage='shared_confirm' if eid>=500 else 'confirm'
        confirmed.append(summarize(e,stage,len(ids)))
        check_witness(e,stage,witnesses)
    frame=pd.DataFrame(confirmed)
    frame.to_csv(OUT/'confirm.csv',index=False)
    pd.DataFrame(witnesses).to_csv(OUT/'witnesses.csv',index=False)
    plot(frame)
    results=frame[frame.lo>0]
    detail=[]
    for r in results.itertuples():
        detail.append(f'{r.family}, G={r.G}, arm means ({r.mean_arm0:g}, {r.mean_arm1:g}) and prior centers ({r.prior0:.4g}, {r.prior1:.4g}): two-step planning saved {r.benefit:.3f} regret units on average ({r.percent:.2f}%).')
    report='\n\n'.join(detail)+f'\n\n{len(results)} of {len(ids)} held-out comparisons had a positive lower simultaneous interval. Results depend on the reward laws and the prior settings tested. The frequency of strict switches does not determine the size or direction of the regret effect.'
    if (OUT/'location_result.json').exists():
        loc=json.loads((OUT/'location_result.json').read_text())
        r0,r10=loc['benefit_by_center']
        s0,s10=loc['strict_runs_by_center']
        lo,hi=loc['ci']
        report+=(f'\n\nIn a fresh matched location control (4,096 pairs, gap 0.05, variances 0.09 and 0.01), shifting the center from 0 to 10 changed mean regret saved from {r0:.3f} to {r10:.3f}. The paired location-by-depth contrast was {loc["interaction"]:.3f}, 95% CI [{lo:.3f}, {hi:.3f}]. Strict first switches occurred in {s0} and {s10} runs respectively. All four policies shared each reward-noise stack and randomized labeling.')
    (OUT/'findings.txt').write_text(report+'\n')
    notebook(report)
    print(frame[['id','family','G','unique_first','strict_runs','n1','n2','benefit','lo','hi','percent','wins','losses']].round(5).to_string(index=False))
