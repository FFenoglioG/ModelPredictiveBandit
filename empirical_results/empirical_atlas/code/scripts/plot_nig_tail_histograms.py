"""Central and full-tail NIG histograms from saved paired evaluation runs.

Retrospective display anchors: Delta=.05 (matching the BB illustration),
the two reciprocal ratio endpoints and equal variance. No effect ranking,
simulation, retuning, pooling across environments or seed exclusion.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/nig-tail-histograms-mpl')
os.environ.setdefault('MPLBACKEND','Agg')
import argparse
from html import escape
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from mpb.investigation.nig_article_study import atomic_json,digest,fingerprint,verify_frozen
from mpb.investigation.nig_fixed_optimal_grid81 import DEFAULT
from mpb.investigation.nig_grid81_retuning import open_raw
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.investigation.nig_depth_variance_report import es90


def main(study=DEFAULT):
    study=Path(study);cfg=verify_frozen(study);A=study/'analysis';dest=A/'tail_histograms';dest.mkdir(exist_ok=True)
    selection=json.loads((study/'selection.json').read_text());chosen=selection['selected'];T=cfg['T'];R=cfg['evaluation']['replications']
    assert cfg['grid']['construction']=='fixed_optimal' and T==20000 and R==1024
    completion=json.loads((A/'completion.json').read_text())
    assert completion['all_raw_hashes_verified'] and completion['all_replication_ids_verified']
    source_inputs=[study/'protocol.json',study/'selection.json',A/'regret_samples.npz',A/'summary.csv',A/'completion.json']
    hashes={str(p.relative_to(study)):digest(p) for p in source_inputs}
    with np.load(A/'regret_samples.npz',allow_pickle=False) as z:
        all_ids=z['environment_ids'].tolist();policies=z['policies'].tolist();times=z['times']
        samples=z['regret'][:,:,:,np.flatnonzero(times==T)[0]]
    ps=[policies.index(chosen['name']),policies.index('TS')]
    assert policies==[p['name'] for p in selection['evaluation_specs']]
    gap=.05;cap=T*gap;width=5.;edges=np.arange(0,cap+width,width)
    anchors=[('rho1over9',1/9,'1/9','Optimal arm noisier'),('rho1',1.,'1','Equal variances'),('rho9',9.,'9','Inferior arm noisier')]
    summary=pd.read_csv(A/'summary.csv').set_index(['environment','policy','T'])
    cases=[];raw_hashes={};seed_rows=[]
    for tag,rho,rho_label,description in anchors:
        env=next(e for e in cfg['environments'] if np.isclose(e['gap'],gap) and np.isclose(e['rho'],rho))
        e=all_ids.index(env['id']);values=samples[e][:,ps];late=np.zeros((R,2));regrets=np.zeros((R,2));seen=[]
        with np.load(A/'contexts'/env['id']/'samples.npz') as z: saved_late=z['late'][:,ps,-1]
        for raw in sorted((study/'evaluation/raw'/env['id']).glob('*.npz.zst')):
            receipt=receipt_read(raw.with_suffix('.json.gz'));raw_hashes[str(raw.relative_to(study))]=digest(raw)
            assert receipt['raw_sha256']==raw_hashes[str(raw.relative_to(study))]
            assert receipt['protocol_sha256']==fingerprint(cfg) and receipt['selection_sha256']==hashes['selection.json']
            assert receipt['specs']==selection['evaluation_specs'] and receipt['replay_verified'] and receipt['bytes_verified']
            with open_raw(raw) as z:
                refs={str(k):int(v) for k,v in zip(z['_names'],z['_references'])};cache={}
                def get(name):
                    i=refs[name]
                    if i not in cache:cache[i]=z[f'a{i}']
                    return cache[i]
                reps=get('replication_ids');seen.extend(reps.tolist())
                for p,q in enumerate(ps):
                    actions=np.unpackbits(get(f'p{q}_action_bits'),count=T,axis=1,bitorder='little')
                    n2=actions.sum(axis=1)
                    np.testing.assert_array_equal(n2,get(f'p{q}_counts')[:,-1,1])
                    regrets[reps,p]=gap*n2;late[reps,p]=(actions[:,-2000:]==0).mean(axis=1)
                    np.testing.assert_allclose(regrets[reps,p],get('final_regret')[:,q],rtol=0,atol=1e-10)
        assert sorted(seen)==list(range(R))
        np.testing.assert_allclose(regrets,values,rtol=0,atol=1e-10)
        np.testing.assert_allclose(late,saved_late,rtol=0,atol=1e-12)
        assert np.all((values>=0)&(values<=cap))
        counts=np.stack([np.histogram(values[:,p],bins=edges)[0] for p in range(2)])
        np.testing.assert_array_equal(counts.sum(axis=1),[R,R])
        cases.append(dict(tag=tag,rho=rho,rho_label=rho_label,description=description,env=env,values=values,late=late,counts=counts,probabilities=counts/R))
        print(f'Checked all {R} paired action histories for gap .05, rho {rho_label}',flush=True)
    # Same zoom for every policy and all three anchors, covering >=90% each.
    central_max=min(cap,float(25*np.ceil(max(np.quantile(c['values'][:,p],.9) for c in cases for p in range(2))/25)))
    central_upper=max(c['probabilities'][:,edges[:-1]<central_max].max() for c in cases)*1.18
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    stats=[];outputs=[]
    for case in cases:
        folder=dest/case['tag'];folder.mkdir(exist_ok=True);case_stats=[]
        for p,policy in enumerate([chosen['name'],'TS']):
            x=case['values'][:,p];s=summary.loc[(case['env']['id'],policy,T)];failures=case['late'][:,p]<=.1
            np.testing.assert_allclose([x.mean(),np.median(x),np.quantile(x,.9),np.quantile(x,.95),es90(x),failures.mean()],
                [s.mean_regret,s.median_regret,s.q90,s.q95,s.ES90,s.late_failure_probability],rtol=0,atol=1e-10)
            row=dict(environment=case['env']['id'],gap=gap,rho=case['rho'],policy=policy,n=R,
                mean=float(x.mean()),median=float(np.median(x)),q90=float(np.quantile(x,.9)),q95=float(np.quantile(x,.95)),ES90=float(es90(x)),maximum=float(x.max()),
                central_max=central_max,outside_central_view_count=int((x>central_max).sum()),late_failure_count=int(failures.sum()),late_failure_rate=float(failures.mean()))
            stats.append(row);case_stats.append(row)
            for rep in range(R):seed_rows.append(dict(environment=case['env']['id'],gap=gap,rho=case['rho'],policy=policy,replication=rep,regret=float(x[rep]),late_optimal_fraction=float(case['late'][rep,p]),late_failure=bool(failures[rep])))
        pd.DataFrame(case_stats).to_csv(folder/'distribution_summary.csv',index=False)
        pd.DataFrame(dict(bin_left=edges[:-1],bin_right=edges[1:],MPB_count=case['counts'][0],TS_count=case['counts'][1],MPB_probability=case['probabilities'][0],TS_probability=case['probabilities'][1])).to_csv(folder/'histogram_bins.csv',index=False)
        colors=['#24699b','#cf742e'];labels=['MPB','Thompson Sampling']
        fig,axes=plt.subplots(2,2,figsize=(11.6,7.8),layout='constrained')
        for p,label in enumerate(labels):
            for row in range(2):
                ax=axes[row,p];prob=case['probabilities'][p];visible=prob>0
                ax.bar(edges[:-1][visible],prob[visible],width=width,align='edge',color=colors[p],alpha=.55,edgecolor='white',linewidth=.3)
                if row==0:ax.stairs(prob,edges,color=colors[p],lw=1.)
                ax.axvline(case_stats[p]['mean'],color='#a73337',lw=1.8,label=f'Mean = {case_stats[p]["mean"]:.2f}',zorder=4)
                ax.axvline(case_stats[p]['median'],color='#252525',lw=1.6,ls='--',label=f'Median = {case_stats[p]["median"]:.2f}',zorder=4)
                ax.set_xlabel('Final cumulative pseudo-regret');ax.set_ylabel('Replications per bin');ax.grid(axis='y',alpha=.15)
                if row==0:
                    ax.set_xlim(0,central_max);ax.set_ylim(0,central_upper);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                    ax.set_title(f'{"AB"[p]}  {label}: central outcomes',loc='left',fontweight='bold',fontsize=11);ax.legend(loc='upper right',fontsize=9,framealpha=.95)
                else:
                    ax.set_xlim(0,cap);ax.set_yscale('log');ax.set_ylim(.5/R,.5);ax.minorticks_off()
                    ax.set_yticks([.001,.003,.01,.03,.1,.3],['0.1%','0.3%','1%','3%','10%','30%']);ax.set_xticks(np.arange(0,cap+1,200))
                    ax.set_title(f'{"CD"[p]}  {label}: full range, log frequency',loc='left',fontweight='bold',fontsize=10.5)
                    ax.text(.97,.95,f'Late failures: {case_stats[p]["late_failure_count"]}/{R:,} ({100*case_stats[p]["late_failure_rate"]:.2f}%)\nMaximum regret: {case_stats[p]["maximum"]:.2f}',
                        transform=ax.transAxes,ha='right',va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.94,pad=4))
        fig.suptitle(f'NIG regret distributions: Δ=0.05, (σ₁², σ₂²)=(1, {case["rho_label"]})\n'
            f'N={chosen["N"]}, c={chosen["c"]:g}, σ\u0332={chosen["sigma_floor"]:g}, G={chosen["G"]}/arm, T={T:,}; {R:,} paired replications',fontsize=12.5)
        fig.supxlabel(f'Common bins of width {width:g}; frequencies and mean/median lines use all {R:,} runs.\n'
            f'Top panels zoom to regret ≤ {central_max:g}; bottom panels retain the entire possible range [0, {cap:g}].',fontsize=8.5)
        fig.canvas.draw();fig.set_layout_engine('none')
        for name,dpi in [('nig_tail_histogram_preview.png',120),('nig_tail_histogram.png',240)]:fig.savefig(folder/name,dpi=dpi,bbox_inches='tight')
        fig.savefig(folder/'nig_tail_histogram.svg',bbox_inches='tight');plt.close(fig)
        caption=(f'Empirical final cumulative pseudo-regret distributions for NIG MPB and TS at Delta=.05, theta=(.025,-.025), variances=(1,{case["rho"]:g}), '
            f'N={chosen["N"]}, c={chosen["c"]:g}, sigma_floor={chosen["sigma_floor"]:g}, G={chosen["G"]} observations per arm, T={T}, and {R} fresh paired evaluation replications. '
            'Both policies share independent NIG(0,1,3,2) priors across arms; MPB warm-up counts in T and regret, and TS has no forced warm-up. '
            f'Common bin width {width:g}; all histograms use counts/{R}, without renormalizing the central zoom. The upper row shows [0,{central_max:g}], the same zoom for all three anchors and policies, '
            'chosen as the maximum policy/cell 90th percentile rounded up to a multiple of 25. '
            f'The lower row uses logarithmic frequencies and the complete possible support [0,T*Delta]=[0,{cap:g}]. Empty bins are omitted on the log axis. '
            'Red solid lines are complete-distribution means; black dashed lines are complete-distribution medians. '
            'Late failure means at most 10% optimal pulls in the final 2000 decisions. '
            'Retrospective illustrative anchors use the BB example gap and the two reciprocal ratio endpoints plus the equal-variance control. All anchors and all seeds are retained; '
            'these are cell-specific distributions, not pooled or representative grid-wide distributions. No new simulations, tuning or seed selection.')
        (folder/'caption.txt').write_text(caption+'\n')
        outputs.append(dict(folder=case['tag'],environment=case['env']['id'],rho=case['rho'],description=case['description'],caption=caption))
    pd.DataFrame(stats).to_csv(dest/'distribution_summary.csv',index=False)
    pd.DataFrame(seed_rows).to_csv(dest/'paired_seed_outcomes.csv.gz',index=False)
    shutil.copy2(Path(__file__),dest/'plot_source.py')
    html=['<!doctype html><meta charset="utf-8"><title>NIG central outcomes and tails</title>',
        '<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 22px;line-height:1.5;color:#172331}img{max-width:100%}table{border-collapse:collapse;font-size:12px;display:block;overflow:auto}td,th{padding:6px;border-bottom:1px solid #ddd}</style>',
        '<h1>NIG regret distributions: central outcomes and full tails</h1>',
        '<p>Delta=.05, matching the BB illustration. Fixed optimal-arm variance (1,rho), with reciprocal ratio endpoints and an equal-variance control. '
        'All examples use the completed primary N=2 study, fixed c/floor/G, and all 1024 paired evaluation replications.</p>',
        '<p>All figures share bin width 5, central range [0,'+f'{central_max:g}'+'] and full range [0,1000]. Frequencies remain unconditional after zooming. '
        'These retrospective anchors illustrate the distributions of specific environments; no new simulation, tuning or outcome-based ranking was performed.</p>']
    for item in outputs:
        folder=item['folder'];html+=['<h2>'+escape(item['description'])+' (rho='+f'{item["rho"]:.6g}'+')</h2>',
            '<img src="'+folder+'/nig_tail_histogram_preview.png">',
            '<p><a href="'+folder+'/nig_tail_histogram.png">Full-size PNG</a> · <a href="'+folder+'/nig_tail_histogram.svg">SVG</a> · <a href="'+folder+'/histogram_bins.csv">Bins and frequencies</a></p>',
            '<p>'+escape(item['caption'])+'</p>']
    html+=['<h2>Verified distribution summaries</h2>',pd.DataFrame(stats).round(4).to_html(index=False),'<p><a href="paired_seed_outcomes.csv.gz">All paired seed outcomes</a> · <a href="distribution_summary.csv">Summary CSV</a> · <a href="../report.html">Full study</a></p>']
    (dest/'report.html').write_text('\n'.join(html))
    assert hashes=={str(p.relative_to(study)):digest(p) for p in source_inputs}
    artifacts={str(p.relative_to(dest)):digest(p) for p in dest.rglob('*') if p.is_file() and p.name!='provenance.json'}
    atomic_json(dest/'provenance.json',dict(status='complete',new_simulations=0,new_policy_selection=False,study=str(study),selected=chosen,
        gap=gap,ratio_anchors=[x[1] for x in anchors],selection='Retrospective fixed gap matching the BB illustration, reciprocal ratio endpoints and unity; no ranking by outcomes. All three anchors and all seeds retained.',
        replications_per_cell=R,bin_width=width,central_range=[0,central_max],full_range=[0,cap],
        frequency='Counts divided by all 1024 replications per common bin; central zoom is not renormalized.',
        checks='All selected raw-block hashes verified. Saved actions reproduce terminal regrets, pull counts and late-failure rates; moments and ES90 match saved summaries; each histogram sums to 1024.',
        input_sha256=hashes,raw_sha256=raw_hashes,artifact_sha256=artifacts,source_sha256=digest(Path(__file__))))
    path=A/'report.html';text=path.read_text();marker='<!-- NIG_TAIL_HISTOGRAMS -->'
    if marker not in text:path.write_text(text+'\n'+marker+'<h2>Central outcomes and full tails</h2><p><a href="tail_histograms/report.html">Verified NIG histograms at gap .05, rho 1/9, 1 and 9; full-size PNGs, vector figures and seed-level data</a></p>')
    print(json.dumps(dict(status='complete',report=str(dest/'report.html'),central_max=central_max,statistics=stats)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,default=DEFAULT)
    main(p.parse_args().study)
