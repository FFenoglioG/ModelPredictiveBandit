"""Gap and variance-ratio profiles from the saved fixed-optimal evaluation.

No simulation or policy selection. Each point equally weights the nine cells
on the other axis. Bands resample paired replications independently within
each fixed environment; median profiles average cell marginal-median effects.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/nig-fixed-optimal-axis-profiles-mpl')
os.environ.setdefault('MPLBACKEND','Agg')

import argparse
from html import escape
import json
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mpb.investigation.nig_article_study import atomic_json,digest,verify_frozen
from mpb.investigation.nig_fixed_optimal_grid81 import DEFAULT


def main(out,draws=2000):
    out=Path(out);cfg=verify_frozen(out);A=out/'analysis'
    selection=json.loads((out/'selection.json').read_text())
    assert json.loads((out/'campaign.json').read_text())['status']=='complete'
    assert cfg['grid']['construction']=='fixed_optimal'
    dest=A/'axis_profiles';dest.mkdir(exist_ok=True)
    inputs=[out/'protocol.json',out/'selection.json',A/'regret_samples.npz',A/'map_cells.csv',A/'scale_diagnostics.csv',A/'summary.csv']
    with np.load(A/'regret_samples.npz',allow_pickle=False) as z:
        env_ids=z['environment_ids'].tolist();policies=z['policies'].tolist()
        times=z['times'];values=z['regret'][:,:,:,np.flatnonzero(times==cfg['T'])[0]]
    assert env_ids==cfg['evaluation_ids'] and values.shape[:2]==(81,cfg['evaluation']['replications'])
    metadata=pd.DataFrame(cfg['environments']).set_index('id').loc[env_ids]
    selected=selection['selected'];reference=selection['reference'];specs=[selected,reference]
    assert selected['name']!=reference['name']
    labels=[f'Tuned MPB: c={selected["c"]:g}, G={selected["G"]}',
            f'Reference MPB: c={reference["c"]:g}, G={reference["G"]}']
    colors=['#24699b','#ad6029'];indices=[policies.index(p['name']) for p in specs];ts=policies.index('TS')
    diagnostics=pd.read_csv(A/'scale_diagnostics.csv',usecols=['environment','replication','policy','exact_floor_binding'])
    binding=[]
    for spec in specs:
        frame=diagnostics[diagnostics.policy==spec['name']].pivot(index='environment',columns='replication',values='exact_floor_binding')
        binding.append(frame.reindex(index=env_ids,columns=range(values.shape[1])).to_numpy())
    binding=np.stack(binding,axis=2)
    assert np.isfinite(binding).all() and np.all((binding>=0)&(binding<=1))
    # Cell effects, not pooled medians or medians of paired differences.
    point=np.empty((81,2,3))
    for p,index in enumerate(indices):
        point[:,p,0]=(values[:,:,index]-values[:,:,ts]).mean(axis=1)
        point[:,p,1]=np.median(values[:,:,index],axis=1)-np.median(values[:,:,ts],axis=1)
        point[:,p,2]=100*binding[:,:,p].mean(axis=1)
    table=pd.read_csv(A/'map_cells.csv').set_index('environment').loc[env_ids]
    np.testing.assert_allclose(point[:,0,0],table.mean_difference,atol=1e-10)
    np.testing.assert_allclose(point[:,0,1],table.marginal_median_difference,atol=1e-10)
    np.testing.assert_allclose(point[:,0,2],100*table.MPB_floor_binding,atol=1e-10)
    summary=pd.read_csv(A/'summary.csv')
    for p,spec in enumerate(specs):
        ss=summary[(summary.policy==spec['name'])&(summary['T']==cfg['T'])].set_index('environment').loc[env_ids]
        np.testing.assert_allclose(point[:,p,2],100*ss.floor_binding,atol=1e-10)
    axes_keys=['gap','rho'];groups={key:[np.flatnonzero(np.isclose(metadata[key],x)) for x in cfg['grid']['gaps' if key=='gap' else 'variance_ratios']] for key in axes_keys}
    assert all(len(group)==9 for key in axes_keys for group in groups[key])
    rng=np.random.default_rng(cfg['inference']['bootstrap_seed']+1001)
    boot={key:np.zeros((draws,9,2,3)) for key in axes_keys}
    R=values.shape[1]
    for e in range(81):
        ix=rng.integers(R,size=(draws,R))
        ts_boot=values[e,ix,ts];ts_mean=ts_boot.mean(axis=1);ts_median=np.median(ts_boot,axis=1)
        effects=np.empty((draws,2,3))
        for p,index in enumerate(indices):
            v=values[e,ix,index]
            effects[:,p,0]=v.mean(axis=1)-ts_mean
            effects[:,p,1]=np.median(v,axis=1)-ts_median
            effects[:,p,2]=100*binding[e,ix,p].mean(axis=1)
        for key in axes_keys:
            g=next(j for j,ids in enumerate(groups[key]) if e in ids)
            boot[key][:,g]+=effects/9
        if (e+1)%27==0:print(f'Bootstrap checked {e+1}/81 environments',flush=True)
    metrics=['mean_difference','average_marginal_median_difference','floor_binding_percent']
    frames={}
    for key in axes_keys:
        levels=cfg['grid']['gaps' if key=='gap' else 'variance_ratios'];rows=[]
        for j,(x,ids) in enumerate(zip(levels,groups[key])):
            for p,spec in enumerate(specs):
                row=dict(axis=key,value=x,policy=spec['name'],label=labels[p],c=spec['c'],G=spec['G'],sigma_floor=spec['sigma_floor'],other_axis_cells=9)
                for k,metric in enumerate(metrics):
                    row[metric]=float(point[ids,p,k].mean())
                    row[metric+'_ci_low'],row[metric+'_ci_high']=map(float,np.quantile(boot[key][:,j,p,k],[.025,.975]))
                rows.append(row)
        frames[key]=pd.DataFrame(rows)
        frames[key].to_csv(dest/('by_gap.csv' if key=='gap' else 'by_variance_ratio.csv'),index=False)
        for p,spec in enumerate(specs):
            np.testing.assert_allclose(frames[key][frames[key].policy==spec['name']][metrics].mean(),point[:,p].mean(axis=0),atol=1e-10)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    ylabels=['Mean MPB − TS regret','Average cell-median difference']
    titles=['Mean performance','Median performance']
    caption=('Equal weight over nine values of the other axis. Median = average of within-cell median differences.\n'
             'Shading: pointwise 95% paired, stratified bootstrap intervals; negative regret differences favor MPB.')

    def plot_row(axes,key):
        frame=frames[key]
        for k,ax in enumerate(axes):
            metric=metrics[k]
            for p,spec in enumerate(specs[:1]):
                s=frame[frame.policy==spec['name']].sort_values('value')
                ax.plot(s.value,s[metric],'o-',color=colors[p],label=labels[p],lw=1.8,ms=4)
                ax.fill_between(s.value,s[metric+'_ci_low'],s[metric+'_ci_high'],color=colors[p],alpha=.17,lw=0)
            ax.set_xscale('log');ax.minorticks_off();ax.set_ylabel(ylabels[k]);ax.set_title(titles[k],fontweight='bold')
            ax.axhline(0,color='#777777',lw=.8,zorder=0)
            if key=='gap':
                x=cfg['grid']['gaps'];ax.set_xticks(x,[f'{v:g}' for v in x],fontsize=8.5)
                ax.set_xlabel('Mean gap Δ')
            else:
                x=cfg['grid']['variance_ratios'];ax.set_xticks(x,['1/9','.192','1/3','.577','1','1.73','3','5.20','9'],fontsize=8.5)
                ax.axvline(1,color='#999999',lw=.8,zorder=0);ax.set_xlabel('Variance ratio ρ = σ₂²/σ₁²')
        axes[0].legend(fontsize=8,loc='best',framealpha=.94)

    heading=f'NIG: c={selected["c"]:g}, σ\u0332={selected["sigma_floor"]:g}, T={cfg["T"]:,}, {R:,} replication seeds'
    for key,filename in [('gap','by_gap'),('rho','by_variance_ratio')]:
        fig,axes=plt.subplots(1,2,figsize=(11.6,4.35),layout='constrained')
        plot_row(axes,key);fig.suptitle(heading,fontsize=11);fig.supxlabel(caption,fontsize=8.3)
        for ext in ['png','svg']:fig.savefig(dest/(filename+'.'+ext),dpi=180,bbox_inches='tight')
        fig.savefig(dest/(filename+'_preview.png'),dpi=108,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11.6,8.1),layout='constrained')
    plot_row(axes[0],'gap');plot_row(axes[1],'rho');fig.suptitle(heading,fontsize=13);fig.supxlabel(caption,fontsize=8.3)
    for ext in ['png','svg']:fig.savefig(dest/('gap_and_variance_ratio.'+ext),dpi=180,bbox_inches='tight')
    fig.savefig(dest/'gap_and_variance_ratio_preview.png',dpi=120,bbox_inches='tight')
    plt.close(fig)
    html=['<!doctype html><meta charset="utf-8"><title>NIG gap and variance-ratio curves</title>',
          '<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 20px;line-height:1.5;color:#172331}img{max-width:100%}</style>',
          '<h1>NIG performance against gap and variance ratio</h1>',
          '<p>'+escape(heading)+'. Tuned MPB and TS use the same fresh paired evaluation. No new simulation or policy selection.</p>',
          '<p>Blue: '+escape(labels[0])+'. Fixed-optimal variance construction, unchanged MPB and floor .625. TS has no forced warm-up; MPB warm-up counts in T and regret.</p>',
          '<p>'+escape(caption)+'. These are descriptive views of the selected finite grid; intervals are pointwise, not simultaneous. Averaging can conceal opposite effects across variance regions.</p>',
          '<img src="gap_and_variance_ratio.png">',
          '<p><a href="gap_and_variance_ratio.svg">Combined four-panel vector figure</a> · <a href="gap_and_variance_ratio.png">Full-size PNG</a> · '
          '<a href="by_gap.csv">Gap data and intervals</a> · <a href="by_variance_ratio.csv">Variance-ratio data and intervals</a> · <a href="../report.html">Full study</a></p>']
    (dest/'report.html').write_text('\n'.join(html))
    marker_start='<!-- NIG_AXIS_PROFILES_START -->';marker_end='<!-- NIG_AXIS_PROFILES_END -->'
    path=A/'report.html';original=path.read_text();before=digest(path)
    block=marker_start+'\n<h2>Performance against gap and variance ratio</h2><p>Equal-weight profiles over the other grid axis; shaded pointwise 95% paired bootstrap intervals. Blue is tuned MPB at fixed optimal-arm variance.</p><img src="axis_profiles/gap_and_variance_ratio.png"><p><a href="axis_profiles/report.html">Profile details, CSV data and SVG figure</a></p>\n'+marker_end
    updated=re.sub(re.escape(marker_start)+r'.*?'+re.escape(marker_end),lambda _:block,original,flags=re.S) if marker_start in original else original+'\n'+block
    path.write_text(updated)
    shutil.copy2(Path(__file__),dest/'plot_source.py')
    atomic_json(dest/'provenance.json',dict(new_simulations=0,new_policy_selection=False,source_sha256=digest(Path(__file__)),
        plotted_policies=[selected['name']],figure_panels=4,figure_metrics=metrics[:2],figure_title=heading,
        inputs={str(p.relative_to(out)):digest(p) for p in inputs},draws=draws,bootstrap_seed=cfg['inference']['bootstrap_seed']+1001,
        estimand='Each point equally averages nine cell effects. Median effect is difference of marginal medians within each cell, then average. Floor fraction uses exact per-replication native counters.',
        intervals='Pointwise percentile bootstrap, paired policy resampling within each independently simulated environment, fixed equal weight across environments.',
        reproduction_checks='Sample effects reproduce saved map cells; exact binding reproduces saved summaries; each axis average reproduces the full-grid average.',
        main_report_sha256_before=before,main_report_sha256_after=digest(path)))
    print(json.dumps(dict(status='complete',report=str(dest/'report.html'),figure=str(dest/'gap_and_variance_ratio.png'),new_simulations=0)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--bootstrap-draws',type=int,default=2000)
    args=p.parse_args();main(args.output,args.bootstrap_draws)
