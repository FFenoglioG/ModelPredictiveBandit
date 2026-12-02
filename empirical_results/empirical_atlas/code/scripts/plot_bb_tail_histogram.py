"""Illustrative BB regret histograms with complete-data means and medians.

The default is the retrospective explanatory cell theta=(0.60,0.55).
Additional views hold the gap at 0.05 and vary the optimal mean.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/bb-tail-histogram-mpl')
os.environ.setdefault('MPLBACKEND','Agg')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from mpb.investigation.bb_cv_heatmap import atomic_json,digest


def main(theta_1=None):
    study=ROOT/'results/bb_article_grid81/20261105_T20000_R1024'
    a=study/'analysis'
    completion=json.loads((a/'completion.json').read_text())
    names=['regret_endpoints.npz','environments.csv','policy_summary.csv','paired_comparisons.csv']
    inputs={name:digest(a/name) for name in names}
    assert all(inputs[name]==completion['artifact_sha256'][name] for name in names)
    meta=pd.read_csv(a/'environments.csv')
    optimal_mean=.6 if theta_1 is None else theta_1
    matching=meta[np.isclose(meta.theta_1,optimal_mean)&np.isclose(meta.gap,.05)]
    if len(matching)!=1:
        available=meta[np.isclose(meta.gap,.05)].theta_1.tolist()
        raise ValueError(f'Choose an optimal mean from the gap-0.05 grid: {available}')
    env=matching.iloc[0]
    if theta_1 is None:
        pairs=pd.read_csv(a/'paired_comparisons.csv')
        primary=pairs[pairs.contrast=='selected_vs_TS']
        assert env.environment==primary.loc[primary.mean_difference.idxmax(),'environment']
        dest=a/'tail_histogram'
        selection='Retrospective largest observed mean MPB-minus-TS effect in the 81-cell grid.'
    else:
        pair_slug=f'{env.theta_1:.3f}_{env.theta_2:.3f}'.replace('.','p')
        dest=a/'tail_histogram_comparisons'/f'theta_{pair_slug}'
        selection='Illustrative comparison at the specified optimal mean with gap fixed at 0.05.'
    dest.mkdir(parents=True,exist_ok=True)
    summary=pd.read_csv(a/'policy_summary.csv').set_index(['environment','policy'])
    with np.load(a/'regret_endpoints.npz',allow_pickle=False) as z:
        i=z['environment_ids'].tolist().index(env.environment)
        all_policies=z['policies'].tolist()
        values=z['regret'][i][:,[all_policies.index(p) for p in ['MPB_selected','TS']]]
    n=len(values);assert n==1024
    gap=float(env.gap);cap=20000*gap;bin_width=5.
    bins=np.arange(0,cap+bin_width,bin_width)
    central_max=80.
    counts=np.stack([np.histogram(values[:,p],bins=bins)[0] for p in range(2)])
    np.testing.assert_array_equal(counts.sum(axis=1),[n,n])
    probabilities=counts/n
    stats=[]
    for p,policy in enumerate(['MPB_selected','TS']):
        s=summary.loc[(env.environment,policy)]
        x=values[:,p]
        np.testing.assert_allclose([x.mean(),np.median(x),np.quantile(x,.95),x.max()],
                                   [s['mean'],s['median'],s['q95'],s['maximum']],atol=1e-12)
        stats.append(dict(policy=policy,n=n,mean=float(x.mean()),median=float(np.median(x)),
            q95=float(np.quantile(x,.95)),maximum=float(x.max()),
            outside_central_view_count=int((x>central_max).sum()),
            late_failure_count=int(s.late_failure_count),late_failure_rate=float(s.late_failure_rate)))
    pd.DataFrame(stats).to_csv(dest/'distribution_summary.csv',index=False)
    pd.DataFrame(dict(bin_left=bins[:-1],bin_right=bins[1:],MPB_count=counts[0],TS_count=counts[1],
        MPB_probability=probabilities[0],TS_probability=probabilities[1])).to_csv(dest/'histogram_bins.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','pdf.fonttype':42})
    colors=['#24699b','#cf742e'];mean_color='#a73337';median_color='#252525'
    labels=['MPB, cv = 0.375','Thompson Sampling']
    fig,axes=plt.subplots(2,2,figsize=(11.6,7.8),layout='constrained')
    central_bins=bins[:-1]<central_max
    central_peak=probabilities[:,central_bins].max()
    central_upper=central_peak*1.18 if theta_1 is None else .32
    assert central_peak<central_upper
    for p,label in enumerate(labels):
        for row in range(2):
            ax=axes[row,p]
            visible=probabilities[p]>0
            ax.bar(bins[:-1][visible],probabilities[p,visible],width=bin_width,align='edge',
                   color=colors[p],alpha=.55,edgecolor='white',linewidth=.3)
            if row==0:
                ax.stairs(probabilities[p],bins,color=colors[p],lw=1.)
            ax.axvline(stats[p]['mean'],color=mean_color,lw=1.8,
                       label=f'Mean = {stats[p]["mean"]:.2f}',zorder=4)
            ax.axvline(stats[p]['median'],color=median_color,lw=1.6,ls='--',
                       label=f'Median = {stats[p]["median"]:.2f}',zorder=4)
            ax.set_xlabel('Final cumulative pseudo-regret')
            ax.set_ylabel('Replications per bin')
            ax.grid(axis='y',alpha=.15)
            if row==0:
                ax.set_xlim(0,central_max);ax.set_ylim(0,central_upper)
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                ax.set_title(f'{"AB"[p]}  {label}: central outcomes',loc='left',fontweight='bold',fontsize=11)
                ax.legend(loc='upper right',fontsize=9,framealpha=.95)
            else:
                ax.set_xlim(0,cap);ax.set_yscale('log');ax.set_ylim(.5/n,.5)
                ax.minorticks_off()
                ax.set_yticks([.001,.003,.01,.03,.1,.3],['0.1%','0.3%','1%','3%','10%','30%'])
                ax.set_xticks([0,200,400,600,800,1000])
                ax.set_title(f'{"CD"[p]}  {label}: full range, log frequency',loc='left',fontweight='bold',fontsize=10.5)
                ax.text(.97,.95,f'Late failures: {stats[p]["late_failure_count"]}/{n:,} '
                        f'({100*stats[p]["late_failure_rate"]:.2f}%)\n'
                        f'Maximum regret: {stats[p]["maximum"]:.2f}',
                        transform=ax.transAxes,ha='right',va='top',fontsize=9,
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.94,pad=4))
    fig.suptitle(f'BB regret distributions: (θ₁, θ₂) = ({env.theta_1:g}, {env.theta_2:g}), Δ = 0.05\n'
                 'N = 2, T = 20,000; 1,024 paired replications',fontsize=13)
    fig.supxlabel('Common bins of width 5; frequencies use all 1,024 runs. Mean and median use the complete distributions.\n'
                  'Top panels zoom to regret ≤ 80; bottom panels retain the entire possible regret range.',fontsize=8.5)
    # Freeze geometry once, then export each resolution without layout drift.
    fig.canvas.draw();fig.set_layout_engine('none')
    fig.savefig(dest/'bb_tail_histogram_preview.png',dpi=120,bbox_inches='tight')
    fig.savefig(dest/'bb_tail_histogram.png',dpi=240,bbox_inches='tight')
    fig.savefig(dest/'bb_tail_histogram.svg',bbox_inches='tight')
    plt.close(fig)
    caption=('Empirical histograms of final cumulative pseudo-regret for MPB (cv=0.375) and TS '
        f'in the BB environment (theta_1,theta_2)=({env.theta_1:g},{env.theta_2:g}), with independent Beta(1,1) priors, '
        'N=2, T=20,000 and 1,024 paired replications. Bins of width 5 and the frequency scales '
        'are identical between policies within each row. Frequencies are counts divided by 1,024, '
        'not renormalized after zooming. The top row shows central outcomes; the bottom row uses '
        'a logarithmic frequency axis and retains the entire possible support [0,T*Delta]=[0,1000]. '
        'Solid red lines denote complete-distribution means; dashed black lines denote medians. '
        'Empty bins are omitted on the logarithmic axis. Late failure means at most 10% optimal-arm '
        'pulls in the final 2,000 decisions. MPB warm-up is ten observations per arm and counts '
        'toward T and regret; TS has no forced warm-up. '+selection+' All paired runs are included.')
    (dest/'caption.txt').write_text(caption+'\n')
    shutil.copy2(Path(__file__),dest/'plot_source.py')
    assert inputs=={name:digest(a/name) for name in names}
    atomic_json(dest/'provenance.json',dict(status='complete',environment=env.environment,
        theta=[float(env.theta_1),float(env.theta_2)],gap=gap,new_simulations=0,new_policy_selection=False,
        selection=selection,
        input_sha256=inputs,source_sha256=digest(Path(__file__)),caption=caption,
        central_range=[0,central_max],full_range=[0,cap],bin_width=bin_width,
        frequency='Unconditional counts/1024 per common bin; no within-zoom renormalization.',
        artifact_sha256={name:digest(dest/name) for name in ['bb_tail_histogram.png','bb_tail_histogram.svg',
            'bb_tail_histogram_preview.png','histogram_bins.csv','distribution_summary.csv','caption.txt','plot_source.py']}))
    print(json.dumps(dict(figure=str(dest/'bb_tail_histogram.png'),statistics=stats)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--theta-1',type=float,nargs='+',help='Optimal means to plot at gap 0.05')
    args=parser.parse_args()
    for theta_1 in args.theta_1 or [None]:
        main(theta_1)
