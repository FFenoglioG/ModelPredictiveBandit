"""Reconstruct and report the completed nine-by-nine BB resolution extension."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
import os
from pathlib import Path
import shutil
import sys
import time

for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name]='1'
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/bb-grid81-report-mpl')
os.environ.setdefault('MPLBACKEND','Agg')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import nbformat
from nbclient import NotebookClient
import numpy as np
import pandas as pd

from mpb.investigation.bb_article_grid81 import DEFAULT, verify
from mpb.investigation.bb_cv_heatmap import atomic_json,digest,fingerprint
from mpb.investigation.bb_cv_heatmap_report import (
    analyze_environment,diagnostic_figure,example_figure,POLICIES,load_context,
)
from mpb.investigation.bb_paper_report import holm
from plot_bb_article_marginals import profiles,METRICS


def analyzed_cells(cfg,out,source,old_cfg,selection_hash,old_selection_hash):
    """Keep at most two analysis jobs ahead; render figures on the main thread."""
    def analyze(env):
        study,context_cfg,sh=(source,old_cfg,old_selection_hash) if env['result_source']=='original_article' else (out,cfg,selection_hash)
        actual=next(e for e in context_cfg['environments'] if e['id']==env['id'])
        return analyze_environment(study,context_cfg,actual,sh)
    envs=cfg['environments']
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={i:pool.submit(analyze,env) for i,env in enumerate(envs[:2])}
        for i,env in enumerate(envs):
            d=pending.pop(i).result()
            if i+2<len(envs):
                pending[i+2]=pool.submit(analyze,envs[i+2])
            yield i,env,d


def save(fig,path):
    for extension in ['png','pdf','svg']:
        fig.savefig(path.with_suffix('.'+extension),dpi=220,bbox_inches='tight')
    fig.savefig(path.with_name(path.name+'_preview').with_suffix('.png'),dpi=120,bbox_inches='tight')
    plt.close(fig)


def render_profiles(frames,cfg,destination):
    color='#24699b'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(11.6,8.1),layout='constrained')
    for row,key in enumerate(['gap','theta_1']):
        f=frames[key]
        for k,ax in enumerate(axes[row]):
            metric=METRICS[k]
            ax.plot(f.value,f[metric],'o-',color=color,lw=1.8,ms=4,
                    label='Tuned MPB: cv = 0.375, G = 10')
            ax.fill_between(f.value,f[metric+'_ci_low'],f[metric+'_ci_high'],color=color,alpha=.17,lw=0)
            ax.axhline(0,color='#777777',lw=.8,zorder=0)
            ax.set_title(['Mean performance','Median performance'][k],fontweight='bold')
            ax.set_ylabel(['Mean MPB − TS regret','Average cell-median difference'][k])
            if key=='gap':
                ax.set_xscale('log')
                ax.set_xlabel('Mean gap Δ = θ₁ − θ₂')
            else:
                ax.set_xlabel('Optimal mean θ₁')
            ax.minorticks_off()
            ax.set_xticks(f.value,[f'{x:g}' for x in f.value],fontsize=8.5)
            if key=='gap':
                # The three close rightmost log-scale ticks need room at nine levels.
                plt.setp(ax.get_xticklabels(),rotation=25,ha='right')
        axes[row,0].legend(loc='best',fontsize=8,framealpha=.94)
    heading=f'BB: cv = 0.375, N = 2, T = 20,000, {cfg["replications"]:,} paired replications per cell'
    footer=('Equal weight over nine values of the other axis. Median = average of within-cell median differences.\n'
            'Shading: pointwise 95% paired, stratified bootstrap intervals; negative regret differences favor MPB.')
    fig.suptitle(heading,fontsize=13)
    fig.supxlabel(footer,fontsize=8.3)
    save(fig,destination/'gap_and_optimal_mean')
    return heading,footer


def render_maps(cells,cfg,destination):
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.6),layout='constrained')
    limit=max(abs(cells['mean_difference']).max(),abs(cells['average_cell_median_difference']).max())
    for ax,metric,title in zip(axes,METRICS,['Mean final regret difference','Median final regret difference']):
        matrix=cells.pivot(index='theta_1',columns='gap',values=metric).reindex(
            index=cfg['grid']['levels'],columns=cfg['grid']['gaps']).to_numpy()
        assert np.isfinite(matrix).all()
        im=ax.imshow(matrix,origin='lower',aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(0,-limit,limit))
        ax.set_xticks(range(9),[f'{x:g}' for x in cfg['grid']['gaps']],fontsize=8)
        ax.set_yticks(range(9),[f'{x:g}' for x in cfg['grid']['levels']])
        ax.set_xlabel('Mean gap Δ');ax.set_ylabel('Optimal mean θ₁');ax.set_title(title,fontweight='bold')
    fig.colorbar(im,ax=axes,label='MPB − TS cumulative pseudo-regret',shrink=.85)
    fig.suptitle('BB: all 81 uniform-prior cells; cv = 0.375, N = 2, T = 20,000\n'
                 '1,024 paired replications per cell; shared zero-centered color scale',fontsize=11)
    save(fig,destination/'mean_median_heatmaps')


def interpretation(cfg,pairs,summary,cells,frames):
    selected=pairs[pairs.contrast=='selected_vs_TS']
    lower=int(((selected.p_holm<.05)&(selected.mean_difference<0)).sum())
    higher=int(((selected.p_holm<.05)&(selected.mean_difference>0)).sum())
    texts=[
        'This fixed-policy resolution extension covers 81 cells: nine gaps and nine evenly spaced optimal means over the original ranges. '
        'Eighteen identical cells reuse the original 1,024 evaluation replications and 63 cells have new matched replications. '
        'The policy, prior, horizon, initialization and seed law are unchanged; cv=0.375 is transferred from the original separate calibration with no new tuning.',
        f'The equal-cell mean MPB minus TS regret difference on this grid is {cells.mean_difference.mean():.3f}. '
        f'After Holm correction across all 81 cell mean comparisons, {lower} cells favor MPB, {higher} favor TS, '
        f'and {81-lower-higher} remain unresolved. Cell effects are the primary evidence; profile bands are pointwise and descriptive.',
        'The right-hand profiles average differences of policy marginal medians within cells. '
        'They do not use a pooled median or a median of paired differences. '
        'A favorable median with an adverse mean is consistent with a costly upper tail; cellwise q95, upper-10% mean, '
        'failure counts and complete ECDFs are retained to examine this.',
        'A denser grid changes the equal-cell weighting as well as adding resolution. '
        'Therefore, its averaged curves are not the same estimand as the original 7-by-6 averages. '
        'There is no increase in the replication count within a cell and no claim that nine points establish smoothness between them.'
    ]
    for axis,title in [('gap','gap'),('theta_1','optimal mean')]:
        f=frames[axis]
        best=f.loc[f.mean_difference.idxmin()];worst=f.loc[f.mean_difference.idxmax()]
        texts.append(f'For the {title} profile, the smallest observed mean difference is {best.mean_difference:.3f} at {title}={best.value:g}; '
                     f'the largest is {worst.mean_difference:.3f} at {title}={worst.value:g}. These extrema are descriptive, selected after evaluation.')
    for role,idx in [('favorable',selected.mean_difference.idxmin()),('adverse',selected.mean_difference.idxmax())]:
        row=selected.loc[idx]
        ss=summary[(summary.environment==row.environment)&(summary.policy=='MPB_selected')].iloc[0]
        ts=summary[(summary.environment==row.environment)&(summary.policy=='TS')].iloc[0]
        texts.append(f'The retrospectively most {role} mean-effect cell is {row["label"]}: mean difference {row.mean_difference:.3f}, '
            f'95% paired t interval [{row.mean_ci_low:.3f}, {row.mean_ci_high:.3f}]. '
            f'MPB/TS median regrets are {ss["median"]:.3f}/{ts["median"]:.3f}; q95 values are {ss.q95:.3f}/{ts.q95:.3f}; '
            f'late-failure counts are {int(ss.late_failure_count)}/{int(ts.late_failure_count)} out of 1,024. '
            'The appendix includes its full seed distribution, action/belief diagnostics and a disclosed extreme single-run trace.')
    texts.append('Next, use the saved tail and belief diagnostics to explain any persistent mean/median disagreement. '
        'A changed exploration rule would be a new named policy and require new evaluation data. '
        'No planning-depth, prior-robustness, five-arm or cross-family conclusion follows from this two-arm resolution extension.')
    return texts


def write_reports(out,cfg,summary,pairs,metadata,texts,case_examples,heading,footer):
    a=out/'analysis'
    setup=dict(grid=cfg['grid'],arms=2,T=cfg['T'],N=2,cv=.375,G=10,
        replications_per_cell=cfg['replications'],prior='Independent Beta(1,1) per arm for all policies.',
        formulation=cfg['formulation'],randomness=cfg['randomness'],tuning=cfg['tuning'],
        reused_cells=18,new_cells=63,classification=cfg['classification'],
        inference=cfg['inference'],study_runtime=json.loads((out/'evaluation/progress.json').read_text()),
        applicability='Prior and arm-count sweeps and planning-horizon comparisons are not part of this fixed resolution extension. Historical original-study evidence remains preserved.')
    atomic_json(a/'setup.json',setup)
    atomic_json(a/'interpretation.json',texts)
    caption=(heading+'. '+footer.replace('\n',' ')+' Independent Beta(1,1) priors. '
        'Eighteen original cells are reused and 63 cells are newly simulated with the unchanged evaluation seed law. '
        'cv=0.375 was frozen on the original separate calibration. MPB has ten real warm-up observations per arm, included in budget and regret; '
        'TS has no forced warm-up. The grid and all policies were fixed before new outcomes. '
        'Intervals use 2,000 paired stratified percentile-bootstrap draws conditional on the fixed 81 cells. '
        'There is no retuning, interpolation or new policy selection. Changing the grid changes its equal-cell average estimand.')
    (a/'caption.txt').write_text(caption+'\n')
    html=['<!doctype html><meta charset="utf-8"><title>BB nine-by-nine article resolution extension</title>',
        '<style>body{font:16px system-ui;max-width:1450px;margin:30px auto;padding:0 20px;line-height:1.5}img{max-width:100%}table{border-collapse:collapse;font-size:12px}td,th{padding:4px;border:1px solid #ddd}pre{white-space:pre-wrap}details{margin:18px 0}</style>',
        '<h1>BB: nine gaps and nine optimal means</h1>',
        '<img src="gap_and_optimal_mean.png"><p>'+escape(caption)+'</p>',
        '<p><a href="gap_and_optimal_mean.pdf">PDF</a> · <a href="gap_and_optimal_mean.svg">SVG</a> · '
        '<a href="by_gap.csv">Gap estimates</a> · <a href="by_theta_1.csv">Optimal-mean estimates</a> · '
        '<a href="report.ipynb">Executable empirical notebook</a></p>',
        '<h2>Study setup</h2><pre>'+escape(json.dumps(setup,indent=2))+'</pre>',
        '<h2>Interpretation</h2>']
    html.extend('<p>'+escape(t)+'</p>' for t in texts)
    html.append('<img src="mean_median_heatmaps.png"><h2>Environments</h2>'+metadata.to_html(index=False))
    html.append('<h2>Cellwise distributions, action behaviour, beliefs and planning diagnostics</h2>'
                '<p>All seeds contribute. The source column distinguishes reused original evidence from newly simulated cells. '
                'Posterior-leader ties use physical arm index. Recovery is checkpoint-censored. '
                'The planner is fully relaxed; candidate-conditioned one-hot diagnostics do not apply. '
                'Fresh in the inherited diagnostic title means the evaluation phase was separate from calibration.</p>')
    for env in cfg['environments']:
        eid=env['id']
        html.append('<details><summary>'+escape(f'{env["theta"]}; {env["result_source"]}')+'</summary>'+summary[summary.environment==eid].to_html(index=False)+
                    pairs[pairs.environment==eid].to_html(index=False)+f'<img loading="lazy" src="diagnostics/{eid}.png"></details>')
    html.append('<h2>Single-run failure and favorable examples</h2><p>Cells and seeds are retrospective extremes for explanation, not typical trajectories.</p>')
    for e in case_examples:
        html.append(f'<img loading="lazy" src="examples/{e["environment"]}_{e["role"]}.png">')
    html.append('<h2>Final summary</h2>'+summary.to_html(index=False))
    (a/'report.html').write_text('\n'.join(html))
    nb=nbformat.v4.new_notebook()
    nb.cells=[nbformat.v4.new_markdown_cell('# BB article study: 9 × 9 resolution extension\n\n'
        'Question: does finer resolution clarify the dependence on gap and optimal mean? '
        'Frozen cv=0.375, N=2, T=20,000; 1,024 paired replications per cell. '
        'Eighteen original evaluation cells are reused; 63 cells are new. No retuning. '
        'This notebook reports the complete two-arm uniform-prior extension and preserves adverse outcomes.'),
        nbformat.v4.new_code_cell('from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image, Markdown\n'+
            f'analysis = Path({str(a)!r})\n'+
            'setup = json.loads((analysis / "setup.json").read_text())\ndisplay(setup)\n'+
            'display(pd.read_csv(analysis / "environments.csv"))'),
        nbformat.v4.new_markdown_cell('## Performance and statistical comparison\n\n'
            'Negative MPB minus TS differences favor MPB. Each profile point equally weights nine cells. '
            'Median profiles average cellwise marginal-median differences. Bands are pointwise paired stratified bootstrap intervals. '
            'Holm correction covers all 81 cell mean tests within each named contrast.'),
        nbformat.v4.new_code_cell('display(Image(filename=str(analysis / "gap_and_optimal_mean.png")))\n'+
            'display(Image(filename=str(analysis / "mean_median_heatmaps.png")))\n'+
            'display(pd.read_csv(analysis / "by_gap.csv"))\ndisplay(pd.read_csv(analysis / "by_theta_1.csv"))\n'+
            'pairs = pd.read_csv(analysis / "paired_comparisons.csv")\ndisplay(pairs)'),
        nbformat.v4.new_markdown_cell('## Distributions, action behaviour, beliefs, identification and MPB mechanism\n\n'
            'For every cell the twelve-panel diagnostic gives regret trajectories with confidence intervals, marginal and paired-difference ECDFs, '
            'optimal action rates, posterior identification, pulls, posterior means/uncertainties, gamma, bonus and first-stage allocation. '
            'All 1,024 seeds contribute; full raw banks, actions, rewards and sparse states/plans remain saved. '
            'The source column identifies original-cell reuse. Interval action probabilities average between saved checkpoints.'),
        nbformat.v4.new_code_cell('summary = pd.read_csv(analysis / "policy_summary.csv")\n'+
            'environments = pd.read_csv(analysis / "environments.csv")\n'+
            'for row in environments.itertuples():\n'+
            '    display(Markdown(f"### theta_1={row.theta_1:g}, gap={row.gap:g}; {row.result_source}"))\n'+
            '    display(summary[summary.environment == row.environment])\n'+
            '    display(pairs[(pairs.environment == row.environment) & (pairs.contrast == "selected_vs_TS")])\n'+
            '    display(Image(filename=str(analysis / "diagnostics" / (row.environment + ".png"))))'),
        nbformat.v4.new_markdown_cell('## Failure analysis and individual decisions\n\n'
            'The most favorable and adverse cell mean effects are selected retrospectively, then an extreme seed in the corresponding direction is inspected. '
            'These examples explain mechanisms; they are not representative runs.'),
        nbformat.v4.new_code_cell('examples = pd.read_csv(analysis / "selected_examples.csv")\ndisplay(examples)\n'+
            'for row in examples.itertuples():\n'+
            '    display(Image(filename=str(analysis / "examples" / (row.environment + "_" + row.role + ".png"))))'),
        nbformat.v4.new_markdown_cell('## Computational cost and final summary\n\n'
            'Decision timings exclude compilation, storage and replay checks. Reused timings come from the original run and should not be treated as controlled hardware comparisons. '
            'The unchanged two-policy backend computes TS alongside each MPB coefficient; duplicate TS draws are verified identical and discarded. '
            'N=2, prior strength and arm count are held fixed, so corresponding sweeps are not applicable.'),
        nbformat.v4.new_code_cell('display(summary[["environment", "policy", "mean", "median", "q95", "ES90", "late_failure_count", '+
            '"optimal_pull_fraction", "final_identification", "mean_decision_seconds", "mean_simulation_seconds"]])\n'+
            'display(summary)\ndisplay(pairs)'),
        nbformat.v4.new_markdown_cell('## Interpretation and next investigation'),
        nbformat.v4.new_code_cell('for paragraph in json.loads((analysis / "interpretation.json").read_text()):\n    display(Markdown(paragraph))')]
    nb.metadata.kernelspec=dict(display_name='Python 3',language='python',name='python3')
    path=a/'report.ipynb'
    nbformat.write(nb,path)
    start=time.perf_counter()
    NotebookClient(nb,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(a)}}).execute()
    nbformat.write(nb,path)
    atomic_json(a/'notebook_validation.json',dict(status='passed',clean_kernel=True,
        code_cells=sum(c.cell_type=='code' for c in nb.cells),elapsed_seconds=time.perf_counter()-start,
        sha256=digest(path)))


def main(out):
    out=Path(out).resolve();cfg=verify(ROOT,out)
    plan=json.loads((out/'analysis_plan.json').read_text())
    for rel,sha in plan['source_sha256'].items():
        assert digest(ROOT/rel)==sha, f'Analysis source differs from its recorded plan: {rel}'
    progress=json.loads((out/'evaluation/progress.json').read_text())
    assert progress['status']=='complete' and progress['completed']==63*cfg['replications']
    source=ROOT/cfg['source_study'];old_cfg=json.loads((source/'protocol.json').read_text())
    a=out/'analysis'
    for rel in ['diagnostics','examples','trajectories','cell_cache']:
        (a/rel).mkdir(parents=True,exist_ok=True)
    analysis_source=digest(Path(__file__))
    selection_hash=digest(out/'selection.json');old_selection_hash=digest(source/'selection.json')
    started=time.perf_counter();metadata=[];endpoints=[];summaries=[];comparisons=[]
    seed_path=a/'seed_level.csv';seed_path.unlink(missing_ok=True)
    for i,env,d in analyzed_cells(cfg,out,source,old_cfg,selection_hash,old_selection_hash):
        assert d['endpoint'].shape==(cfg['replications'],3)
        # The same raw data are checked against counts/actions and their stored SHA-256.
        summaries.extend(d['summary']);comparisons.extend(d['pairs']);endpoints.append(d['endpoint'])
        d['seeds']['result_source']=env['result_source']
        d['seeds'].to_csv(seed_path,mode='a',header=i==0,index=False)
        tag=env['memberships'][0]
        metadata.append(dict(environment=env['id'],theta_1=tag['level'],theta_2=env['theta'][1],gap=tag['gap'],
            variance_1=env['variances'][0],variance_2=env['variances'][1],truth_id=env['truth_id'],
            result_source=env['result_source'],source_study=str(source if env['result_source']=='original_article' else out),
            alpha_0='[1,1]',beta_0='[1,1]',optimal_arm=1))
        aggregates={}
        for key,x in d['arrays'].items():
            aggregates[key+'_mean']=x.mean(axis=0)
            aggregates[key+'_se']=x.std(axis=0,ddof=1)/np.sqrt(cfg['replications'])
        np.savez_compressed(a/'trajectories'/f'{env["id"]}.npz',observations=d['obs'],**aggregates)
        diagnostic_figure(d,a/'diagnostics'/env['id'],.375)
        print(json.dumps(dict(analysis_cells=i+1,total=81,elapsed_seconds=round(time.perf_counter()-started,2))),flush=True)
        del d
    values=np.stack(endpoints);metadata=pd.DataFrame(metadata)
    summary=pd.DataFrame(summaries);pairs=pd.DataFrame(comparisons)
    for contrast in pairs.contrast.unique():
        mask=pairs.contrast==contrast
        pairs.loc[mask,'p_holm']=holm(pairs.loc[mask,'p_unadjusted'].to_numpy())
    summary.to_csv(a/'policy_summary.csv',index=False)
    pairs.to_csv(a/'paired_comparisons.csv',index=False)
    metadata.to_csv(a/'environments.csv',index=False)
    effects=np.column_stack(((values[:,:,0]-values[:,:,2]).mean(axis=1),
                              np.median(values[:,:,0],axis=1)-np.median(values[:,:,2],axis=1)))
    primary=pairs[pairs.contrast=='selected_vs_TS'].set_index('environment').loc[metadata.environment]
    np.testing.assert_allclose(effects,primary[['mean_difference','median_difference']],atol=1e-12)
    cells=metadata.copy();cells[METRICS]=effects
    cells.to_csv(a/'cell_effects.csv',index=False)
    np.savez_compressed(a/'regret_endpoints.npz',regret=values,
        environment_ids=metadata.environment.to_numpy(dtype=str),policies=np.array(POLICIES),
        replications=np.arange(cfg['replications']))
    frames=profiles(values,metadata,effects,cfg,cfg['inference']['bootstrap_draws'],cfg['inference']['bootstrap_seed']+1001)
    for key,frame in frames.items():
        frame.to_csv(a/f'by_{key}.csv',index=False)
    heading,footer=render_profiles(frames,cfg,a)
    render_maps(cells,cfg,a)
    # Explain both directions with disclosed extreme traces, using the original analyzer.
    case_examples=[]
    for role,idx in [('favorable',primary.mean_difference.idxmin()),('adverse',primary.mean_difference.idxmax())]:
        env=next(e for e in cfg['environments'] if e['id']==idx)
        study,context_cfg,sh=(source,old_cfg,old_selection_hash) if env['result_source']=='original_article' else (out,cfg,selection_hash)
        actual=next(e for e in context_cfg['environments'] if e['id']==idx)
        d=analyze_environment(study,context_cfg,actual,sh)
        case_examples.append(example_figure(d,role,a/'examples'/f'{idx}_{role}',.375))
        del d
    pd.DataFrame(case_examples).to_csv(a/'selected_examples.csv',index=False)
    texts=interpretation(cfg,pairs,summary,cells,frames)
    write_reports(out,cfg,summary,pairs,metadata,texts,case_examples,heading,footer)
    assert digest(Path(__file__))==analysis_source
    source_files=[Path(__file__),ROOT/'scripts/plot_bb_article_marginals.py',
                  ROOT/'src/mpb/investigation/bb_cv_heatmap_report.py',ROOT/'src/mpb/investigation/bb_paper_report.py']
    manifest={}
    for p in source_files:
        rel=p.relative_to(ROOT);dest=a/'source_snapshot'/rel
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
        manifest[str(rel)]=digest(dest)
    inputs=[out/'protocol.json',out/'selection.json',out/'evaluation/receipts.json',
            source/'protocol.json',source/'selection.json',source/'evaluation/receipts.json']
    artifacts=['policy_summary.csv','paired_comparisons.csv','seed_level.csv','environments.csv',
        'cell_effects.csv','regret_endpoints.npz','by_gap.csv','by_theta_1.csv','report.html','report.ipynb',
        'gap_and_optimal_mean.png','gap_and_optimal_mean.pdf','gap_and_optimal_mean.svg','caption.txt']
    atomic_json(a/'completion.json',dict(status='complete',cells=81,reused_cells=18,new_cells=63,
        replications_per_cell=1024,raw_contexts_verified=81*1024,
        all_raw_hashes_and_terminal_actions_verified=True,no_retuning=True,
        primary_holm_family=81,bootstrap_draws=cfg['inference']['bootstrap_draws'],
        profile_bootstrap_seed=cfg['inference']['bootstrap_seed']+1001,
        cell_bootstrap_seed_note='Reused cells retain original cellwise bootstrap seeds; new cells use extension seed. All profiles use the common extension inference recipe.',
        source_manifest=manifest,input_sha256={str(p):digest(p) for p in inputs},
        artifact_sha256={name:digest(a/name) for name in artifacts},
        notebook_clean_kernel_passed=True,elapsed_seconds=time.perf_counter()-started))
    verify(ROOT,out)
    print(json.dumps(dict(status='complete',figure=str(a/'gap_and_optimal_mean.png'),report=str(a/'report.html'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/DEFAULT)
    args=p.parse_args();main(args.output)
