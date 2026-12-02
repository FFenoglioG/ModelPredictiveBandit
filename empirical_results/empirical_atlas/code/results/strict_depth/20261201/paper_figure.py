"""Replay two held-out cells to draw journal trajectories; run with the study's Python."""
import ctypes
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/strict-depth-figure-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run import OUT, ROOT, MASTER, STAGES, T, backend, design, extract

DEST = ROOT/'output/pdf/thesis_two_arm_figures'
NAME = 'strict_planning_regret'
GREEN, BLUE = '#00836C', '#0072B2'
CELLS = (72, 122)
TIMES = np.unique(np.r_[np.arange(1,151), np.geomspace(151,T,260).round().astype(int),500,2000,10000,T])

def build_trace(folder):
    # Instrument a temporary copy. The frozen engine remains the comparison standard.
    source = OUT/'strict.cpp'
    cfg = json.loads((OUT/'protocol.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest() == cfg['engine_sha256']
    cpp = source.read_text()
    for before, after in [('int* counts,double* witness) {','int* counts,double* witness,int* trace) {'),
                          ('if(t>=T-2000) counts[3]+=arm;', 'trace[t]=n[1];\n        if(t>=T-2000) counts[3]+=arm;')]:
        assert cpp.count(before) == 1
        cpp = cpp.replace(before,after)
    instrumented = Path(folder)/'trajectory.cpp'
    instrumented.write_text(cpp)
    lib = Path(folder)/'trajectory.dylib'
    subprocess.run(['clang++','-std=c++17','-O3','-ffp-contract=off','-dynamiclib','-I',str(OUT),str(instrumented),'-o',str(lib)],check=True)
    return str(lib)

@lru_cache()
def traced(libpath):
    library = ctypes.CDLL(libpath)
    fn = library.episode
    fn.argtypes = [*backend().episode.argtypes,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
    fn.restype = None
    return fn

def block(job):
    libpath,e,first,last = job
    bb=e['family']=='BB'
    phase,_=STAGES['confirm']
    saved,witness=extract(e,'confirm')
    prior=np.array(e['prior'],float)
    recordings=np.empty((last-first,2,len(TIMES)),np.int32)
    trace=np.empty(T,np.int32)
    for rep in range(first,last):
        seed=[MASTER,phase,e['id'],rep]
        rng=np.random.default_rng(seed+[0])
        bank=((rng.random((T,2))<e['means']).astype(float) if bb else rng.normal(e['means'],np.sqrt(e['variances']),(T,2)))
        label=int(np.random.default_rng(seed+[1]).integers(2))
        tie=int(np.random.SeedSequence(seed+[2]).generate_state(1,np.uint64)[0])
        for depth in (1,2):
            counts=np.zeros(8,np.int32)
            w=np.full(14,np.nan)
            traced(libpath)(bb,T,e['G'],e['c'],e['floor'],prior,e['mass'],bank,label,tie,depth,counts,w,trace)
            np.testing.assert_array_equal(counts,saved[rep,depth-1])
            if depth==2: np.testing.assert_array_equal(w,witness[rep])
            np.testing.assert_array_equal(trace[[499,1999,9999,T-1]],counts[4:8])
            recordings[rep-first,depth-1]=trace[TIMES-1]
    return e['id'],first,recordings

def summarize():
    cases=[design()[i] for i in CELLS]
    R=STAGES['confirm'][1]
    paths={e['id']:np.empty((R,2,len(TIMES)),np.int32) for e in cases}
    with tempfile.TemporaryDirectory() as tmp:
        libpath=build_trace(tmp)
        jobs=[(libpath,e,r,min(r+128,R)) for e in cases for r in range(0,R,128)]
        with ProcessPoolExecutor(max_workers=6) as pool:
            for eid,start,block_paths in pool.map(block,jobs):
                paths[eid][start:start+len(block_paths)]=block_paths
    tables=[]
    for e in cases:
        counts=paths[e['id']]
        gap=e['means'][0]-e['means'][1]
        xs=[counts[:,0]*gap, counts[:,1]*gap, (counts[:,0]-counts[:,1])*gap]
        df=pd.DataFrame({'model':e['family'],'pulls':TIMES})
        for name,x in zip(['n1','n2','saved'],xs):
            df[name]=x.mean(axis=0)
            df[name+'_half']=student.ppf(.975,R-1)*x.std(ddof=1,axis=0)/np.sqrt(R)
        assert np.all(df.saved[df.pulls<=2*e['G']]==0)
        np.testing.assert_allclose(df.n1-df.n2,df.saved,atol=1e-10)
        tables.append(df)
    output=pd.concat(tables,ignore_index=True)
    output.to_csv(OUT/'paper_trajectory.csv',index=False)
    return output

def set_paper_style():
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,
        'axes.titlesize':11,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
        'axes.edgecolor':'#69727b','axes.linewidth':.65,'axes.labelcolor':'#20252b',
        'text.color':'#20252b','legend.frameon':False,'pdf.fonttype':42})


def render(data):
    panels = [('BB', 'Beta–Bernoulli'), ('NIG', 'Gaussian (NIG)')]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'}):
        fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65), sharex=True)
        fig.subplots_adjust(left=.115, right=.975, bottom=.12, top=.79, wspace=.25, hspace=.13)
        fig.suptitle('MPB with an underestimated optimal arm · 4,096 paired replications per model',
                     y=.975, fontsize=11)
        fig.text(.5, .903, 'Pointwise 95% Monte Carlo intervals', ha='center', fontsize=9.5)
        for column, (model, title) in enumerate(panels):
            frame = data[data.model == model]
            time = np.r_[0, frame.pulls.to_numpy()]
            top, diff = axes[:, column]
            top.set_title(title, fontsize=10.5, pad=5)
            for ax in (top, diff):
                ax.set_xlim(0, T)
                ax.spines[['top', 'right']].set_visible(False)
                ax.tick_params(which='minor', bottom=False)
            for key, color, label in [('n1', GREEN, '$N=1$'), ('n2', BLUE, '$N=2$')]:
                mean = np.r_[0, frame[key].to_numpy()]
                half = np.r_[0, frame[key + '_half'].to_numpy()]
                top.fill_between(time, mean - half, mean + half, color=color, alpha=.16, lw=0)
                top.plot(time, mean, color=color, lw=1.5, label=label)
            top.set_ylim(bottom=0)
            top.legend(loc='lower right', fontsize=8, handlelength=1.8,
                       labelspacing=.24, borderaxespad=.35)

            mean = np.r_[0, -frame.saved.to_numpy()]
            half = np.r_[0, frame.saved_half.to_numpy()]
            diff.axhline(0, color='#24282b', lw=.7, zorder=0)
            diff.fill_between(time, mean - half, mean + half, color=BLUE, alpha=.16, lw=0)
            diff.plot(time, mean, color=BLUE, linestyle='--', lw=1.6)
            diff.set_xlabel('Completed decisions')
            diff.set_xticks([0, 5000, 10000, 15000, T], ['0', '5k', '10k', '15k', '20k'])
            diff.set_ylim((-1.5, .12) if model == 'BB' else (-3.9, .3))
        axes[0, 0].set_ylabel('Mean cumulative regret')
        axes[1, 0].set_ylabel('$N=2$ minus $N=1$ regret')
        DEST.mkdir(parents=True, exist_ok=True)
        for suffix in ['pdf', 'png']:
            fig.savefig(DEST / f'{NAME}.{suffix}', dpi=220)
        plt.close(fig)


def render_boxplot(data):
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator, StrMethodFormatter

    fig, axes = plt.subplots(1, 2, figsize=(6.55, 3.28), sharey=True)
    fig.subplots_adjust(left=.113, right=.978, top=.855, bottom=.13, wspace=.23)
    for ax, eid, title in zip(axes, CELLS, ['(a)  Beta–Bernoulli', '(b)  Gaussian (NIG)']):
        e = design()[eid]
        counts, _ = extract(e, 'confirm')
        gap = e['means'][0] - e['means'][1]
        endpoints = counts[:, :, -1] * gap
        frame = data[(data.model == e['family']) & (data.pulls == T)]
        assert endpoints.shape == (4096, 2) and len(frame) == 1
        np.testing.assert_allclose(endpoints.mean(axis=0), frame[['n1','n2']].iloc[0], atol=1e-10)
        # Reuse the same horizontal jitter for a replication across both policies.
        jitter = np.random.default_rng(901).uniform(-.085, .085, size=len(endpoints))
        ax.set_yscale('asinh', linear_width=10)
        for k, color in enumerate([GREEN, BLUE]):
            x = k + 1
            values = endpoints[:, k]
            ax.scatter(x + .09 + jitter, values, s=4, c=color, alpha=.17,
                       linewidths=0, rasterized=True, zorder=2)
            ax.boxplot(values, positions=[x-.09], widths=.17, manage_ticks=False,
                       patch_artist=True, showfliers=False, zorder=3,
                       boxprops=dict(facecolor=to_rgba(color,.17), edgecolor=color, linewidth=.95),
                       medianprops=dict(color=color, linewidth=1.65),
                       whiskerprops=dict(color=color, linewidth=.85), capprops=dict(color=color, linewidth=.85))
            ax.scatter(x-.09, values.mean(), marker='D', s=20, edgecolor='#242b33',
                       facecolor='white', linewidth=.85, zorder=4)
        ax.set_title(title, loc='left', pad=6)
        ax.set_xlim(.51, 2.49)
        ax.set_ylim(-1.5, 4600)
        ax.set_yticks([0,5,15,40,100,300,1000,4000])
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks([1,2], [r'$N=1$', r'$N=2$'])
        for label, color in zip(ax.get_xticklabels(), [GREEN, BLUE]):
            label.set_color(color)
        ax.grid(axis='y', color='#dce2e7', lw=.5)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Final cumulative pseudo-regret (asinh scale)')
    fig.legend(handles=[Line2D([], [], marker='D', markeredgecolor='#242b33', markerfacecolor='white',
                               color='none', markersize=4, label='Mean'),
                        Line2D([], [], color='#424b55', lw=1.65, label='Median (box line)')],
               loc='upper center', bbox_to_anchor=(.54,.999), ncol=2, fontsize=9)
    for suffix in ['png','pdf']:
        fig.savefig(DEST/f'{NAME}_boxplot.{suffix}',dpi=300)
    plt.close(fig)


if __name__=='__main__':
    import sys
    data=pd.read_csv(OUT/'paper_trajectory.csv') if '--render-only' in sys.argv else summarize()
    set_paper_style()
    render(data)
    if '--boxplot' in sys.argv:
        render_boxplot(data)
