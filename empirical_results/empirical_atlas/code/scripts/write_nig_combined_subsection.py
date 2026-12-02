"""One illustrative NIG figure and a three-paragraph draft, from saved results only."""
from pathlib import Path
import hashlib,json,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'empirical_study/NIG/NIG_exploration_extensions/manuscript'
BASE=OUT.parent/'results/nig_exploration_extensions/20261116_T20000_R1024_fresh'
FIGURE='NIG_protection_cost_selected_R1024'
# Post-hoc illustrative selection: do not infer the prevalence of these regimes.
CASES=[
 ('A','variance_assignment','correct_best_noisier_16','MPB_bound',
  'Correct prior means\nNoisier optimal arm',10,'(1, 1/16)'),
 ('B','variance_assignment','underestimate_best_best_noisier_16','MPB_bound',
  'Underestimated optimal mean\nNoisier optimal arm',10,'(1, 1/16)'),
 ('C','floor_threshold','underestimate_best_k100_standard','MPB_bound_f0.625',
  'Strong incorrect mean prior\nEqual observation variances',100,'(1, 1)')]
LABELS=['Bound-selected MPB','Calibrated MPB','TS']
COLORS=['#0072B2','#009E73','#D55E00']
MARKERS=['o','s','^']
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_cases(*, include_samples=False):
    rows,sources,definitions=[],{},[]
    for case,study,environment,bound,title,kappa,variances in CASES:
        folder=BASE/study
        protocol=json.loads((folder/'protocol.json').read_text())
        summary=pd.read_csv(folder/'analysis/policy_summary.csv')
        ei=next(i for i,e in enumerate(protocol['environments']) if e['id']==environment)
        definition=protocol['environments'][ei]
        definitions.append(dict(case=case,study=study,environment=definition))
        assert (protocol['replications'],protocol['G'],protocol['N'],protocol['T'])==(1024,50,2,20000)
        assert definition['prior']['kappa_0']==[kappa,kappa]
        assert definition['prior_expected_variances']==definition['variances']
        with np.load(folder/'analysis/endpoints.npz') as endpoints:
            for label,policy in zip(LABELS,[bound,'MPB_calibrated','TS']):
                matched=summary[(summary.environment==environment)&(summary.policy==policy)]
                assert len(matched)==1
                row=matched.iloc[0].to_dict();pi=protocol['policies'].index(policy)
                regret=endpoints['final_regret'][ei,:,pi];failures=endpoints['late_failure'][ei,:,pi]
                n=len(regret);half=t.ppf(.975,n-1)*regret.std(ddof=1)/np.sqrt(n)
                np.testing.assert_allclose([row['mean'],row['ci_low'],row['ci_high']],
                    [regret.mean(),regret.mean()-half,regret.mean()+half])
                assert int(failures.sum())==row['failures'] and n==row['n']==1024
                z=1.959963984540054;p=failures.mean()
                center=(p+z*z/(2*n))/(1+z*z/n)
                radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
                np.testing.assert_allclose([row['failure_low'],row['failure_high']],
                    [max(0,center-radius),min(1,center+radius)],atol=1e-14)
                assert row['sigma_floor']==.625
                if include_samples:
                    row['regret_samples'] = regret
                rows.append(dict(row,case=case,plot_label=label,source_study=study))
        for name in ['protocol.json','analysis/policy_summary.csv','analysis/endpoints.npz']:
            sources[str((folder/name).relative_to(BASE))]=digest(folder/name)
    return pd.DataFrame(rows),sources,definitions

def plot(data):
    # Typeset at the final full-width size, with vector paths and embedded fonts.
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
        'mathtext.fontset':'stix','font.size':8.5,'axes.labelsize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8.5,
        'axes.linewidth':.65,'xtick.major.width':.65,'ytick.major.width':.65,
        'xtick.major.size':3,'ytick.major.size':3,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(180/25.4,83/25.4))
    fig.subplots_adjust(left=.095,right=.98,bottom=.18,top=.83,wspace=.33)
    for pi,ax in enumerate(axes):
        ax.set_xlim(-.45,2.45)
        ax.set_xticks([0,1,2],['A','B','C'])
        ax.set_xlabel('Condition')
        ax.spines['right'].set_visible(False);ax.spines['top'].set_visible(False)
        ax.set_axisbelow(True);ax.grid(axis='y',color='.90',linewidth=.45)
        ax.set_title(f'({chr(97+pi)})',loc='left',pad=7,fontsize=9)
    for ci,case in enumerate(CASES):
        for pi,label in enumerate(LABELS):
            row=data[(data.case==case[0])&(data.plot_label==label)].iloc[0]
            x=ci+[-.17,0,.17][pi];mean=row['mean']
            style=dict(fmt=MARKERS[pi],color=COLORS[pi],markersize=4,
                capsize=2,elinewidth=.8,markeredgewidth=.7,zorder=3)
            axes[0].errorbar(x,mean,yerr=[[max(0,mean-row.ci_low)],[max(0,row.ci_high-mean)]],**style)
            rate,lo,hi=100*row.failure_rate,100*row.failure_low,100*row.failure_high
            axes[1].errorbar(x,rate,yerr=[[max(0,rate-lo)],[max(0,hi-rate)]],**style)
    axes[0].set_ylim(-45,2100);axes[0].set_yticks([0,500,1000,1500,2000])
    axes[0].set_ylabel('Mean cumulative pseudo-regret')
    axes[1].set_ylim(-2.5,105);axes[1].set_yticks([0,25,50,75,100])
    axes[1].set_ylabel('Late-failure rate (%)')
    handles=[Line2D([],[],marker=m,color=c,linestyle='none',markersize=4,label=l)
             for m,c,l in zip(MARKERS,COLORS,LABELS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.995),
               ncols=3,frameon=False,columnspacing=2,handletextpad=.45)
    # Avoid tight cropping so the exported PDF retains its stated print dimensions.
    for suffix in ['png','pdf','svg']:fig.savefig(OUT/'fig'/f'{FIGURE}.{suffix}',dpi=600)
    plt.close(fig)

def write():
    OUT.mkdir(exist_ok=True);(OUT/'fig').mkdir(exist_ok=True)
    data,sources,definitions=load_cases();plot(data)
    data.to_csv(OUT/'NIG_selected_cases.csv',index=False)
    row=lambda case,label:data[(data.case==case)&(data.plot_label==label)].iloc[0]
    a,b,c=[[row(case,label) for label in LABELS] for case in ['A','B','C']]
    paragraphs=[rf'''We compare bound-selected MPB, calibrated MPB, and TS using $1024$ fresh
paired replications per condition at $T=20'000$, with true means
$(\theta_1,\theta_2)=(0.05,-0.05)$. Both MPBs use $N=2$, $G=50$
warm-up observations per arm, included in regret, and
$\underline{{\sigma}}=0.625$; TS has no forced warm-up.
Calibrated MPB retains $c=1.125$. Bound-selected MPB uses the sufficient
threshold in \autoref{{thm:NIGregret}} with $a=2.01$ and declared bounds
$\sigma_{{\max}}\leq1$ and $\max_i|\mu_{{0,i}}-\theta_i|\leq1$;
this gives $c\approx{a[0]['c']:.2f}$ at $\kappa_{{0,i}}=10$ and
$c\approx{c[0]['c']:.2f}$ at $\kappa_{{0,i}}=100$.
All policies receive the same priors within each condition. Late failure
means selecting the optimal arm at most $10\%$ of the final $2000$ decisions.''',
    rf'''Figure~\ref{{fig:nig_protection_cost}} shows that the ranking depends on
both the condition and the performance measure. With correct prior means
and a noisier optimal arm (A), TS has the lowest mean regret,
${a[2]['mean']:.2f}$, compared with ${a[1]['mean']:.2f}$ for calibrated MPB and
${a[0]['mean']:.2f}$ for bound-selected MPB. Underestimating the optimal-arm
mean in the same environment (B) increases calibrated MPB's mean regret to
${b[1]['mean']:.2f}$, still below bound-selected MPB's ${b[0]['mean']:.2f}$.
However, calibrated MPB has ${int(b[1].failures)}/1024$ late failures,
compared with ${int(b[0].failures)}/1024$ for bound-selected MPB and
${int(b[2].failures)}/1024$ for TS. In the equal-variance condition with a
strong incorrect mean prior (C), bound-selected MPB improves both measures:
its mean regret is ${c[0]['mean']:.2f}$, versus ${c[1]['mean']:.2f}$ and
${c[2]['mean']:.2f}$ for calibrated MPB and TS, and only the latter two
exhibit late failures, each in all $1024$ replications.''',
    rf'''These cases illustrate the cost and benefit of sufficient exploration.
Bound-selected MPB continues to incur substantial regret when the other
policies learn successfully, but its additional exploration can be valuable
when incorrect beliefs persist. Its absence of observed late failures does
not establish zero failure probability: the pointwise Wilson $95\%$ upper
limit for $0/1024$ events is ${100*b[0].failure_high:.2f}\%$.
The figure presents selected examples from the wider study, so it does not
measure how frequently the protection outweighs its cost. Moreover, C
changes both prior strength and observation variances relative to B;
their difference cannot be attributed to prior strength alone.
The sufficient constants therefore provide protection in these experiments
without implying optimal finite-horizon performance.''']
    figure=rf'''\begin{{figure}}[htbp]
\centering
\includegraphics[width=\textwidth]{{fig/{FIGURE}.pdf}}
\caption{{Mean cumulative pseudo-regret and late-failure rates for three NIG
conditions selected after inspecting the full experiment grid. A uses correct
prior means $(0.05,-0.05)$; B and C use $(-0.95,-0.05)$.
A and B have $\kappa_{{0,i}}=10$ and true variances $(1,1/16)$;
C has $\kappa_{{0,i}}=100$ and true variances $(1,1)$.
All use $\alpha_{{0,i}}=3$ and correctly centered variance priors,
$\beta_{{0,i}}/2=\sigma_i^2$. Points and error bars show estimates and
pointwise $95\%$ confidence intervals from $1024$ paired replications
per condition: Student-$t$ intervals for means and Wilson intervals for
failure rates. A late failure means selecting the optimal arm at most
$10\%$ of the final $2000$ decisions. Lower values are preferable in both
panels.}}
\label{{fig:nig_protection_cost}}
\end{{figure}}'''
    text=r'''% Alternative to NIG_empirical_subsections.tex; include one draft, not both.
% The preview preamble is skipped when this file is included in the paper.
\ifdefined\section
  \let\NIGSubsectionEnd\relax
\else
  \documentclass[11pt]{article}
  \usepackage[margin=1in]{geometry}
  \usepackage{amsmath,amssymb,graphicx,hyperref}
  \newcommand{\NIGSubsectionEnd}{\end{document}}
  \begin{document}
\fi
\subsection{NIG sufficient exploration conditions and finite-horizon performance}
\label{subsec:nig_sufficient_emp}

'''+ '\n\n'.join([paragraphs[0],figure,paragraphs[1],paragraphs[2]])+'\n\n'+r'\NIGSubsectionEnd'+'\n'
    assert r'\[' not in text and r'\]' not in text
    assert len(re.findall(r'\\begin\{figure\}',text))==1
    path=OUT/'NIG_combined_subsection.tex';path.write_text(text)
    metadata=dict(paragraphs=3,figures=1,replications_per_condition=1024,
        post_hoc_illustrative_selection=True,prevalence_inference=False,
        fresh_simulations_run=False,pilot_data_used=False,source_study=str(BASE),
        figure_width_mm=180,figure_height_mm=83,figure_font_pt=8.5,
        vector_formats=['pdf','svg'],raster_dpi=600,
        source_files=sources,selected_conditions=definitions,
        validation='All nine means, mean intervals, event counts and Wilson intervals checked against saved endpoints.',
        draft_sha256=digest(path),generator_sha256=digest(__file__),
        figure_sha256={s:digest(OUT/'fig'/f'{FIGURE}.{s}') for s in ['png','pdf','svg']})
    (OUT/'combined_draft_sources.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(path)
    print('Validated nine estimates against saved endpoints; wrote one figure and three paragraphs.')

if __name__=='__main__':write()
