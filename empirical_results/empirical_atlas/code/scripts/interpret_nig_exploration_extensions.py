"""Numerical interpretation assembled from the saved summaries, not transcribed."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import base64,html,json,sys
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mpb.investigation.nig_exploration_extensions import BASE,STUDIES,atomic_json,verify


def interpret(study):
    out=BASE/study;s=pd.read_csv(out/'analysis/policy_summary.csv');p=pd.read_csv(out/'analysis/paired_comparisons.csv')
    row=lambda env,policy:s[(s.environment==env)&(s.policy==policy)].iloc[0]
    if study=='variance_prior':
        eid='underestimate_best_a100_v0.25'; b,c,t=[row(eid,v) for v in ['MPB_bound','MPB_calibrated','TS']]
        cgood=row('correct_a100_v0.25','TS');target=s[s.policy=='MPB_bound']
        t1=row('underestimate_best_a100_v1','TS');t4=row('underestimate_best_a100_v4','TS')
        delta=p[(p.environment==eid)&(p.left=='MPB_bound')&(p.right=='MPB_calibrated')].iloc[0]
        texts=[
            f"Variance beliefs substantially change TS performance under mean-prior error. With kappa=10, alpha=100 and the best-arm mean underestimated, mean TS regret is {t['mean']:.2f}, {t1['mean']:.2f}, and {t4['mean']:.2f} for prior expected observation variances 0.25, 1 and 4. The true variance is 1. Bound MPB mean regret ranges only from {target['mean'].min():.2f} to {target['mean'].max():.2f} across all 18 conditions, while calibrated MPB has lower mean regret in every condition.",
            f"At alpha=100 and prior expected variance 0.25 with the best-arm mean underestimated, late failures are {int(b.failures)}/128 for bound MPB, {int(c.failures)}/128 for calibrated MPB and {int(t.failures)}/128 for TS. Their respective mean regrets are {b['mean']:.2f}, {c['mean']:.2f} and {t['mean']:.2f}. Bound minus calibrated regret is {delta['mean']:.2f}, with paired pointwise 95% CI [{delta.ci_low:.2f}, {delta.ci_high:.2f}]. One versus zero failures does not establish a reliable failure-rate advantage. Even with correct prior means, the strongly underestimated variance produces {int(cgood.failures)}/128 TS late failures and mean regret {cgood['mean']:.2f}; correct means do not exclude unlucky observations.",
            "The observation-noise prior changes both the initial marginal uncertainty about the mean and how variance estimates respond to evidence. At fixed expected variance and kappa, changing alpha preserves prior mean variance but changes tail shape and concentration. Both MPBs collect 50 observations per arm before planning; TS is unforced. Thus their much lower sensitivity cannot be attributed to the exploration coefficient alone. In the adaptive MPB bonus, each arm's own sigma estimate cancels, while the leader supplies the common scale Z. The saved scale and action diagnostics support this mechanism; they do not isolate it from initialization.",
            "These results support robustness of both MPB configurations to this variance-prior grid, not a unique advantage of sufficient exploration. Bound MPB pays a large cost in otherwise successful runs. Zero observed bound failures is conditional evidence, not zero failure probability. The experiment fixes kappa=10, one gap, equal true variances and one absolute mean-error magnitude; it does not measure how frequently such prior errors occur in practice."]
    elif study=='floor_threshold':
        e10='underestimate_best_k10_standard';e100='underestimate_best_k100_standard'
        b10=row(e10,'MPB_bound_f0.625');f10=row(e10,'MPB_bound_f1.25');b100=row(e100,'MPB_bound_f0.625');f100=row(e100,'MPB_bound_f1.25')
        cal10=row(e10,'MPB_calibrated');cal100=row(e100,'MPB_calibrated');ts100=row(e100,'TS')
        delta=p[(p.environment==e10)&(p.left=='MPB_bound_f0.625')&(p.right=='MPB_bound_f1.25')].iloc[0]
        texts=[
            f"Moving along the sufficient threshold improves the finite calibration. With standard variance priors and an underestimated best-arm mean, raising the bound-policy floor from 0.625 to 1.25 reduces mean regret from {b10['mean']:.2f} to {f10['mean']:.2f} at kappa=10, and from {b100['mean']:.2f} to {f100['mean']:.2f} at kappa=100. The kappa=10 paired reduction is {delta['mean']:.2f}, with pointwise 95% CI [{delta.ci_low:.2f}, {delta.ci_high:.2f}]. Calibrated MPB and TS remain fixed comparators. All five floor choices and all eight contexts are retained.",
            f"Every bound-floor variant has zero observed late failures in each of the eight contexts. At kappa=100 with an underestimated best-arm mean, calibrated MPB and TS have {int(cal100.failures)}/128 and {int(ts100.failures)}/128 late failures, respectively. The raised-floor bound policy retains observed protection but still incurs mean regret {f100['mean']:.2f}. At kappa=10, calibrated MPB incurs {cal10['mean']:.2f} mean regret with {int(cal10.failures)}/128 late failures, so the safer observed bound behavior remains expensive.",
            f"At threshold, cZ equals A*sqrt(C)/(1-eta) times max(1,sigma_hat_leader/floor). Increasing the floor therefore preserves the minimum effective exploration strength and limits additional exploration caused by a high leader scale. In the standard-variance-prior conditions, the recorded action paths for floors 1.25, 2.5 and 5 coincide. Under the strongly high variance prior, early paths can differ, although their final pull counts coincide in this pilot. At kappa=10, the late best-arm fraction rises from {100*b10.late_optimal_fraction:.2f}% to {100*f10.late_optimal_fraction:.2f}%; at kappa=100 it rises from {100*b100.late_optimal_fraction:.2f}% to {100*f100.late_optimal_fraction:.2f}%. The remaining cost reflects the still-large threshold product c*floor.",
            "The first finite calibration was therefore not representative of the cheapest tested sufficient calibration. This is a controlled joint change in c and floor, not a claim about changing the floor at fixed c. G stays at 50, so the study examines only the floor part of the corollary's limiting construction. The observed plateau does not establish a universal optimal floor, attain 16*sigma_max^2, or prove that the sufficient threshold is necessary. Any chosen deployment setting would need fresh confirmation."]
    else:
        best='underestimate_best_best_noisier_16';inferior='underestimate_best_inferior_noisier_16'
        b,c,t=[row(best,v) for v in ['MPB_bound','MPB_calibrated','TS']]
        bi,ci,ti=[row(inferior,v) for v in ['MPB_bound','MPB_calibrated','TS']]
        delta=p[(p.environment==best)&(p.left=='MPB_bound')&(p.right=='MPB_calibrated')].iloc[0]
        texts=[
            f"Noise assignment changes the rankings. With an underestimated best-arm mean and true variances (1,0.0625), mean regret is {b['mean']:.2f} for bound MPB, {c['mean']:.2f} for calibrated MPB and {t['mean']:.2f} for TS. Swapping the variances to (0.0625,1), while retaining the same gap and sigma_max, gives {bi['mean']:.2f}, {ci['mean']:.2f}, and {ti['mean']:.2f}, respectively. Bound MPB is robust to the tested mean errors within a variance assignment, but its regret is not invariant to which arm is noisier.",
            f"At variance ratio 16, calibrated MPB has {int(c.failures)}/128 late failures when the best arm is noisier, versus {int(ci.failures)}/128 when the inferior arm is noisier. TS shows the opposite pattern: {int(t.failures)}/128 versus {int(ti.failures)}/128. Bound MPB has zero observed failures in both. However, in the noisy-best condition, bound minus calibrated mean regret is {delta['mean']:.2f}, with paired pointwise 95% CI [{delta.ci_low:.2f}, {delta.ci_high:.2f}]. Reduced tail risk does not imply lower mean regret. The variance-ratio-4 conditions show the same directional pattern, and correct-mean controls are also retained.",
            f"The diagnostics are consistent with different uncertainty mechanisms. With a noisy best arm, a low-noise inferior leader can keep the MPB scale at its floor while the best-arm mean remains biased. Calibrated MPB has the floor binding at {100*c.checkpoint_floor_binding:.2f}% of saved optimizer checkpoints in that condition, versus {100*ci.checkpoint_floor_binding:.2f}% when the inferior arm is noisier and the recovered best arm is quiet. TS's quiet, underestimated best arm begins with very small mean uncertainty and can receive too few corrective observations. Both MPBs share their warm-up, while TS is unforced; these comparisons evaluate complete policies rather than isolating initialization.",
            "The study keeps kappa=10, alpha=3, the absolute mean-prior error at 1 and sigma_max=1. Variance priors are correctly centered on each arm's true variance for all policies, which is an oracle control, not assumed practical knowledge. Swapping variances also changes the mean error measured in best-arm standard deviations and changes prior mean uncertainty; this is explicitly an absolute-error comparison. The findings reveal a NIG-specific interaction, not a universal ranking or a proof that sufficient exploration is the only protection available."]
    atomic_json(out/'analysis/interpretation.json',dict(paragraphs=texts))
    return texts


def overview():
    parts=['<!doctype html><html><head><meta charset="utf-8"><title>Three NIG exploration studies</title><style>body{font:17px/1.55 Georgia,serif;color:#152b39;background:#f7f8fa;max-width:1300px;margin:auto;padding:35px}h1,h2{font-family:system-ui,sans-serif}img{width:100%;background:white}a{color:#1765a6}</style></head><body><h1>Three NIG exploration studies</h1><p>All three designs were frozen before extension evaluation. 128 fresh paired replications per condition; T=20,000, N=2, MPB G=50, TS without forced warm-up. 17,920 policy episodes across 36 conditions. Mean/difference intervals are pointwise 95%; exploratory evidence.</p>']
    for study in STUDIES:
        cfg=verify(BASE/study);texts=interpret(study)
        parts.append('<h2>'+html.escape(cfg['title'])+'</h2>')
        for t in texts[:2]:parts.append('<p>'+html.escape(t)+'</p>')
        encoded=base64.b64encode((BASE/study/'analysis/fig/mean_regret.png').read_bytes()).decode()
        parts.append(f'<img alt="{html.escape(cfg["title"])}" src="data:image/png;base64,{encoded}">')
        for file,label in [('report.html','Full report'),('report.ipynb','Executed notebook'),('policy_summary.csv','Summary data'),('fig/mean_regret.pdf','Figure PDF')]:
            parts.append(f'<a href="{study}/analysis/{file}">{label}</a> &nbsp; ')
    parts.append('<h2>Interpretation across studies</h2><p>Strong sufficient exploration consistently prevents the observed late failures in this grid, but often has higher mean regret. Calibrated MPB already provides much of the protection against variance-prior errors. Moving the bound policy along the floor threshold reduces its cost without eliminating it. Noise assignment produces different failure patterns for MPB and TS. These are conditional pilot findings, not population failure rates or evidence that the threshold is necessary.</p></body></html>')
    (BASE/'index.html').write_text('\n'.join(parts))


if __name__=='__main__':
    for study in STUDIES:interpret(study)
    overview()
