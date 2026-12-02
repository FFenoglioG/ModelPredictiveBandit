"""Analyze and render the fixed-policy 108-cell NIG T=200000 continuation."""
import os
for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"]:
    os.environ[key]="1"
os.environ.setdefault("MPLCONFIGDIR","/private/tmp/nig-depth-long-report-mpl")
os.environ.setdefault("MPLBACKEND","Agg")
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from html import escape
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import nbformat
import numpy as np
import pandas as pd
from scipy import stats
from mpb.investigation.nig_depth_long import OUT, POLICIES, HORIZONS, PARENT, N3, N10, EXTRA, verify, read
from mpb.investigation.nig_article_study import atomic_json, digest, fingerprint
from mpb.investigation.nig_fixed_optimal_grid81_report import summarize
from mpb.investigation.nig_grid81_retuning import open_raw
from mpb.investigation.nig_fine_floor import unpack_arrays
from mpb.investigation.nig_joint_tuning import receipt_read
from mpb.investigation.nig_map81_report import paired_summary, merge_csv
from mpb.investigation.nig_depth_variance_report import es90, holm
from build_paper_appendix_figures import plot_depth_boxes, DEPTH_REGIME_LABELS

NAMES=[p["name"] for p in POLICIES]
LABELS=["N = 2","N = 3","N = 5","N = 10","TS"]
COLORS=["#5f6973","#6b52a0","#0072b2","#00836c","#d55e00"]
REGIONS=[("rho<1","Optimal arm noisier"),("rho=1","Equal variances"),("rho>1","Inferior arm noisier")]
PAIRS=[(1,0),(2,0),(3,0),(2,1),(3,2),(3,1),*( (p,4) for p in range(4))]


def supplemental(cfg,out,eid):
    env=next(e for e in cfg["environments"] if e["id"]==eid)
    R=cfg["replications"]
    depth=[]; recovery=[]; behavior=[]; verified=0
    popcount=np.array([i.bit_count() for i in range(256)])
    for raw in sorted((out/"evaluation/raw"/eid).glob("*.npz.zst")):
        receipt=receipt_read(raw.with_suffix(".json.gz"))
        assert receipt["prefix_verified"] and receipt["raw_sha256"]==digest(raw)
        verified+=receipt["replications"]*receipt["prefix_policies"]
        with open_raw(raw) as stored:
            a=unpack_arrays(stored)
        cp=a["observations"];ids=a["replication_ids"];perm=a["permutations"]
        regret=np.stack([env["gap"]*a[f"p{p}_counts"][:,:,1] for p in range(5)],axis=1)
        depth.append((ids,regret-regret[:,:1]))
        pos=np.searchsorted(cp,20000)
        for p in range(5):
            mu=a[f"p{p}_states"][:,:,0]
            leaders=np.take_along_axis(perm,np.argmax(np.take_along_axis(mu,perm[:,None,:],axis=2),axis=2),axis=1)
            wrong=leaders[:,pos]!=0
            correct=(leaders==0)&(cp[None,:]>20000)
            first=np.where(correct,cp[None,:],cfg["T"]+1).min(axis=1)
            for row,rep in enumerate(ids):
                recovery.append(dict(environment=eid,replication=int(rep),policy=NAMES[p],wrong_at_20k=bool(wrong[row]),
                    final_leader_correct=bool(leaders[row,-1]==0),observed_recovery_after_20k=bool(wrong[row] and first[row]<=cfg["T"]),
                    first_correct_after_20k_checkpoint=int(first[row]) if wrong[row] and first[row]<=cfg["T"] else None))
            if p==0 or p==4:
                continue
            xor=a[f"p{p}_action_bits"]^a["p0_action_bits"]
            pre=popcount[xor[:,:2500]].sum(axis=1)
            post=popcount[xor[:,2500:]].sum(axis=1)
            for row,rep in enumerate(ids):
                different=np.flatnonzero(xor[row])
                first_switch=None
                if len(different):
                    byte=int(xor[row,different[0]])
                    first_switch=int(different[0]*8+(byte & -byte).bit_length()-1)
                behavior.append(dict(environment=eid,replication=int(rep),policy=NAMES[p],
                    first_action_difference=first_switch,pre20k_disagreement_fraction=float(pre[row]/20000),
                    post20k_disagreement_fraction=float(post[row]/180000)))
    assert sum(len(ids) for ids,_ in depth)==R
    full=np.empty((R,5,len(cp)))
    for ids,values in depth:
        full[ids]=values
    rows=[]
    half=stats.t.ppf(.975,R-1)*full.std(axis=0,ddof=1)/np.sqrt(R)
    mean=full.mean(axis=0)
    for p in range(5):
        for j,t in enumerate(cp):
            rows.append(dict(environment=eid,policy=NAMES[p],t=int(t),depth_difference=float(mean[p,j]),
                depth_ci_low=float(mean[p,j]-half[p,j]),depth_ci_high=float(mean[p,j]+half[p,j])))
    dest=out/"analysis/contexts"/eid
    pd.DataFrame(rows).to_csv(dest/"depth_curves.csv",index=False)
    pd.DataFrame(recovery).to_csv(dest/"recovery_after20k.csv.gz",index=False)
    pd.DataFrame(behavior).to_csv(dest/"action_differences.csv.gz",index=False)
    return verified


def cell_job(payload):
    cfg,out,eid=payload;out=Path(out)
    result=summarize(payload)
    result["historical_policy_prefixes_verified"]=supplemental(cfg,out,eid)
    return result


def scopes(meta):
    return {"expanded108":np.ones(len(meta),bool),"original81":meta.source_group.eq("original81").to_numpy(),
        "rho<1":(meta.rho<1).to_numpy(),"rho=1":np.isclose(meta.rho,1),"rho>1":(meta.rho>1).to_numpy(),
        "added27":meta.source_group.eq("added27").to_numpy()}


def aggregate(cfg,out):
    A=out/"analysis";contexts=[A/"contexts"/eid for eid in cfg["evaluation_ids"]]
    for name in ["summary.csv","curves.csv","seed_level.csv.gz","timing.csv.gz","scale_diagnostics.csv","depth_curves.csv","recovery_after20k.csv.gz","action_differences.csv.gz"]:
        merge_csv([p/name for p in contexts],A/name)
    summary=pd.read_csv(A/"summary.csv")
    n=summary.n.to_numpy(dtype=float)
    counts=np.rint(summary.late_failure_probability.to_numpy()*n).astype(int)
    z=stats.norm.ppf(.975);probability=counts/n;denominator=1+z*z/n
    midpoint=(probability+z*z/(2*n))/denominator
    radius=z*np.sqrt(probability*(1-probability)/n+z*z/(4*n*n))/denominator
    summary["late_failure_count"]=counts
    summary["late_failure_ci_low"]=midpoint-radius
    summary["late_failure_ci_high"]=midpoint+radius
    summary.to_csv(A/"summary.csv",index=False)
    samples=np.stack([np.load(p/"samples.npz")["regret"] for p in contexts])
    assert samples.shape==(108,1024,5,4)
    meta=pd.DataFrame(cfg["environments"])
    meta.to_csv(A/"environments.csv",index=False)
    times=np.array(cfg["evaluation"]["reporting_times"])
    np.savez_compressed(A/"regret_samples.npz",regret=samples,environment_ids=np.array(cfg["evaluation_ids"]),policies=np.array(NAMES),times=times)
    # Independently compare every saved 20k regret endpoint against the old reports.
    with np.load(N10/"analysis/regret_checkpoints.npz") as old:
        index={eid:i for i,eid in enumerate(old["environments"].tolist())}
        for i,env in enumerate(cfg["environments"][:81]):
            np.testing.assert_array_equal(samples[i,:,:,0],old["regret"][index[env["id"]],:,:,-1])
    for i,env in enumerate(cfg["environments"][81:],81):
        with np.load(EXTRA/"evaluation"/env["id"]/"episodes.npz") as old:
            np.testing.assert_array_equal(samples[i,:,:4,0],old["final_regret"])
    bootstrap=np.empty((108,cfg["inference"]["bootstrap_draws"],5,4))
    rng=np.random.default_rng(cfg["inference"]["bootstrap_seed"])
    cell_pairs=[]
    for e,env in enumerate(cfg["environments"]):
        weights=rng.multinomial(1024,np.full(1024,1/1024),size=cfg["inference"]["bootstrap_draws"])
        bootstrap[e]=(weights @ samples[e].reshape(1024,-1)/1024).reshape(-1,5,4)
        for h,T in enumerate(times):
            for p,q in PAIRS:
                x,y=samples[e,:,p,h],samples[e,:,q,h]
                cell_pairs.append(dict(environment=env["id"],T=int(T),policy=NAMES[p],comparator=NAMES[q],
                    **paired_summary(x,y),ES90_difference=float(es90(x)-es90(y)),
                    post20k_mean_difference=float(((x-samples[e,:,p,0])-(y-samples[e,:,q,0])).mean())))
        if (e+1)%18==0:
            print(json.dumps(dict(bootstrap_cells=e+1,total=108)),flush=True)
    comparisons=pd.DataFrame(cell_pairs)
    for (T,comparator),group in comparisons.groupby(["T","comparator"]):
        if comparator=="MPB_N2":
            comparisons.loc[group.index,"p_holm"]=holm(group.p.to_numpy())
        else:
            for _,policy_group in group.groupby("policy"):
                comparisons.loc[policy_group.index,"p_holm"]=holm(policy_group.p.to_numpy())
    comparisons.to_csv(A/"cell_comparisons.csv",index=False)
    np.savez_compressed(A/"stratified_bootstrap.npz",policy_mean=bootstrap)
    region_rows=[];policy_rows=[]
    for scope,mask in scopes(meta).items():
        boot=bootstrap[mask].mean(axis=0)
        for h,T in enumerate(times):
            means=samples[mask,:,:,h].mean(axis=(0,1))
            for p,name in enumerate(NAMES):
                s=summary[(summary.policy==name)&(summary["T"]==T)&summary.environment.isin(meta.loc[mask,"id"])]
                lo,hi=np.quantile(boot[:,p,h],[.025,.975])
                policy_rows.append(dict(region=scope,policy=name,cells=int(mask.sum()),T=int(T),replications_per_environment=1024,
                    mean_regret=float(means[p]),ci_low=float(lo),ci_high=float(hi),median_regret=float(s.median_regret.mean()),
                    ES90=float(s.ES90.mean()),q95=float(s.q95.mean()),q90=float(s.q90.mean()),
                    late_failure_probability=float(s.late_failure_probability.mean()),late_failure_count=int(s.late_failure_count.sum()),optimal_pull_fraction=float(s.optimal_pull_fraction.mean()),
                    final_identification=float(s.final_identification.mean()),mean_native_seconds=float(s.mean_native_seconds.mean()),
                    mean_decision_seconds=float(s.mean_decision_seconds.mean())))
            for p,q in PAIRS:
                effect=boot[:,p,h]-boot[:,q,h]
                increment=effect-(boot[:,p,0]-boot[:,q,0])
                delta=samples[mask,:,p,h]-samples[mask,:,q,h]
                ci=np.quantile(effect,[.025,.975]);inc_ci=np.quantile(increment,[.025,.975])
                region_rows.append(dict(region=scope,policy=NAMES[p],comparator=NAMES[q],cells=int(mask.sum()),T=int(T),
                    mean_difference=float(means[p]-means[q]),ci_low=float(ci[0]),ci_high=float(ci[1]),
                    post20k_mean_difference=float((delta-(samples[mask,:,p,0]-samples[mask,:,q,0])).mean()),post20k_ci_low=float(inc_ci[0]),post20k_ci_high=float(inc_ci[1]),
                    paired_win_probability=float((delta<0).mean()),paired_tie_probability=float((delta==0).mean())))
    regions=pd.DataFrame(region_rows);policies=pd.DataFrame(policy_rows)
    regions.to_csv(A/"region_comparisons.csv",index=False);policies.to_csv(A/"region_policy_summary.csv",index=False)
    effects=[]
    for i,env in enumerate(cfg["environments"]):
        regime=DEPTH_REGIME_LABELS[0 if env["rho"]<1 else 2 if env["rho"]>1 else 1]
        for p,N in enumerate(HORIZONS[1:],1):
            effects.append(dict(environment=env["id"],gap=env["gap"],rho=env["rho"],N=N,regime=regime,T=200000,
                source=env["source_group"],mean_paired_regret_difference=float((samples[i,:,p,-1]-samples[i,:,0,-1]).mean())))
    effects=pd.DataFrame(effects);effects.to_csv(A/"environment_depth_effects.csv",index=False)
    curves=pd.read_csv(A/"curves.csv").merge(meta[["id","rho","source_group"]],left_on="environment",right_on="id")
    depth_curves=pd.read_csv(A/"depth_curves.csv")
    curves=curves.merge(depth_curves,on=["environment","policy","t"],validate="one_to_one")
    region_curves=[]
    tcrit=stats.t.ppf(.975,1023)
    for scope,mask in scopes(meta).items():
        frame=curves[curves.environment.isin(meta.loc[mask,"id"])].copy()
        for (policy,t),rows in frame.groupby(["policy","t"]):
            result=dict(region=scope,policy=policy,t=int(t),cells=len(rows))
            for key in ["mean_regret","mean_difference_vs_TS","depth_difference","optimal_pulls","inferior_pulls","optimal_mean","inferior_mean","optimal_uncertainty","inferior_uncertainty","leader_accuracy","next_optimal_probability","Z","optimal_gamma","inferior_gamma","optimal_bonus","inferior_bonus","floor_binding"]:
                result[key]=float(rows[key].mean()) if key in rows and rows[key].notna().any() else None
            for key,low,high in [("mean_regret","regret_ci_low","regret_ci_high"),("mean_difference_vs_TS","difference_ci_low","difference_ci_high"),("depth_difference","depth_ci_low","depth_ci_high")]:
                half=((rows[high]-rows[low])/2/tcrit).to_numpy()
                width=1.96*np.sqrt(np.sum(half**2))/len(rows)
                result[key+"_ci_low"]=result[key]-width;result[key+"_ci_high"]=result[key]+width
            region_curves.append(result)
    pd.DataFrame(region_curves).to_csv(A/"region_curves.csv",index=False)
    behavior=pd.read_csv(A/"action_differences.csv.gz").merge(meta[["id","rho","source_group"]],left_on="environment",right_on="id")
    first_switch=[]
    for scope,mask in scopes(meta).items():
        group=behavior[behavior.environment.isin(meta.loc[mask,"id"])]
        for name,rows in group.groupby("policy"):
            first_switch.append(dict(region=scope,policy=name,runs=len(rows),switched=int(rows.first_action_difference.notna().sum()),
                median_first_switch_decision=float(rows.first_action_difference.median()+1),
                pre20k_disagreement_fraction=float(rows.pre20k_disagreement_fraction.mean()),
                post20k_disagreement_fraction=float(rows.post20k_disagreement_fraction.mean())))
    pd.DataFrame(first_switch).to_csv(A/"first_switch_summary.csv",index=False)
    recovery=pd.read_csv(A/"recovery_after20k.csv.gz")
    recovery_rows=[]
    for scope,mask in scopes(meta).items():
        frame=recovery[recovery.environment.isin(meta.loc[mask,"id"])]
        for name,rows in frame.groupby("policy"):
            wrong=rows[rows.wrong_at_20k]
            recovery_rows.append(dict(region=scope,policy=name,runs=len(rows),wrong_at_20k=len(wrong),
                recovered_at_later_checkpoint=int(wrong.observed_recovery_after_20k.sum()),
                conditional_recovery_fraction=float(wrong.observed_recovery_after_20k.mean()) if len(wrong) else None,
                wrong20k_and_final_leader_correct=int(wrong.final_leader_correct.sum())))
    pd.DataFrame(recovery_rows).to_csv(A/"recovery_summary.csv",index=False)
    return meta,samples,bootstrap,summary,comparisons,regions,policies,effects


def save(fig,A,name):
    folder=A/"figures";folder.mkdir(exist_ok=True)
    for suffix in ["png","pdf","svg"]:
        fig.savefig(folder/(name+"."+suffix),dpi=180,bbox_inches="tight")
    plt.close(fig)


def style(axes):
    for ax in np.asarray(axes).ravel():
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.16)


def figures(cfg,out,meta,samples,boot,summary,comparisons,regions,policies,effects):
    A=out/"analysis"
    box=plot_depth_boxes(effects)
    box.subplots_adjust(top=.76)
    box.text(.55,.855,"T = 200,000 · 1,024 paired replications per environment",ha="center",fontsize=9)
    extent=float(np.abs(effects.mean_paired_regret_difference).max())
    ticks=[-1000,-300,-100,-30,-10,-3,-1,-.3,0,.3,1,3,10,30,100,300,1000]
    limits=box.axes[0].get_ylim()
    box.axes[0].set_yticks([tick for tick in ticks if limits[0]<=tick<=limits[1]])
    box.axes[0].set_ylim(limits)
    save(box,A,"depth_environment_box_strip")
    # The paper boxplot sets STIX globally; restore a font with Unicode subscripts.
    plt.rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"dejavusans"})
    # Conditional original-grid profiles retain the same nine points on both axes.
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    profile_rows=[]
    for row,key in enumerate(["gap","rho"]):
        for value in sorted(meta.iloc[:81][key].unique()):
            mask=(np.arange(108)<81)&np.isclose(meta[key],value)
            assert mask.sum()==9
            for p in range(4):
                for column,q in enumerate([4,0]):
                    if column==1 and p==0:
                        continue
                    point=float((samples[mask,:,p,-1]-samples[mask,:,q,-1]).mean())
                    ci=np.quantile((boot[mask,:,p,-1]-boot[mask,:,q,-1]).mean(axis=0),[.025,.975])
                    profile_rows.append(dict(axis=key,value=value,N=HORIZONS[p],comparator=NAMES[q],mean_difference=point,ci_low=ci[0],ci_high=ci[1]))
        frame=pd.DataFrame([r for r in profile_rows if r["axis"]==key])
        for column,q in enumerate([4,0]):
            ax=axes[row,column]
            for p,N in enumerate(HORIZONS):
                selected=frame[(frame.N==N)&(frame.comparator==NAMES[q])].sort_values("value")
                if selected.empty:continue
                ax.plot(selected.value,selected.mean_difference,"o-",ms=3,color=COLORS[p],label=LABELS[p])
                ax.fill_between(selected.value,selected.ci_low,selected.ci_high,color=COLORS[p],alpha=.12)
            ax.axhline(0,color="#777",lw=.8);ax.set_xscale("log")
            ax.set(xlabel="Reward gap Δ" if key=="gap" else "Variance ratio ρ = σ²₂/σ²₁",ylabel=f"Mean regret difference versus {LABELS[q]}")
            if key=="rho":ax.set_xticks([1/9,1/3,1,3,9],["1/9","1/3","1","3","9"])
    axes[0,0].legend(frameon=False,ncol=2)
    fig.suptitle("NIG planning depth · T = 200,000 · 1,024 paired replications per cell\nOriginal 81-cell grid; transferred c = 1.125, floor = 0.625, G = 50/arm")
    style(axes);save(fig,A,"nig_planning_depth_profiles")
    pd.DataFrame(profile_rows).to_csv(A/"axis_profiles.csv",index=False)
    curves=pd.read_csv(A/"region_curves.csv")
    fig,axes=plt.subplots(3,3,figsize=(14,11),layout="constrained")
    for column,(scope,label) in enumerate(REGIONS):
        for p,name in enumerate(NAMES):
            frame=curves[(curves.region==scope)&(curves.policy==name)&(curves.t>=100)]
            axes[0,column].plot(frame.t,frame.mean_regret,color=COLORS[p],label=LABELS[p])
            axes[0,column].fill_between(frame.t,frame.mean_regret_ci_low,frame.mean_regret_ci_high,color=COLORS[p],alpha=.10)
        mask=scopes(meta)[scope]
        for p in range(5):
            x=np.sort(samples[mask,:,p,-1].ravel())
            axes[1,column].step(x,np.arange(1,len(x)+1)/len(x),where="post",color=COLORS[p],label=LABELS[p])
        for p in [1,2,3]:
            x=np.sort((samples[mask,:,p,-1]-samples[mask,:,0,-1]).ravel())
            axes[2,column].step(x,np.arange(1,len(x)+1)/len(x),where="post",color=COLORS[p],label=LABELS[p])
        axes[0,column].set(title=label,xscale="log",xlabel="Decisions",ylabel="Mean cumulative pseudo-regret")
        axes[0,column].axvline(20000,color="#888",lw=.8,ls="--")
        axes[1,column].set(xscale="asinh",xlabel="Final cumulative pseudo-regret (asinh scale)",ylabel="ECDF across equally weighted cells and replications")
        axes[2,column].axvline(0,color="#888",lw=.8)
        axes[2,column].set(xscale="asinh",xlabel="Final paired regret difference from N = 2 (asinh scale)",ylabel="ECDF across equally weighted cells and replications")
        for row in [1,2]:
            ax=axes[row,column];limits=ax.get_xlim()
            ticks=[-10000,-1000,-100,-10,0,10,100,1000,10000]
            visible=[tick for tick in ticks if limits[0]<=tick<=limits[1]]
            ax.set_xticks(visible,[str(tick) for tick in visible]);ax.xaxis.set_minor_locator(NullLocator());ax.set_xlim(limits)
    axes[0,0].legend(frameon=False,ncol=2);axes[2,0].legend(frameon=False)
    fig.suptitle("Long-run regret and distributions · all 108 environments, 36 per variance regime")
    style(axes);save(fig,A,"regret_diagnostics")
    fig,axes=plt.subplots(3,3,figsize=(14,10),layout="constrained")
    for column,(scope,label) in enumerate(REGIONS):
        for p in range(4):
            frame=curves[(curves.region==scope)&(curves.policy==NAMES[p])&(curves.t>=100)&(curves.t<200000)]
            for row,key in enumerate(["leader_accuracy","next_optimal_probability","Z"]):
                axes[row,column].plot(frame.t,frame[key],color=COLORS[p],label=LABELS[p])
        for row,ylabel in enumerate(["Posterior leader accuracy","Optimal-arm choice probability at checkpoints","Mean shared scale Z(k)"]):
            axes[row,column].set(xscale="log",xlabel="Decisions",ylabel=ylabel)
            axes[row,column].axvline(20000,color="#888",ls="--",lw=.7)
        axes[0,column].set_title(label)
    axes[0,0].legend(frameon=False,ncol=2)
    fig.suptitle("Action, belief and adaptive exploration diagnostics · T = 200,000")
    style(axes);save(fig,A,"mechanism_diagnostics")
    fig,axes=plt.subplots(4,3,figsize=(14,13),layout="constrained")
    for column,(scope,label) in enumerate(REGIONS):
        mask=scopes(meta)[scope];truth=float(meta.loc[mask,"gap"].mean()/2)
        for p in range(5):
            frame=curves[(curves.region==scope)&(curves.policy==NAMES[p])&(curves.t>=100)&(curves.t<200000)]
            for arm,linestyle in [("optimal","-"),("inferior","--")]:
                reference=truth if arm=="optimal" else -truth
                axes[0,column].plot(frame.t,frame[arm+"_mean"]-reference,color=COLORS[p],ls=linestyle,label=LABELS[p] if arm=="optimal" else None)
                axes[1,column].plot(frame.t,frame[arm+"_uncertainty"],color=COLORS[p],ls=linestyle)
                if p<4:
                    axes[2,column].plot(frame.t,frame[arm+"_gamma"],color=COLORS[p],ls=linestyle)
            if p<4:
                axes[3,column].plot(frame.t,frame.inferior_bonus-frame.optimal_bonus,color=COLORS[p])
        for row,ylabel in enumerate(["Mean posterior error μᵢ − θᵢ","Mean posterior uncertainty","Mean adaptive exploration coefficient γᵢ","Inferior minus optimal mean bonus"]):
            axes[row,column].set(xscale="log",xlabel="Decisions",ylabel=ylabel)
            axes[row,column].axvline(20000,color="#888",ls="--",lw=.7)
        axes[0,column].set_title(label);axes[0,column].axhline(0,color="#888",lw=.7);axes[1,column].set_yscale("log")
    axes[0,0].legend(frameon=False,ncol=2)
    fig.suptitle("Beliefs and exploration · solid: optimal arm; dashed: inferior arm\nT = 200,000; fixed historical policies and priors")
    style(axes);save(fig,A,"belief_diagnostics")
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout="constrained")
    for column,(scope,label) in enumerate(REGIONS):
        for p in [1,2,3]:
            frame=regions[(regions.region==scope)&(regions.policy==NAMES[p])&(regions.comparator=="MPB_N2")].sort_values("T")
            for row,key in enumerate(["mean_difference","post20k_mean_difference"]):
                low="ci_low" if row==0 else "post20k_ci_low";high="ci_high" if row==0 else "post20k_ci_high"
                axes[row,column].plot(frame["T"],frame[key],"o-",color=COLORS[p],label=LABELS[p])
                axes[row,column].fill_between(frame["T"],frame[low],frame[high],color=COLORS[p],alpha=.15)
        for row in range(2):
            axes[row,column].axhline(0,color="#888",lw=.7)
            axes[row,column].set(xscale="log",xlabel="Decision horizon T",ylabel="Cumulative difference versus N = 2" if row==0 else "Difference in regret accrued after 20k")
            axes[row,column].set_xticks([20000,50000,100000,200000],["20k","50k","100k","200k"])
            axes[row,column].xaxis.set_minor_locator(NullLocator())
        axes[0,column].set_title(label)
    axes[0,0].legend(frameon=False)
    fig.suptitle("Does the depth effect persist after 20,000 decisions?\nFixed policies, identical prefixes; pointwise stratified paired bootstrap 95% intervals")
    style(axes);save(fig,A,"duration_effects")
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    equal=meta[np.isclose(meta.rho,1)]
    for p,name in enumerate(NAMES):
        frame=summary[(summary.environment.isin(equal.id))&(summary.policy==name)&(summary["T"]==200000)].merge(equal[["id","gap"]],left_on="environment",right_on="id").sort_values("gap")
        axes[0].plot(frame.gap,frame.mean_regret,"o-",ms=2.5,color=COLORS[p],label=LABELS[p])
        if p in [1,2,3]:
            paired=comparisons[(comparisons.environment.isin(equal.id))&(comparisons.policy==name)&(comparisons.comparator=="MPB_N2")&(comparisons["T"]==200000)].merge(equal[["id","gap"]],left_on="environment",right_on="id").sort_values("gap")
            axes[1].plot(paired.gap,paired.mean_difference,"o-",ms=2.5,color=COLORS[p],label=LABELS[p])
    for ax in axes:ax.set(xscale="log",xlabel="Reward gap Δ")
    axes[0].set_ylabel("Mean cumulative pseudo-regret");axes[1].set_ylabel("Mean paired difference from N = 2");axes[1].axhline(0,color="#888",lw=.7)
    axes[0].legend(frameon=False,ncol=2);axes[1].legend(frameon=False)
    fig.suptitle("All 36 equal-variance environments · T = 200,000 · 1,024 paired replications\nNine historical anchors plus 27 added gaps; TS now evaluated in all cells")
    style(axes);save(fig,A,"equal_variance_gap_profiles")
    eq=policies[(policies.region=="rho=1")&(policies["T"]==200000)].set_index("policy")
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for key,label,marker in [("mean_regret","Mean","o-"),("q90","Within-cell 90th percentile","s--"),("ES90","Within-cell worst-decile mean","^:")]:
        axes[0].plot(HORIZONS,eq.loc[NAMES[:4],key],marker,label=label,ms=4)
    axes[0].set(ylabel="Average within-environment pseudo-regret",title="Outcomes and tail risk");axes[0].legend(frameon=False,fontsize=8)
    axes[1].plot(HORIZONS,1000*eq.loc[NAMES[:4],"mean_native_seconds"],"o-")
    axes[1].set(ylabel="Mean native episode time (ms)",title="Simulation cost")
    axes[2].plot(HORIZONS,1e6*eq.loc[NAMES[:4],"mean_decision_seconds"],"o-")
    axes[2].set(ylabel="Mean native decision time (μs)",title="Planning cost")
    for ax in axes:ax.set(xlabel="Planning horizon N",xticks=HORIZONS)
    fig.suptitle("Equal-variance outcomes and recorded runtime · 36 fixed environments · T = 200,000")
    style(axes);save(fig,A,"equal_variance_cost_and_tail")
    return ["depth_environment_box_strip","nig_planning_depth_profiles","duration_effects","regret_diagnostics","mechanism_diagnostics","belief_diagnostics","paired_examples","equal_variance_gap_profiles","equal_variance_cost_and_tail"]


def examples(cfg,out,meta,samples):
    A=out/"analysis";delta=samples[:,:,3,-1]-samples[:,:,0,-1]
    fig,axes=plt.subplots(3,2,figsize=(13,10),layout="constrained")
    cases=[]
    for column,(role,flat) in enumerate([("Largest depth advantage",np.argmin(delta)),("Largest depth disadvantage",np.argmax(delta))]):
        e,rep=np.unravel_index(flat,delta.shape);env=cfg["environments"][e]
        raw=out/"evaluation/raw"/env["id"]/f"{rep//8*8:04d}.npz.zst"
        with open_raw(raw) as stored:a=unpack_arrays(stored)
        row=a["replication_ids"].tolist().index(rep);cp=a["observations"]
        for p in [0,3,4]:
            actions=np.unpackbits(a[f"p{p}_action_bits"][row],count=200000,bitorder="little")
            regret=env["gap"]*actions.cumsum();ix=np.unique(np.r_[np.arange(20000),np.arange(20000,200000,100),199999])
            axes[0,column].plot(ix+1,regret[ix],color=COLORS[p],label=LABELS[p])
            state=a[f"p{p}_states"][row]
            for arm in range(2):
                axes[1,column].plot(cp,state[:,0,arm],color=COLORS[p],ls="-" if arm==0 else "--",label=LABELS[p]+(" optimal" if arm==0 else " inferior"))
            if p in [0,3]:
                bonus=a[f"p{p}_coefficient"][row,None].T/np.sqrt(state[:,1])
                axes[2,column].plot(cp,bonus[:,1]-bonus[:,0],color=COLORS[p],label=LABELS[p])
        axes[0,column].set_title(f"{role}\nΔ = {env['gap']:.4g}, ρ = {env['rho']:.4g}, replication {rep}")
        for row,ylabel in enumerate(["Cumulative pseudo-regret","Posterior means","Inferior minus optimal exploration bonus"]):
            axes[row,column].set(xscale="log",xlabel="Decisions",ylabel=ylabel)
            axes[row,column].axvline(20000,color="#888",ls="--",lw=.7);axes[row,column].legend(frameon=False,fontsize=7)
        cases.append(dict(role=role,environment=env["id"],replication=int(rep),N10_minus_N2=float(delta[e,rep])))
    fig.suptitle("Post hoc paired extremes explain mechanisms; they are not typical trajectories")
    style(axes);save(fig,A,"paired_examples");atomic_json(A/"examples.json",cases)


def written_report(cfg,out,meta,summary,regions,policies,records,names):
    A=out/"analysis";T=200000
    paragraphs=[
        "This fixed-policy continuation runs N = 2, 3, 5 and 10 and TS for 200,000 decisions in all 108 existing environments, with 1,024 paired replications per cell. All four MPBs retain c = 1.125, scale floor 0.625, G = 50 observations per arm and the common NIG(0,1,3,2) prior. TS has no forced warm-up. Every warm-up observation counts in T and regret.",
        "The native libraries, fully relaxed planning, largest-first-allocation action rule, predicted rewards, real-time clock and numerical tie rules are unchanged. The real posterior-mean leader fixes Z(k) during each solve. These are the historical named implementations, with N2-transferred calibration; there is no depth-specific retuning or final-data policy selection.",
        "Every historical action prefix, saved posterior, pull count and available mechanism counter through 20,000 decisions is verified exactly. Plans, objectives, C and Z are compared before the short-run terminal point; the short terminal posterior is compared, while its undefined terminal plan is excluded. TS prefixes are also verified in the original 81 cells. The 27 added cells retain their own seed scheme and add a paired TS baseline. The same 1,024 trajectories continue; later horizons are not independent replications.",
        "The expanded grid equally weights 108 environments, comprising 36 in each variance regime. The original 81-cell grid has nine equal-variance cells and 36 in each unequal-variance regime. Both summaries are retained; differences between these weighting schemes must not be attributed to a change in decision horizon. All intervals are conditional on these fixed historical environments.",
    ]
    for scope,label in [("expanded108","Expanded 108-cell grid"),("original81","Original 81-cell grid"),*REGIONS]:
        effects=regions[(regions.region==scope)&(regions.comparator=="MPB_N2")&(regions["T"]==T)].set_index("policy")
        text="; ".join(f"{LABELS[NAMES.index(p)]}: {r.mean_difference:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" for p,r in effects.iterrows())
        paragraphs.append(f"{label}: final mean regret differences from N = 2, with pointwise 95% stratified paired bootstrap intervals, are {text}.")
    for scope,label in REGIONS:
        row=regions[(regions.region==scope)&(regions.policy=="MPB_N10")&(regions.comparator=="MPB_N2")&(regions["T"]==T)].iloc[0]
        paragraphs.append(f"{label}: the N = 10 minus N = 2 difference in additional regret after 20k is {row.post20k_mean_difference:+.3f}, with paired bootstrap 95% interval [{row.post20k_ci_low:+.3f}, {row.post20k_ci_high:+.3f}]. This subtracts the verified shared-prefix effect and tests whether the early depth difference keeps changing.")
    paragraphs += [
        "The primary family contains 324 cell comparisons of N = 3, 5 or 10 against N = 2 at 200k, adjusted together with Holm. Each MPB-minus-TS family is separate. Earlier horizons, regional intervals, medians and tail estimates are descriptive secondary analyses. Negative mean differences favor the named policy; a lower median can coexist with a worse mean because of costly rare runs.",
        "Reports retain marginal ECDFs, paired differences, six quantiles and ES90, action differences, posterior learning, floor binding and recovery. Late failure means at most 10% optimal-arm pulls in the final 2,000 decisions at each reporting time. Recovery is checkpoint-censored; a later correct checkpoint does not establish uninterrupted correct identification. Runtime columns always describe complete 200k episodes, including when displayed beside an earlier reporting checkpoint; no separate prefix runtime is claimed. Recorded timing describes this implementation and workload, not an isolated hardware comparison.",
        "The next investigation should follow the observed mechanism: persistent effects after 20k motivate analysis of recovery and rare trajectories; effects that settle into fixed offsets suggest an early initialization or exploration mechanism. Deeper planning is not assumed to help. Any proposed change to exploration or depth-specific tuning requires a separate calibration and evaluation; this continuation does not select a replacement policy.",
    ]
    atomic_json(A/"interpretation.json",dict(status="complete",T=T,replications=1024,environments=108,interpretation=paragraphs))
    (A/"interpretation.txt").write_text("\n\n".join(paragraphs)+"\n")
    setup=dict(T=T,replications_per_environment=1024,environments=108,policies=POLICIES,prior=cfg["prior"],
        initialization=cfg["initialization"],randomness_by_group=cfg["randomness_by_group"],formulation=cfg["formulation"],inference=cfg["inference"],
        preflight=read(out/"preflight.json"),prefix_policy_histories_verified=sum(r["historical_policy_prefixes_verified"] for r in records))
    atomic_json(A/"setup.json",setup)
    html=["<!doctype html><html lang='en'><meta charset='utf-8'><title>NIG planning depth to 200,000 decisions</title>",
        "<style>body{font:16px system-ui;line-height:1.55;max-width:1400px;margin:35px auto;padding:0 24px}img{max-width:100%}table{display:block;overflow:auto;border-collapse:collapse;font-size:12px}td,th{padding:5px;border:1px solid #ddd}pre{white-space:pre-wrap}details{margin:16px 0}</style>",
        "<h1>NIG planning depth: T = 200,000</h1>","<p><a href='report.ipynb'>Executed notebook</a> · <a href='region_comparisons.csv'>Regional paired comparisons</a> · <a href='summary.csv'>All policy summaries</a> · <a href='cell_comparisons.csv'>All cell comparisons</a> · <a href='../protocol.json'>Frozen protocol</a></p>"]
    html += ["<p>"+escape(p)+"</p>" for p in paragraphs]
    html += ["<h2>Performance, learning, tails and computational cost</h2>"]
    html += [f"<img loading='lazy' src='figures/{name}.png' alt='{name.replace('_',' ')}'>" for name in names]
    html += ["<h2>Evaluation setup</h2><pre>"+escape(json.dumps(setup,indent=2))+"</pre>","<h2>Regional results</h2>",policies[policies["T"]==T].round(5).to_html(index=False),regions[regions["T"]==T].round(5).to_html(index=False)]
    for env in cfg["environments"]:
        html += ["<details><summary>"+escape(f"Δ={env['gap']:.6g}, ρ={env['rho']:.6g}; {env['source_group']}")+"</summary>",summary[(summary.environment==env["id"])&(summary["T"]==T)].round(5).to_html(index=False),"</details>"]
    html.append("</html>");(A/"report.html").write_text("\n".join(html))
    book=nbformat.v4.new_notebook()
    book.cells=[nbformat.v4.new_markdown_cell("# NIG planning horizons to 200,000 decisions\n\n"+paragraphs[0]),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json,pandas as pd\nfrom IPython.display import display,Image,Markdown\n"+f"A=Path({str(A)!r})\n"+"display(json.loads((A/'setup.json').read_text()))\ndisplay(pd.read_csv(A/'environments.csv'))"),
        nbformat.v4.new_markdown_cell("## Fixed formulation, pairing and prefix verification\n\n"+"\n\n".join(paragraphs[1:4])),
        nbformat.v4.new_markdown_cell("## Performance, paired inference and horizon-dependent effects"),
        nbformat.v4.new_code_cell("for name in ['depth_environment_box_strip','nig_planning_depth_profiles','duration_effects','regret_diagnostics']:\n    display(Image(filename=str(A/'figures'/(name+'.png'))))\ndisplay(pd.read_csv(A/'region_comparisons.csv'))\ndisplay(pd.read_csv(A/'cell_comparisons.csv'))"),
        nbformat.v4.new_markdown_cell("## Actions, beliefs, adaptive exploration, recovery and failures"),
        nbformat.v4.new_code_cell("for name in ['mechanism_diagnostics','belief_diagnostics','paired_examples']:\n    display(Image(filename=str(A/'figures'/(name+'.png'))))\ndisplay(pd.read_csv(A/'recovery_summary.csv'))\ndisplay(pd.read_csv(A/'action_differences.csv.gz').groupby('policy')[['pre20k_disagreement_fraction','post20k_disagreement_fraction']].mean())"),
        nbformat.v4.new_markdown_cell("## Equal-variance robustness and computational cost"),
        nbformat.v4.new_code_cell("for name in ['equal_variance_gap_profiles','equal_variance_cost_and_tail']:\n    display(Image(filename=str(A/'figures'/(name+'.png'))))\ndisplay(pd.read_csv(A/'region_policy_summary.csv'))"),
        nbformat.v4.new_markdown_cell("## Standard final summary\n\nAll cells and policies retain mean intervals, SD, six quantiles, medians, ES90, late failures, paired effects/win rates, action allocation, identification, posterior uncertainty and cost. Prior/arm-count tuning and Nash regret are outside this experiment."),
        nbformat.v4.new_code_cell("display(pd.read_csv(A/'summary.csv'))"),
        nbformat.v4.new_markdown_cell("## Interpretation and next investigation"),
        nbformat.v4.new_code_cell("for text in json.loads((A/'interpretation.json').read_text())['interpretation']:\n    display(Markdown(text))")]
    book.metadata.kernelspec=dict(display_name="Python 3",language="python",name="python3")
    from report_two_arm_atlas_extension import execute_book
    execute_book(book,A);nbformat.write(book,A/"report.ipynb")
    atomic_json(A/"notebook_execution.json",dict(status="passed",clean_process=True,top_to_bottom=True,source_sha256=digest(A/"report.ipynb")))
    return paragraphs


def main(out=OUT,workers=4):
    out=Path(out).resolve();cfg=verify(out);A=out/"analysis";A.mkdir(exist_ok=True)
    progress=read(out/"evaluation/progress.json")
    assert progress["status"]=="complete" and progress["completed"]==108*1024
    records=[];started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        pending=[pool.submit(cell_job,(cfg,str(out),eid)) for eid in cfg["evaluation_ids"]]
        for future in as_completed(pending):
            records.append(future.result())
            state=dict(status="running",completed=len(records),total=108,elapsed_seconds=time.perf_counter()-started)
            atomic_json(A/"progress.json",state);print(json.dumps(state),flush=True)
    data=aggregate(cfg,out)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"svg.fonttype":"none","pdf.fonttype":42}):
        names=figures(cfg,out,*data)
        examples(cfg,out,data[0],data[1])
    paragraphs=written_report(cfg,out,data[0],data[3],data[5],data[6],records,names)
    assert sum(r["historical_policy_prefixes_verified"] for r in records)==525312
    atomic_json(A/"completion.json",dict(status="complete",environments=108,replications=1024,T=200000,
        all_raw_hashes_and_replication_ids_verified=True,all_saved_20k_prefixes_verified=True,
        historical_policy_prefixes=525312,new_TS_prefixes_without_historical_reference=27648,
        original_20k_endpoint_samples_exactly_equal=True,all_policies_and_parameters_unchanged=True,
        notebook_executed=True,elapsed_seconds=time.perf_counter()-started,
        source_sha256=digest(Path(__file__)),
        artifact_sha256={str(p.relative_to(A)):digest(p) for p in [*A.glob('*'),*(A/'figures').glob('*')] if p.is_file() and p.name not in ['completion.json','progress.json']}))
    shutil.copy2(Path(__file__),A/"analysis_source.py")
    atomic_json(A/"progress.json",dict(status="complete",completed=108,total=108))
    print(json.dumps(dict(status="complete",report=str(A/"report.html"))),flush=True)


def render_only(out=OUT):
    """Refresh presentation from verified saved statistics, without simulations."""
    out=Path(out).resolve();cfg=verify(out);A=out/"analysis"
    completion=read(A/"completion.json")
    assert completion["status"]=="complete"
    for name in ["regret_samples.npz","stratified_bootstrap.npz","summary.csv","cell_comparisons.csv","region_comparisons.csv"]:
        assert digest(A/name)==completion["artifact_sha256"][name]
    meta=pd.read_csv(A/"environments.csv")
    with np.load(A/"regret_samples.npz") as data:samples=data["regret"]
    with np.load(A/"stratified_bootstrap.npz") as data:boot=data["policy_mean"]
    summary=pd.read_csv(A/"summary.csv");comparisons=pd.read_csv(A/"cell_comparisons.csv")
    regions=pd.read_csv(A/"region_comparisons.csv");policies=pd.read_csv(A/"region_policy_summary.csv")
    effects=pd.read_csv(A/"environment_depth_effects.csv")
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"svg.fonttype":"none","pdf.fonttype":42}):
        figures(cfg,out,meta,samples,boot,summary,comparisons,regions,policies,effects)
        examples(cfg,out,meta,samples)
    from report_two_arm_atlas_extension import execute_book
    book=nbformat.read(A/"report.ipynb",as_version=4);execute_book(book,A);nbformat.write(book,A/"report.ipynb")
    atomic_json(A/"notebook_execution.json",dict(status="passed",clean_process=True,top_to_bottom=True,source_sha256=digest(A/"report.ipynb")))
    shutil.copy2(Path(__file__),A/"render_source.py")
    completion.update(figure_renderer_sha256=digest(Path(__file__)),presentation_refresh_only=True)
    completion["artifact_sha256"]={str(p.relative_to(A)):digest(p) for p in [*A.glob('*'),*(A/'figures').glob('*')] if p.is_file() and p.name not in ['completion.json','progress.json']}
    atomic_json(A/"completion.json",completion)
    print(json.dumps(dict(status="complete",mode="render_only",simulations=0)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,default=OUT);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--render-only",action="store_true")
    a=p.parse_args();render_only(a.output) if a.render_only else main(a.output,a.workers)
