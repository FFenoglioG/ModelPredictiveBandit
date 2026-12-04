"""Recompute the four paper comparisons from the atlas's paired trial endpoints.

Example from the empirical_results directory:
python empirical_atlas/code/scripts/reproduce_paper_benchmarks.py --assets empirical_atlas/assets --output rebuilt
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ARMS = [2, 5, 10, 20]
ARM_COLORS = ["#156b87", "#a53823", "#585260", "#658431", "#935292", "#bd710c"]
ARM_MARKERS = ["o", "s", "^", "D", "v", "P"]
ARM_LINES = ["-", "--", "-.", ":", "--", "--"]
SWEEP_COLORS = ["#24699b", "#b34928", "#67497b", "#328069"]
SWEEP_MARKERS = ["o", "s", "^", "D"]
SWEEP_LINES = ["-", "--", "-.", ":"]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.spines.right":False,
                     "axes.spines.top":False, "axes.labelsize":9, "axes.titlesize":9.2,
                     "xtick.labelsize":8, "ytick.labelsize":8, "legend.fontsize":8,
                     "legend.frameon":False, "axes.linewidth":.7})


def arm_statistics(folder):
    config = json.loads((folder/"protocol.json").read_text())
    names = config["policies"]
    frame = pd.read_csv(folder/"paired_endpoints.csv.gz").sort_values(["environment","rep","M"])
    index = pd.MultiIndex.from_product([range(24),range(256),ARMS])
    assert pd.MultiIndex.from_frame(frame[["environment","rep","M"]]).equals(index)
    values = frame[names].to_numpy().reshape(24,256,4,len(names))
    rules = config["bootstrap"]
    count = len(rules["initial_policies"])
    n = rules["initial_draws"]
    rng = np.random.default_rng(rules["initial_seed"])
    boot = np.zeros((n,4,count))
    for environment in values:
        draws = rng.integers(256,size=(n,256))
        boot += environment[draws,:,:count].mean(axis=1)/24
    rng = np.random.default_rng(rules["additional_seed"])
    weights = rng.multinomial(256,np.full(256,1/256),size=(rules["additional_draws"],24))
    means, contrasts = [], []
    for p,name in enumerate(names):
        data = values[...,p]
        if p<count:
            distribution = boot[:,:,p]
            differences = boot[:,:,0]-distribution
        else:
            distribution = np.einsum("ber,erm->bm",weights,data)/(24*256)
            differences = np.einsum("ber,erm->bm",weights,values[...,0]-data)/(24*256)
        lower,upper = np.quantile(distribution,[.025,.975],axis=0)
        low_diff,high_diff = np.quantile(differences,[.025,.975],axis=0)
        for j,m in enumerate(ARMS):
            means.append([m,name,data[:,:,j].mean(),lower[j],upper[j]])
            if p:
                contrasts.append([m,name,(values[:,:,j,0]-data[:,:,j]).mean(),low_diff[j],high_diff[j]])
    return (pd.DataFrame(means,columns=["M","policy","mean_regret","ci_low","ci_high"]),
            pd.DataFrame(contrasts,columns=["M","comparator","difference","ci_low","ci_high"]))


def draw_arms(assets,out):
    fig,axes = plt.subplots(1,2,figsize=(8.8,3.55),layout="constrained")
    for ax,model,title in zip(axes,["BB","NIG"],["Beta–Bernoulli","Normal–Inverse-Gamma"]):
        study = model+"_arm_count"
        means,diffs = arm_statistics(assets/study)
        means.to_csv(out/(study+"-policy_summary.csv"),index=False)
        diffs.to_csv(out/(study+"-paired_differences.csv"),index=False)
        for i,(name,group) in enumerate(means.groupby("policy",sort=False)):
            color,marker,style = ARM_COLORS[i],ARM_MARKERS[i],ARM_LINES[i]
            if model=="NIG" and name=="Honda–Takemura TS":
                color,marker,style = "#924b93","s","--"
            if model=="NIG" and name=="CHK":
                color,marker,style = "#ac6b05","^","-."
            y = group.mean_regret
            ax.errorbar(group.M,y,yerr=[y-group.ci_low,group.ci_high-y],color=color,marker=marker,
                        linestyle=style,lw=1.5,ms=4,capsize=2,elinewidth=.8,label=name)
        ax.set(xticks=ARMS,xlabel="Number of arms",title=title)
        ax.title.set_weight("bold")
        ax.legend(ncol=1)
    axes[0].set_ylabel("Mean final cumulative pseudo-regret")
    fig.suptitle("Regret by number of arms, N = 2, T = 20,000\n256 paired replications per environment",
                 fontsize=9.6,fontweight="normal")
    fig.savefig(out/"figure-03-arm-count-benchmarks.png",dpi=420)
    plt.close(fig)


def sweep_statistics(folder):
    names = json.loads((folder/"protocol.json").read_text())["policies"]
    raw = pd.read_csv(folder/"paired_endpoints.csv.gz")
    rng = np.random.default_rng(20261203)
    rows = []
    for phase in ["initial","followup"]:
        for position,group in raw[raw.study==phase].groupby("position"):
            samples,observed = [],[]
            for _,cell in group.groupby("environment"):
                cell = cell.sort_values("rep")
                assert list(cell.rep)==list(range(2048))
                values = cell[names].to_numpy()
                observed.append([values.mean(axis=0),np.median(values,axis=0)])
                batches = []
                for _ in range(24):
                    resample = values[rng.integers(2048,size=(50,2048))]
                    stats = np.stack([resample.mean(axis=1),np.median(resample,axis=1)],axis=1)
                    batches.append(stats[:,:,:1]-stats[:,:,1:])
                samples.append(np.concatenate(batches))
            stats = np.mean(observed,axis=0)
            lo,hi = np.quantile(np.mean(samples,axis=0),[.025,.975],axis=0)
            for k,metric in enumerate(["mean","median"]):
                for i,name in enumerate(names[1:]):
                    rows.append([phase,position,metric,name,stats[k,0],stats[k,i+1],
                                 stats[k,0]-stats[k,i+1],lo[k,i],hi[k,i]])
    return pd.DataFrame(rows,columns=["study","position","metric","comparator","mpb_regret","baseline_regret",
                                      "difference","ci_low","ci_high"])


def draw_sweep(model,assets,out):
    study = model+"_2_arm"
    contrasts = sweep_statistics(assets/study)
    contrasts.to_csv(out/(study+"-paired_differences.csv"),index=False)
    bb = model=="BB"
    fig,axes = plt.subplots(2,2,figsize=(8.8,5.75),layout="constrained")
    settings = "cᵥ = 0.375, N = 2, G = 10 per arm" if bb else "c = 1.125, scale floor = 0.625, N = 2, G = 50 per arm"
    fig.suptitle(f"{model} two-arm sweeps\n{settings}, T = 20,000 · 2,048 paired replications per environment",
                 fontsize=9.6,fontweight="normal")
    for row,phase in enumerate(["initial","followup"]):
        for col,metric in enumerate(["mean","median"]):
            ax = axes[row,col]
            ax.set_title(["Mean performance","Median performance"][col],weight="bold")
            if row==0 or not bb:
                ax.set_xscale("log")
            ax.axhline(0,color="#777777",lw=.65,zorder=0)
            group = contrasts[(contrasts.study==phase)&(contrasts.metric==metric)]
            if row==0:
                ts = group[group.comparator==("Beta TS" if bb else "NIG TS")]
                shaded = ts.position[(10 if bb else 50)*ts.position>ts.baseline_regret]
                if len(shaded):
                    ax.axvspan(shaded.min(),ts.position.max(),color="#eac776",alpha=.26,linewidth=0,zorder=-1)
            for i,(name,g) in enumerate(group.groupby("comparator",sort=False)):
                ax.fill_between(g.position,g.ci_low,g.ci_high,color=SWEEP_COLORS[i],alpha=.14,lw=0)
                ax.plot(g.position,g.difference,marker=SWEEP_MARKERS[i],ls=SWEEP_LINES[i],color=SWEEP_COLORS[i],
                        ms=3.1,lw=1.25,label="HT-TS" if name=="Honda–Takemura TS" else name)
            if row==0:
                ticks,labels,xlabel=[.01,.05,.1,.2,.3,.5,.7,.9],[".01",".05",".10",".20",".30",".50",".70",".90"],"Mean gap Δ"
            elif bb:
                ticks=[.125,.23,.32,.41,.5,.59,.68,.77,.875]
                labels,xlabel=[".125",".23",".32",".41",".50",".59",".68",".77",".875"],"Mean midpoint (Δ = 0.20)"
            else:
                ticks,labels,xlabel=[1/9,1/3,1,3,9],["1/9","1/3","1","3","9"],"Runner-up / best variance (Δ = 0.30)"
            ax.set_xticks(ticks,labels)
            ax.set_xlabel(xlabel)
            ax.minorticks_off()
        axes[row,0].set_ylabel("Mean MPB − benchmark regret")
        axes[row,1].set_ylabel("MPB − benchmark median regret")
    axes[0,0].legend(loc="best",ncol=2)
    design = ("Gap sweep centered at 0.5. Midpoint sweep at Δ = 0.20." if bb else
              "Gap sweep equally weights ρ = 1/3, 1 and 3. Variance-ratio sweep at Δ = 0.30.")
    fig.set_layout_engine("constrained",rect=(0,.085,1,.915))
    fig.text(.5,.015,design+" Negative values favor MPB.\nBands show pointwise 95% paired bootstrap intervals. "
             "Amber marks gaps where MPB warm-up regret exceeds the TS statistic.",ha="center",va="bottom",fontsize=7.4,linespacing=1.35)
    filename = "figure-04-bb-two-arm-sweeps.png" if bb else "figure-05-nig-two-arm-sweeps.png"
    fig.savefig(out/filename,dpi=420)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True,help="Atlas assets directory")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--study",choices=("all","arms","BB","NIG"),default="all")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.study in ("all","arms"):
        draw_arms(args.assets,args.output)
    for model in ["BB","NIG"]:
        if args.study in ("all",model):
            draw_sweep(model,args.assets,args.output)
