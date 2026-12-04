"""Draw the mass-75 paper figure from confirmation-replicates.csv."""
import csv
from collections import defaultdict
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, StrMethodFormatter
import numpy as np

STYLES = (("theorem", "Bound-selected MPB", "#0072B2", "o"),
          ("calibrated", "Calibrated MPB", "#00836C", "s"),
          ("TS", "TS", "#D55E00", "^"))
plt.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix",
                     "font.size":10, "axes.titlesize":12, "xtick.labelsize":10, "ytick.labelsize":10})


def load_trials(phase):
    groups = defaultdict(dict)
    with (HERE / f"{phase}-replicates.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = (int(r["mass"]), r["pattern"], int(r["horizon"]), r["policy"])
            rep = int(r["rep"])
            assert rep not in groups[key]
            groups[key][rep] = (float(r["regret"]), int(r["late_failure"]), int(r["high_optimal_share"]))
    return groups


def axes_style(ax, labels, rates):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE2E7", lw=.5)
    ax.set(xlim=(-.48, len(labels)-.52), xticks=range(len(labels)), xticklabels=labels)
    if rates:
        ax.set(ylim=(-6,108), yticks=[0,25,50,75,100])
    else:
        ax.set_yscale("asinh", linear_width=50)
        ax.set(ylim=(-15,27000), yticks=[0,50,500,3000,20000])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_minor_locator(NullLocator())


def panels(ax_regret, ax_rate, groups, cases, labels):
    axes_style(ax_regret, labels, False)
    axes_style(ax_rate, labels, True)
    for idx, (mass, pattern, horizon) in enumerate(cases):
        for offset, (policy, _, color, marker) in zip((-.19,0,.19), STYLES):
            x = idx + offset
            group = groups[mass,pattern,horizon,policy]
            ids = sorted(group)
            assert len(ids) == 256
            values = [group[i][0] for i in ids]
            ax_regret.boxplot(values, positions=[x], widths=.136, manage_ticks=False,
                    patch_artist=True, showfliers=False, zorder=3,
                    boxprops=dict(facecolor=to_rgba(color,.15), edgecolor=color, linewidth=.65),
                    medianprops=dict(color=color,linewidth=1.05),
                    whiskerprops=dict(color=color,linewidth=.65), capprops=dict(color=color,linewidth=.65))
            jitter = np.random.default_rng(901+idx).uniform(-.06,.06,len(ids))
            ax_regret.scatter(x+jitter, values, s=2.6, marker=marker, color=color,
                              alpha=.25, linewidths=0, zorder=2)
            initial = groups[mass,pattern,20000,policy]
            events = [group[i][2] for i in ids if initial[i][1]]
            assert len(events)==(243 if policy=="theorem" else 256)
            ax_rate.plot(x, 100*np.mean(events), marker=marker, ms=3.5, color=color)


def legend(fig):
    handles = [Line2D([],[],ls="none",marker=m,color=c,ms=3.6,label=s) for _,s,c,m in STYLES]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.53,1.005),ncol=3,
               fontsize=10,handletextpad=.35,columnspacing=1.65,borderpad=.3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path.cwd())
    HERE = parser.parse_args().results
    validation = load_trials("confirmation")
    fig,(left,right) = plt.subplots(1,2,figsize=(6.5,435/180))
    fig.subplots_adjust(left=.102,right=.985,bottom=.20,top=.77,wspace=.27)
    horizons = (20000,100000,200000)
    panels(left,right,validation,[(75,"underestimate_best",t) for t in horizons],
           ["20,000","100,000","200,000"])
    left.set_title("(a)  Final regret (asinh scale)",loc="left",pad=4,fontsize=10.6)
    right.set_title("(b)  Recovery among initial failures (%)",loc="left",pad=4,fontsize=10.6)
    fig.supxlabel("Decision horizon",x=.54,y=.045,fontsize=12)
    legend(fig)
    fig.savefig(HERE/"bb-recovery-box-strip-mass75.png",dpi=180)
    plt.close(fig)
