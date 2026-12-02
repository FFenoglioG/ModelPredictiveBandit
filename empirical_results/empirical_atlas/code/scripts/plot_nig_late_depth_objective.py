"""Plot the planning objective by arm count for the saved NIG switch example."""

from hashlib import sha256
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mpb.nig.late_depth_audit import check_convexity, indices_at


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "empirical_study/NIG/NIG_plan_h/results/nig_late_depth20/20261125"
OUTPUT = ROOT / "outputs/journal_empirical_figures"


def main():
    path = AUDIT / "example_state.json"
    receipt = json.loads((AUDIT / "audit_receipt.json").read_text())
    assert sha256(path.read_bytes()).hexdigest() == receipt["output_sha256"][path.name]
    example = json.loads(path.read_text())
    mu, kappa, empirical = (
        np.array([[example[f"{field}_optimal"], example[f"{field}_inferior"]]])
        for field in ("mu", "kappa", "empirical_mean")
    )
    coefficient = np.array([example["coefficient"]])
    check_convexity(mu, kappa, empirical, coefficient)

    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 9, "mathtext.fontset": "dejavuserif",
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.7,
    })
    fig, ax = plt.subplots(figsize=(4.7, 2.75), layout="constrained")
    ax.axhline(0, color="#9c9c9c", lw=0.7, ls=":", zorder=0)
    visible_max = 6
    series = ((2, 2, "#353535", "s", "--"), (20, 3, "#1b6276", "o", "-"))
    for horizon, optimal_inferior_count, color, marker, style in series:
        mean, bonus = indices_at(mu, kappa, empirical, coefficient, np.arange(horizon))
        cumulative = np.pad(np.cumsum((mean + bonus)[0], axis=1), ((0, 0), (1, 0)))
        values = cumulative[0, ::-1] + cumulative[1]
        benchmark = max(example[f"first_dominance_value_N{horizon}_{arm}"] for arm in ("optimal", "inferior"))
        np.testing.assert_allclose(values.max(), benchmark, rtol=0, atol=receipt["objective_tolerance"])
        np.testing.assert_equal(values.argmax(), optimal_inferior_count)
        m = np.arange(min(horizon, visible_max) + 1)
        best_plan = f"{horizon - optimal_inferior_count} optimal, {optimal_inferior_count} inferior"
        ax.plot(m, 1e5 * (values.max() - values[m]), marker=marker, markersize=4.5,
                markerfacecolor="white" if horizon == 2 else color,
                ls=style, lw=1.15, color=color, label=rf"$N={horizon}$  ({best_plan})")
    ax.set(xlim=(-0.18, visible_max + 0.18), ylim=(-0.37, 6.55),
           xticks=np.arange(visible_max + 1), yticks=np.arange(0, 7, 2),
           xlabel="Planned pulls of the inferior arm",
           ylabel="Loss from best plan\n" + r"($10^{-5}$ objective units)")
    ax.tick_params(length=3, width=0.7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.0), frameon=False, handlelength=2.0,
              title="Best planned allocation", title_fontsize=8.5, fontsize=8.5)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "nig_late_depth_objective.pdf")
    fig.savefig(OUTPUT / "nig_late_depth_objective.png", dpi=260)
    plt.close(fig)


if __name__ == "__main__":
    main()
