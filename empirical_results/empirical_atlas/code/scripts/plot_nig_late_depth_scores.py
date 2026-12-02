"""Compare marginal planned-pull scores at the saved NIG checkpoint."""

from hashlib import sha256
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from mpb.nig.late_depth_audit import check_convexity, indices_at
from plot_nig_late_depth_objective import AUDIT, OUTPUT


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
    mean, bonus = indices_at(mu, kappa, empirical, coefficient, np.arange(20))
    better, inferior = (mean + bonus)[0]
    assert np.all(np.diff(better) < 0) and np.all(np.diff(inferior) < 0)
    assert np.all(inferior[:3] > better.max()) and np.all(inferior[3:] < better.min())
    np.testing.assert_allclose(inferior[:2].sum(), example["first_dominance_value_N2_inferior"])
    np.testing.assert_allclose(better[:17].sum() + inferior[:3].sum(),
                               example["first_dominance_value_N20_optimal"],
                               rtol=0, atol=receipt["objective_tolerance"])

    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#555555", "axes.linewidth": 0.7,
    })
    fig, ax = plt.subplots(figsize=(4.65, 2.65), layout="constrained")
    ax.axhspan(better.min(), better.max(), facecolor="#d7e5eb", edgecolor="#5f7d8c",
               lw=0.6, label="Better arm (first 20 pull scores)")
    inferior_color = "#914526"
    ax.plot(np.arange(1, 5), inferior[:4], linestyle="-", lw=1.15, marker="o", ms=4.3,
            color=inferior_color, label="Inferior arm")
    ax.set(xlim=(0.82, 4.18), ylim=(0.045409, 0.045454), xticks=[1, 2, 3, 4],
           yticks=[0.04541, 0.04542, 0.04543, 0.04544, 0.04545],
           xlabel="Planned pull number for the inferior arm",
           ylabel="MPB score\n(mean + exploration bonus)")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.5f"))
    ax.tick_params(length=3, width=0.7)
    ax.legend(loc="upper right", frameon=False, fontsize=8, handlelength=1.9)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "nig_late_depth_scores.pdf")
    fig.savefig(OUTPUT / "nig_late_depth_scores.png", dpi=260)
    plt.close(fig)


if __name__ == "__main__":
    main()
