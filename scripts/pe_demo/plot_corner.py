"""Corner plot + bias table for the recovery test (paper Appendix A).

One true NRSur7dq4 signal, recovered with three templates: the direct-mode network
(run_hmc_chains.py), the standalone network (run_hmc_chains.py --model
standalone), and NRSur7dq4 itself (the standalone draws reweighted by
check_standalone_pe.py). The last one is the exact-template reference: its offsets come from
the shape of the posterior and not from waveform error.
Bias is (posterior mean - injected) / posterior std.
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import corner

OUTDIR = "scripts/pe_demo/out"
FIGURE = "paper/pe_corner.png"
LABELS = {"q": r"$q$", "chi1z": r"$\chi_{1z}$", "chi2z": r"$\chi_{2z}$",
          "iota": r"$\iota$", "lndL": r"$\ln d_L$", "tc": r"$t_c$ [s]", "phi": r"$\varphi$"}
FOCUS = ["q", "chi1z", "chi2z", "iota", "lndL"]      # tc and phi are nuisances


def load(name):
    d = np.load(os.path.join(OUTDIR, f"hmc_{name}.npz"))
    s = d["samples"].reshape(-1, len(d["params"])).astype(float)
    return [str(k) for k in d["params"]], s, np.full(len(s), 1 / len(s)), d["truth"]


def load_exact():
    d = np.load(os.path.join(OUTDIR, "standalone_pe.npz")); w = d["lnl_NRSur7dq4"] - d["lnl_as_run"]
    w = np.exp(w - w.max()); return d["x"], w / w.sum()


def main():
    keys, direct, w_direct, truth = load("true")
    _, dyn, w_dyn, truth_dyn = load("standalone")
    exact, w_exact = load_exact()
    runs = [("direct-mode network", direct, w_direct, "#E69F00", ("-", 1.4), truth),
            ("NRSur7dq4 (exact template)", exact, w_exact, "0.72", ("-", 4.5), truth_dyn),
            ("standalone network", dyn, w_dyn, "#0072B2", ("--", 1.4), truth_dyn)]
    for name, s, w, _, _, t in runs:
        print(f"\n{name}, {len(s)} draws\n{'param':>7} {'truth':>9} {'mean':>9} {'std':>9} {'bias/sig':>9}")
        for i, k in enumerate(keys):
            mu = w @ s[:, i]; sd = np.sqrt(w @ (s[:, i] - mu) ** 2)
            print(f"{k:>7} {t[i]:>9.4f} {mu:>9.4f} {sd:>9.4f} {(mu - t[i]) / sd:>9.2f}")

    idx = [keys.index(k) for k in FOCUS]; n = len(idx); fig = None
    pool = np.concatenate([s for _, s, *_ in runs])[:, idx]
    rng = [(pool[:, j].min(), pool[:, j].max()) for j in range(n)]
    for name, s, w, color, (ls, lw), _ in runs:
        fig = corner.corner(s[:, idx], weights=w, fig=fig, color=color, labels=[LABELS[k] for k in FOCUS],
                            range=rng, bins=40, smooth=1.0, levels=(0.5, 0.9), plot_datapoints=False,
                            plot_density=False, no_fill_contours=True, label_kwargs={"fontsize": 13},
                            contour_kwargs={"linestyles": ls, "linewidths": lw},
                            hist_kwargs={"linestyle": ls, "linewidth": lw})
    corner.overplot_lines(fig, truth[idx], color="#D55E00", lw=0.9)
    for j, i in enumerate(idx):                 # fit every histogram on the diagonal
        top = max(np.histogram(s[:, i], bins=40, range=rng[j], weights=w)[0].max() for _, s, w, *_ in runs)
        fig.axes[j * n + j].set_ylim(0, 1.08 * top)
    handles = [Line2D([], [], color=c, ls=ls, lw=lw, label=name) for name, _, _, c, (ls, lw), _ in runs]
    fig.legend(handles=handles + [Line2D([], [], color="#D55E00", lw=0.9, label="injected value")],
               loc="upper right", bbox_to_anchor=(0.97, 0.97), fontsize=13, frameon=False)
    fig.savefig(FIGURE, dpi=150, bbox_inches="tight")
    print(f"\nsaved -> {FIGURE}")


if __name__ == "__main__":
    main()
