"""Corner plot + bias table for the cross-injection recovery (paper Appendix A).

Reads the many-chain HMC output of run_hmc_chains.py: the true NRSur7dq4 injection and,
for comparison, the control in which the surrogate's own waveform is injected (a perfect
template, so its offsets are prior volume rather than waveform error).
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
    keys = [str(k) for k in d["params"]]
    return keys, d["samples"].reshape(-1, len(keys)).astype(float), d["truth"], float(d["snr"])


def main():
    keys, true, truth, snr = load("true")
    _, ctrl, _, _ = load("surrogate")
    for name, s in (("true NRSur7dq4 injection", true), ("control: surrogate injection", ctrl)):
        print(f"\n{name}, SNR {snr:.0f}, {len(s)} draws")
        print(f"{'param':>7} {'truth':>9} {'mean':>9} {'std':>9} {'bias/sig':>9}")
        for i, k in enumerate(keys):
            mu, sd = s[:, i].mean(), s[:, i].std()
            print(f"{k:>7} {truth[i]:>9.4f} {mu:>9.4f} {sd:>9.4f} {(mu - truth[i]) / sd:>9.2f}")

    idx = [keys.index(k) for k in FOCUS]
    both = np.concatenate([true, ctrl])[:, idx]
    rng = [(both[:, j].min(), both[:, j].max()) for j in range(len(idx))]
    style = dict(labels=[LABELS[k] for k in FOCUS], range=rng, bins=40, smooth=1.0,
                 levels=(0.5, 0.9), plot_datapoints=False, plot_density=False,
                 label_kwargs={"fontsize": 13})
    norm = lambda s: np.full(len(s), 1.0 / len(s))
    fig = corner.corner(ctrl[:, idx], color="0.55", weights=norm(ctrl), **style)
    corner.corner(true[:, idx], color="C0", weights=norm(true), fig=fig,
                  truths=[truth[i] for i in idx], truth_color="C3", **style)
    n = len(idx)                            # fit both histograms on the diagonal
    for j, i in enumerate(idx):
        top = max((np.histogram(s[:, i], bins=40, range=rng[j])[0] / len(s)).max() for s in (true, ctrl))
        fig.axes[j * n + j].set_ylim(0, 1.08 * top)
    fig.legend(handles=[Line2D([], [], color="C0", label="true NRSur7dq4 signal"),
                        Line2D([], [], color="0.55", label="control: surrogate signal"),
                        Line2D([], [], color="C3", label="injected value")],
               loc="upper right", bbox_to_anchor=(0.97, 0.97), fontsize=13, frameon=False)
    fig.savefig(FIGURE, dpi=150, bbox_inches="tight")
    print(f"\nsaved -> {FIGURE}")


if __name__ == "__main__":
    main()
