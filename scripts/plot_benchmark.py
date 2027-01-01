"""Exceedance curves of the sky-averaged mismatch (paper Fig. benchmark_cdf)."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dynamics", default="runs/standalone_v2/eval.npz")
ap.add_argument("--direct", default="runs/modes_m5_600k_ft/eval/sky_mismatch.npz")
ap.add_argument("--out", default="paper/benchmark_cdf.png")
a = ap.parse_args()

d, old = np.load(a.dynamics), np.load(a.direct)
curves = [("Direct-mode network", old["sky_average"][:, 0], "#8a8a8a", "-")]
style = {0: ("Standalone network", "#eb6834", "-"), 1: ("+ 1 refinement", "#2a78d6", "-"),
         2: ("+ 2 refinements", "#1baf7a", "-")}
for k, m in zip(d["refinements"], d["sky_average"]):
    curves.append((style[int(k)][0], m[:, 0], *style[int(k)][1:]))

fig, ax = plt.subplots(figsize=(3.4, 2.8), dpi=400)
for name, m, color, ls in curves:
    m = np.sort(m)
    ax.plot(m, 1 - np.arange(len(m)) / len(m), color=color, ls=ls, lw=1.3, label=name)
ax.plot([7.96e-5, 3.21e-4, 6.17e-4], [0.5, 0.05, 0.01], "x", color="k", ms=5, mew=1.3, ls="none",
        label="Pürrer et al. (2026)", zorder=5)
ax.set(xscale="log", yscale="log", xlim=(3e-8, 1), ylim=(1e-3, 1.5),
       xlabel=r"Sky-averaged mismatch at $60\,M_\odot$", ylabel="Fraction of binaries above")
ax.grid(alpha=0.25, lw=0.5)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=7)
ax.xaxis.label.set_size(8)
ax.yaxis.label.set_size(8)
ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
fig.tight_layout(pad=0.4)
fig.savefig(a.out)
