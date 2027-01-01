"""Independent checks on the run_hmc_chains.py output (numbers quoted in Appendix A).

1. Importance sampling: draws from a mixture fitted to the chains, reweighted by the exact
   posterior. Mixing problems in the chains would show up as a disagreement.
2. Best-fit log-likelihood, free and with (q, chi1z, chi2z, iota) held at the injection.

    python scripts/pe_demo/check_hmc.py --data true        # ~2 min CPU
    python scripts/pe_demo/check_hmc.py --data surrogate
"""
import argparse, os, sys
import numpy as np
import torch
from scipy.optimize import minimize

sys.path.append(os.getcwd())
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from run_hmc_chains import (D, HI, LO, OUTDIR, PHI, SAMPLED, SCALE, WALLS, Likelihood, Mixture,
                            fold, hemi, inside)


def with_chieff(x):
    return np.c_[x, (x[:, 0] * x[:, 1] + x[:, 2]) / (1 + x[:, 0])]


def best_fit(L, x0, free):
    free = np.array(free)

    def fg(u):
        x = x0.copy(); x[free] = u * SCALE[free]
        v, g = L.grad(x[None]); return -v[0], -g[0][free] * SCALE[free]
    b = [(LO[i] / SCALE[i], HI[i] / SCALE[i]) if i in WALLS else (None, None) for i in free]
    r = minimize(fg, x0[free] / SCALE[free], jac=True, method="L-BFGS-B", bounds=b)
    x = x0.copy(); x[free] = r.x * SCALE[free]
    return -r.fun, fold(x[None])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["true", "surrogate"], default="true")
    ap.add_argument("--draws", type=int, default=30000)
    a = ap.parse_args()
    d = np.load(os.path.join(OUTDIR, f"hmc_{a.data}.npz"))
    X, ll = d["samples"].reshape(-1, D).astype(float), d["logl"].ravel()
    rng = np.random.default_rng(1); dev = torch.device("cpu")

    L = Likelihood(a.data, float(d["snr"]), dev, torch.float32)
    m = Mixture(X[rng.permutation(len(X))[:9000]], rng, K=16, infl=1.3)
    x = fold(m.draw(rng, a.draws)); ok = inside(x); v = np.full(len(x), -np.inf)
    v[ok] = np.concatenate([L.value(c) for c in np.array_split(x[ok], ok.sum() // 64 + 1)])
    lw = v - m.logpdf(x); w = np.exp(lw - lw.max()); w /= w.sum()
    t = with_chieff(L.truth[None])[0]; A, B = with_chieff(X), with_chieff(x)
    mu = w @ B; sd = np.sqrt(w @ (B - mu) ** 2)
    print(f"importance sampling: {1 / (w ** 2).sum():.0f} effective draws")
    print(f"{'param':>7} {'HMC off.':>9} {'/sig':>6} {'IS off.':>9} {'/sig':>6}")
    for i, k in enumerate(SAMPLED + ["chi_eff"]):
        o = A[:, i].mean() - t[i]
        print(f"{k:>7} {o:9.4f} {o / A[:, i].std():6.2f} {mu[i] - t[i]:9.4f} {(mu[i] - t[i]) / sd[i]:6.2f}")
    print(f"P(iota > pi/2): HMC {hemi(X).mean():.3f}  IS {w[hemi(x) == 1].sum():.3f}")

    L = Likelihood(a.data, float(d["snr"]), dev, torch.float64)
    for k, name in enumerate(("iota < pi/2", "iota > pi/2")):
        i = np.where(hemi(X) == k)[0]; i = i[np.argsort(-ll[i])[:20:10]]
        f, y = max((best_fit(L, X[j], range(D)) for j in i), key=lambda r: r[0])
        print(f"best fit, {name}: lnL {f:.2f} at {dict(zip(SAMPLED, y.round(4).tolist()))}")
    res = []
    for p in np.arange(8) * np.pi / 4:
        z = L.truth.copy(); z[PHI] = p; res.append(best_fit(L, z, [4, 5, 6]))
    print(f"best fit with q, chi1z, chi2z, iota at the injection: lnL {max(r[0] for r in res):.2f}")


if __name__ == "__main__":
    main()
