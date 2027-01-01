"""Compare the Appendix A posterior for three templates, and check the chains.

Input: the draws of run_hmc_chains.py --model dynamics (flow-map network as the template).
1. Reweight them to the refined surrogate and to NRSur7dq4 itself. The likelihoods are
   evaluated directly, so the reweighted posteriors carry no sampler approximation beyond
   the original draws.
2. Importance sampling from a mixture fitted to the chains, as in check_hmc.py.
3. Best-fit log-likelihoods, and the effect of tabulating the spin conversion.

    python scripts/pe_demo/check_dynamics_pe.py --nrsur PATH/NRSur7dq4_v1.0.h5
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.append(os.getcwd())
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dynamics_likelihood import DynamicsLikelihood
from run_hmc_chains import D, HI, IOTA, LO, OUTDIR, SAMPLED, SCALE, WALLS, Mixture, fold, hemi, inside
from spin_table import convert

LEVELS = {"network": 0, "refined": 2, "NRSur7dq4": "exact"}


def derived(x):
    """Add the effective spin and the indicator of the reflected-inclination peak."""
    return np.c_[x, (x[:, 0] * x[:, 1] + x[:, 2]) / (1 + x[:, 0]), x[:, IOTA] > np.pi / 2]


def batched(L, x, level, start=None):
    """lnL of every row; ``start`` replaces the tabulated spin conversion by given start spins."""
    table, out = L.table, []
    for i in np.array_split(np.arange(len(x)), len(x) // 64 + 1):
        if start is not None:
            L.table = lambda _, i=i: start[i]; L.table.box = table.box
        out.append(L.value(x[i], level))
    L.table = table
    return np.concatenate(out)


def start_spins(L, x):
    """(q, chi1, chi2) at t = -4300 M by Newton iteration for every row, without the table."""
    y = L.t(x[:, :3])
    with torch.no_grad():
        return torch.cat([torch.cat([c[:, :1], convert(L.sur.model, L.sur.refiner, c)[0]], 1) for c in y.split(64)])


def summary(x, w, truth):
    v = derived(x); w = w / w.sum(); mu = w @ v; sd = np.sqrt(w @ (v - mu) ** 2)
    return mu - derived(truth[None])[0], sd, 1 / (w ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrsur", required=True)
    ap.add_argument("--draws", type=int, default=0, help="chain draws to reweight (0: all)")
    ap.add_argument("--is-draws", type=int, default=8000)
    ap.add_argument("--starts", type=int, default=40, help="prior starts of the best-fit search")
    ap.add_argument("--inp", default=os.path.join(OUTDIR, "hmc_dynamics.npz"))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "dynamics_pe.npz"))
    a = ap.parse_args()
    L = DynamicsLikelihood(a.nrsur); rng = np.random.default_rng(1); T = L.truth
    X = np.load(a.inp)["samples"].reshape(-1, D).astype(float); save = {"truth": T, "params": np.array(SAMPLED)}
    names = SAMPLED + ["chi_eff", "P(flip)"]

    def table(title, x, lw):
        print(f"\n{title}\n{'':>9}" + "".join(f"{n:>9}" for n in names) + "      ESS")
        for k, v in lw.items():
            o, sd, n = summary(x, np.exp(v - v.max()), T)
            print(f"{k:>9}" + "".join(f"{b:9.4f}" for b in o) + f"{n:9.0f}   offset")
            print(f"{'':>9}" + "".join(f"{b:9.2f}" for b in o[:-1] / sd[:-1]) + "              /sigma", flush=True)
            save[f"{title.split()[0]}_{k}_offset"], save[f"{title.split()[0]}_{k}_sd"] = o, sd

    x = X[rng.choice(len(X), a.draws, replace=False)] if a.draws else X
    tabulated = batched(L, x, 0); start = start_spins(L, x)      # the chains used the table
    ll = {k: batched(L, x, v, start) for k, v in LEVELS.items()}
    table("chains, reweighted", x, {"as run": 0 * tabulated, **{k: v - tabulated for k, v in ll.items()}})
    d = tabulated - ll["network"]
    print(f"spin table against direct conversion: lnL rms {np.sqrt((d ** 2).mean()):.2e}, max {abs(d).max():.2e}")
    for k in ("network", "refined"):
        d = ll[k] - ll["NRSur7dq4"]
        print(f"lnL({k}) - lnL(NRSur7dq4) over the posterior: rms {np.sqrt((d ** 2).mean()):.2e}, max {abs(d).max():.2e}")
    save.update(x=x, lnl_as_run=tabulated, **{f"lnl_{k}": v for k, v in ll.items()})

    m = Mixture(X[rng.permutation(len(X))[:9000]], rng, K=16, infl=1.3)
    z = fold(m.draw(rng, a.is_draws)); z = z[inside(z)]; q = m.logpdf(z)
    table("importance sampling", z, {k: batched(L, z, v) - q for k, v in LEVELS.items() if k != "refined"})

    print("\nlog-likelihood at SNR 25 (scales as SNR^2)")
    for k, v in LEVELS.items():
        L.level = v; b, l, _ = L.find_starts(rng, a.starts, LO, HI, SCALE, 25); b = fold(b)
        for h, n in enumerate(("iota < pi/2", "iota > pi/2")):
            j = np.where(hemi(b) == h)[0]
            if len(j): j = j[l[j].argmax()]; print(f"{k:>9} best fit, {n}: {l[j]:.4f} at {b[j].round(4).tolist()}")
        print(f"{k:>9} at the injected values: {L.value(T[None], v)[0]:.5f}", flush=True)
    np.savez_compressed(a.out, **{k: v.astype(np.float32) if v.dtype == float else v for k, v in save.items()})


if __name__ == "__main__":
    main()
