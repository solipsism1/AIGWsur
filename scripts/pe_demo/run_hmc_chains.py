"""Many-chain HMC check of the cross-injection recovery (paper Appendix A).

run_nuts.py runs one short chain started at the injected point. The posterior has
several peaks (azimuth shifted by pi; reflected inclination) joined by a narrow
q-chi1z-chi2z ridge, so one chain cannot show that it has converged. Here many chains
start from optimised prior draws and run as one batch:

  * HMC with a dense metric per hemisphere (sign of cos iota) or a pooled metric;
  * azimuth and inclination are treated as angles: phi is periodic and
    (-iota, phi) == (iota, phi + pi) exactly, so neither has an artificial wall;
  * peak-to-peak jumps, and independence proposals from a mixture fitted in warm-up.

Everything adaptive is frozen after warm-up. Prior, data and likelihood are those of
run_nuts.py. --data surrogate injects the surrogate's own waveform instead of the true
one: the template is then perfect, so any offset is prior volume, not waveform error.

    python scripts/pe_demo/run_hmc_chains.py --data true
    python scripts/pe_demo/run_hmc_chains.py --data surrogate

--model dynamics uses the flow-map network (no refinement) as the
template instead; check_dynamics_pe.py then reweights its draws to the refined surrogate
and to NRSur7dq4 itself.

    python scripts/pe_demo/run_hmc_chains.py --model dynamics --nrsur PATH/NRSur7dq4_v1.0.h5
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np
import torch

sys.path.append(os.getcwd())
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from run_nuts import BOUNDS, OUTDIR, SAMPLED, build

LO = np.array([BOUNDS[k][0] for k in SAMPLED])
HI = np.array([BOUNDS[k][1] for k in SAMPLED])
IOTA, PHI, TWOPI = SAMPLED.index("iota"), SAMPLED.index("phi"), 2 * np.pi
WALLS = [i for i in range(len(SAMPLED)) if i not in (IOTA, PHI)]
SCALE = np.array([.1, .1, .2, .3, .2, 3e-4, .3])      # rough posterior widths
D = len(SAMPLED)


class Likelihood:
    """Batched version of the run_nuts.py log-likelihood."""

    def __init__(self, data, snr, device, dtype):
        B = build(device, dtype)
        t, self.inner, self.tsm, self.t = B["t"], B["inner"], B["tsm"], B["t"]
        stats = np.load("runs/modes_m5_600k_ft/norm_stats.npz")
        self.pmin, self.pmax = t(stats["param_min"]), t(stats["param_max"])
        p = B["inj_p"]
        self.p, self.psi = t(p["params"]), t(p["psi"])
        self.w = 2 * np.pi * self.tsm.freqs.to(dtype)
        self.truth = np.array([p["params"][0], p["params"][3], p["params"][6],
                               p["iota"], 0.0, 0.0, p["phi"]])
        d0 = B["d0"]
        if data == "surrogate":
            with torch.no_grad():
                d0 = self.template(t(self.truth)[None])[0]
        self.A = snr / torch.sqrt(self.inner(d0, d0))
        self.d = (self.A * d0).detach()

    def template(self, x):
        n = len(x); p = self.p.repeat(n, 1)
        intr = torch.stack([x[:, 0], p[:, 1], p[:, 2], x[:, 1], p[:, 4], p[:, 5], x[:, 2], p[:, 7]], 1)
        pn = 2 * (intr - self.pmin) / (self.pmax - self.pmin + 1e-10) - 1
        h = self.tsm.strain_fd(pn, x[:, 3], x[:, 6], self.psi.expand(n))
        return h * torch.exp(-x[:, 4])[:, None] * torch.exp(1j * self.w * x[:, 5:6])

    def _ll(self, x):
        r = self.d - self.A * self.template(x)
        return -0.5 * self.inner(r, r)

    def value(self, x):
        with torch.no_grad():
            return self._ll(self.t(x)).cpu().numpy().astype(float)

    def grad(self, x):
        y = self.t(x).requires_grad_()
        ll = self._ll(y); ll.sum().backward()
        return ll.detach().cpu().numpy().astype(float), y.grad.cpu().numpy().astype(float)


def fold(x):
    """Map any (iota, phi) to iota in [0, pi], phi in [0, 2 pi): same waveform."""
    x = x.copy(); i = x[:, IOTA] % TWOPI; f = i > np.pi
    x[:, IOTA] = np.where(f, TWOPI - i, i); x[:, PHI] = (x[:, PHI] + np.pi * f) % TWOPI
    return x


def inside(x):
    return ((x[:, WALLS] >= LO[WALLS]) & (x[:, WALLS] <= HI[WALLS])).all(1)


def find_starts(L, rng, n, steps=90):
    """Adam from prior draws. Only tc uses the injected value, as its initial guess."""
    lo, hi, s = (L.t(v) for v in (LO, HI, SCALE))
    z0 = rng.uniform(LO, HI, (n, D)); z0[:, 5] = 0.0
    z = (L.t(z0) / s).requires_grad_(); opt = torch.optim.Adam([z], lr=0.3)
    for i in range(steps):
        opt.param_groups[0]["lr"] = 0.3 * (1 - i / steps) + 0.01
        x = z * s
        x = torch.stack([x[:, j] if j in (IOTA, PHI) else x[:, j].clamp(lo[j], hi[j]) for j in range(D)], 1)
        ll = L._ll(x); opt.zero_grad(); (-ll).sum().backward(); opt.step()
    return fold(x.detach().cpu().numpy().astype(float)), ll.detach().cpu().numpy()


# ---- mixture used for independence proposals (Student-t, wrapped in phi) ----
def _logt(Y, mu, C, nu):
    from math import lgamma
    Lc = np.linalg.cholesky(C); m = (np.linalg.solve(Lc, (Y - mu).T) ** 2).sum(0)
    ld = np.log(np.diag(Lc)).sum()
    if nu is None:
        return -0.5 * m - ld - D / 2 * np.log(2 * np.pi)
    return lgamma((nu + D) / 2) - lgamma(nu / 2) - D / 2 * np.log(nu * np.pi) - ld - (nu + D) / 2 * np.log1p(m / nu)


def hemi(x):
    return (np.cos(x[:, IOTA]) < 0).astype(int)


def unfold(x, k):
    """Points of hemisphere k as one connected cloud: the peaks at phi0 and phi0 + pi are
    the two sides of the face-on (k=0) or face-off (k=1) axis, so let iota cross it."""
    y = x.copy(); y[:, IOTA] -= np.pi * k
    c = np.angle(np.exp(2j * y[:, PHI]).mean()) / 2
    d = (y[:, PHI] - c + np.pi / 2) % TWOPI; far = d >= np.pi
    y[:, PHI] = c - np.pi / 2 + np.where(far, d - np.pi, d); y[far, IOTA] *= -1
    y[:, IOTA] += np.pi * k
    return y


class Mixture:
    """Student-t mixture in sheared coordinates. The narrow direction of the posterior is
    a curved sheet; subtracting a quadratic in the earlier coordinates straightens it.
    The shear is triangular with unit Jacobian, so densities carry over unchanged."""
    FREE = [SAMPLED.index(k) for k in ("q", "chi2z", "iota", "lndL")]
    SHEARED = [SAMPLED.index(k) for k in ("chi1z", "tc", "phi")]

    def __init__(self, X, rng, K=8, nu=6.0, infl=1.15, tilt=0.0):
        """``tilt``: log-weight that the draws X gave to the flipped hemisphere, removed here."""
        self.nu = nu; h = hemi(X); self.parts = []; u = np.exp(-tilt * h)
        for k in (0, 1):
            if (h == k).sum() < 40: continue
            Y = unfold(X[h == k], k) / SCALE; mid = Y.mean(0); co = {}; use = list(self.FREE)
            for i in self.SHEARED:
                F = self._feat(Y - mid, use)
                co[i] = np.linalg.solve(F.T @ F + 1e-2 * np.eye(F.shape[1]), F.T @ Y[:, i]); use = use + [i]
            Z = self._shear(Y, mid, co)
            pi, mu, C = self._em(Z, rng, K if len(Y) > 400 else 2)
            weight = np.clip(u[h == k].sum() / u.sum(), 0.1, 0.9)
            for infl_k, share in ((infl, 0.9), (6.0, 0.1)):
                self.parts.append((k, weight * share, mid, co, pi, mu, C * infl_k))
        tot = sum(q[1] for q in self.parts); self.parts = [(q[0], q[1] / tot) + q[2:] for q in self.parts]

    @staticmethod
    def _feat(U, use):
        return np.stack([np.ones(len(U))] + [U[:, i] for i in use]
                        + [U[:, i] * U[:, j] for n, i in enumerate(use) for j in use[n:]], 1)

    def _shear(self, Y, mid, co, inverse=False):
        out = Y.copy(); use = list(self.FREE); full = out if inverse else Y
        for i in self.SHEARED:
            s = self._feat(full - mid, use) @ co[i]
            out[:, i] = out[:, i] + s if inverse else Y[:, i] - s
            use = use + [i]
        return out

    @staticmethod
    def _em(Y, rng, K):
        n = len(Y); mu = Y[rng.choice(n, K)]; reg = np.diag(np.minimum(1e-2 * Y.var(0), 1e-2) + 1e-5)
        C = np.array([np.cov(Y.T) + reg] * K); pi = np.ones(K) / K
        for _ in range(40):
            lp = np.stack([np.log(pi[k]) + _logt(Y, mu[k], C[k], None) for k in range(K)], 1)
            r = np.exp(lp - np.logaddexp.reduce(lp, 1)[:, None]); nk = r.sum(0) + 1e-9
            pi = nk / nk.sum(); mu = (r.T @ Y) / nk[:, None]
            for k in range(K):
                d = Y - mu[k]; C[k] = (r[:, k] * d.T) @ d / nk[k] + reg
        ok = pi > 2e-2
        return pi[ok] / pi[ok].sum(), mu[ok], C[ok]

    def draw(self, rng, n):
        w = rng.choice(len(self.parts), n, p=[q[1] for q in self.parts]); out = np.empty((n, D))
        for j, (_, _, mid, co, pi, mu, C) in enumerate(self.parts):
            m = np.where(w == j)[0]
            if not len(m): continue
            k = rng.choice(len(pi), len(m), p=pi); u = np.sqrt(self.nu / rng.chisquare(self.nu, len(m)))
            z = mu[k] + np.einsum("nij,nj->ni", np.linalg.cholesky(C)[k], rng.normal(size=(len(m), D))) * u[:, None]
            out[m] = self._shear(z, mid, co, inverse=True) * SCALE
        return out

    def logpdf(self, x):
        """Density on the folded space: sum over the unfolded images. phi comes last in the
        shear, so its turns are counted from where each component expects it."""
        out = []; turn = TWOPI / SCALE[PHI]
        for sgn, di in ((1, 0), (1, TWOPI), (1, -TWOPI), (-1, 0), (-1, TWOPI)):
            y = x.copy(); y[:, IOTA] = sgn * y[:, IOTA] + di
            if sgn < 0: y[:, PHI] += np.pi
            y /= SCALE
            for _, w, mid, co, pi, mu, C in self.parts:
                z = self._shear(y, mid, co)
                for p, m, c in zip(pi, mu, C):
                    near = z.copy(); near[:, PHI] -= turn * np.round((z[:, PHI] - m[PHI]) / turn)
                    for n in (-1, 0, 1):
                        v = near.copy(); v[:, PHI] += n * turn
                        out.append(np.log(w * p) + _logt(v, m, c, self.nu))
        return np.logaddexp.reduce(np.array(out), 0)


def metrics(X):
    """Covariances within each hemisphere's connected cloud, and a cautious pooled one."""
    h = hemi(X); out = []
    for k in (0, 1):
        z = unfold(X[h == k], k) if (h == k).sum() > 200 else None
        out.append(None if z is None else np.cov(z.T) + np.diag((0.02 * SCALE) ** 2))
    big = [c for c in out if c is not None] or [np.diag((0.5 * SCALE) ** 2)]
    out = [c if c is not None else np.diag((0.1 * SCALE) ** 2) for c in out]
    return out + [np.diag(np.min([np.diag(c) for c in big], 0)) * 0.02]


def diagnostics(chains):
    """Split R-hat and ESS; phi and iota are handled by the caller."""
    from pyro.ops.stats import effective_sample_size, split_gelman_rubin
    c = torch.tensor(np.asarray(chains), dtype=torch.float64)      # (chain, draw)
    return split_gelman_rubin(c).item(), effective_sample_size(c).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["true", "surrogate"], default="true")
    ap.add_argument("--model", choices=["direct", "dynamics"], default="direct")
    ap.add_argument("--nrsur", help="NRSur7dq4 data file, needed by --model dynamics")
    ap.add_argument("--snr", type=float, default=25.0)
    ap.add_argument("--chains", type=int, default=48)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    if a.model == "dynamics":
        from dynamics_likelihood import DynamicsLikelihood
        L = DynamicsLikelihood(a.nrsur, level=0, snr=a.snr)
    else:
        L = Likelihood(a.data, a.snr, torch.device(a.device), torch.float32)
    out = a.out or os.path.join(OUTDIR, "hmc_dynamics.npz" if a.model == "dynamics" else f"hmc_{a.data}.npz")
    t0 = time.time()

    own = hasattr(L, "find_starts")                # the dynamics likelihood brings a faster search
    s, sl, cov = L.find_starts(rng, 64, LO, HI, SCALE) if own else (*find_starts(L, rng, 2 * a.chains), None)
    g = np.where(sl > sl.max() - 25)[0]
    print(f"{len(g)} of {len(s)} prior starts reached a competitive peak ({time.time()-t0:.0f}s)", flush=True)
    M = [np.diag((0.15 * SCALE) ** 2)] * 3; eps = np.array([0.5, 0.5, 0.5]); mix = None
    near = np.empty((0, D)); tilt, level_until = 0.0, 0
    if own:                                        # overdispersed draws around each peak
        x = np.empty((a.chains, D))
        for c in range(a.chains):
            k = g[c % len(g)]; R = np.linalg.cholesky(cov[k]) * 1.5
            while True:
                x[c] = s[k] + R @ rng.normal(size=D)
                if inside(x[c:c + 1])[0]: break
        # keep proposing to every peak that the search found, even if few chains sit there
        near = [s[k] + 1.2 * np.linalg.cholesky(cov[k]) @ rng.normal(size=D) for k in np.repeat(g, 60)]
        near = fold(np.array(near)); near = near[inside(near)]
        h = hemi(fold(s[g])); mean = lambda k: cov[g][h == k].mean(0) if (h == k).any() else cov[g].mean(0)
        M = [mean(0), mean(1), M[2]]
        # Most of the warm-up levels the two inclination peaks, so that both get a well-fitted
        # metric and proposal. Its last 15 steps and all samples use the true posterior.
        if (h == 0).any() and (h == 1).any():
            tilt = sl[g][h == 0].max() - sl[g][h == 1].max(); level_until = a.warmup - 15
    else:
        x = s[g][np.arange(a.chains) % len(g)] + rng.normal(size=(a.chains, D)) * SCALE * 0.02
        x[:, WALLS] = np.clip(x[:, WALLS], LO[WALLS] + 1e-6, HI[WALLS] - 1e-6)
    x = fold(x); ll, g = L.grad(x)
    hist, keep, keepll, acc, jmp, ind = [], [], [], [[], [], []], [], []

    def save():
        np.savez_compressed(out, samples=np.array(keep, dtype=np.float32), logl=np.array(keepll, dtype=np.float32),
                            truth=L.truth, params=np.array(SAMPLED), snr=a.snr, data=a.data, walltime=time.time() - t0)

    for it in range(a.warmup + a.samples):
        warm = it < a.warmup; T = tilt if it < level_until else 0.0
        # --- HMC. Hemisphere metrics are only reversible if the hemisphere is unchanged.
        pooled = rng.random() < 0.15; kind = np.full(len(x), 2) if pooled else hemi(x)
        C = np.array([M[k] for k in kind]); R = np.linalg.cholesky(C)
        e = (eps[kind] * rng.uniform(0.7, 1.2))[:, None]
        mom = np.linalg.solve(np.transpose(R, (0, 2, 1)), rng.normal(size=x.shape)[..., None])[..., 0]
        K0 = 0.5 * np.einsum("ni,nij,nj->n", mom, C, mom); y, gy, m = x.copy(), g, mom
        for _ in range(rng.integers(2, 9)):
            m = m + 0.5 * e * gy; y = y + e * np.einsum("nij,nj->ni", C, m)
            ly, gy = L.grad(y); m = m + 0.5 * e * np.nan_to_num(gy)
        K1 = 0.5 * np.einsum("ni,nij,nj->n", m, C, m); yf = fold(y)
        la = np.where(inside(yf) & np.isfinite(ly), ly - ll + K0 - K1 + T * (hemi(yf) - hemi(x)), -np.inf)
        if not pooled: la[hemi(yf) != kind] = -np.inf
        ok = np.log(rng.random(len(x))) < la
        flip = ok & ((y[:, IOTA] % TWOPI) > np.pi); gy[flip, IOTA] *= -1     # gradient of the folded point
        x[ok], ll[ok], g[ok] = yf[ok], ly[ok], gy[ok]
        p = np.exp(np.minimum(0, la))
        for k in range(3):
            if (kind == k).any():
                acc[k].append(p[kind == k].mean())
                if warm: eps[k] = np.clip(eps[k] * np.exp(0.25 * (acc[k][-1] - 0.75)), 0.02, 1.3)
        # --- jumps: phi + pi, and/or iota -> pi - iota with phi reflected about a random axis
        y = x.copy(); u = rng.random(len(x)); j = u < 0.6; y[j, PHI] += np.pi; k = u > 0.4
        y[k, IOTA] = np.pi - y[k, IOTA]; y[k, PHI] = -y[k, PHI] + rng.uniform(0, TWOPI, k.sum())
        y = fold(y); lj = L.value(y); ok = np.log(rng.random(len(x))) < lj - ll + T * (hemi(y) - hemi(x)); x[ok], ll[ok] = y[ok], lj[ok]; ch = ok; jmp.append(ok.mean())
        if mix is not None:
            for _ in range(4):
                y = fold(mix.draw(rng, len(x))); ly = np.where(inside(y), L.value(y), -np.inf)
                ok = np.log(rng.random(len(x))) < ly - ll + mix.logpdf(x) - mix.logpdf(y) + T * (hemi(y) - hemi(x))
                x[ok], ll[ok] = y[ok], ly[ok]; ch = ch | ok; ind.append(ok.mean())
        if ch.any(): ll, g = L.grad(x)
        if warm:
            hist.append(x.copy())
            if it + 1 in (15, 30, 45, 60, 80, 110, 150, level_until or a.warmup) and it < (level_until or a.warmup):
                H = np.concatenate(hist[len(hist) // 2:]); old, M = M, metrics(H)
                if own: M = [old[k] if (hemi(H) == k).sum() <= 200 else M[k] for k in (0, 1)] + M[2:]
                few = [near[hemi(near) == k] for k in (0, 1) if (hemi(H) == k).sum() < 400]
                mix = Mixture(np.concatenate([H] + few), rng, tilt=T)
        else:
            keep.append(x.copy()); keepll.append(ll.copy())
        if (it + 1) % 25 == 0:
            X = np.array(keep if keep else hist[len(hist) // 2:]).reshape(-1, D)
            print(f"{it+1:4d} acc {[round(float(np.mean(c[-20:])),2) for c in acc if c]} jump {np.mean(jmp[-25:]):.3f} "
                  f"indep {np.mean(ind[-50:]) if ind else 0:.3f} bias/sig {np.round((X.mean(0)-L.truth)/X.std(0),2)} "
                  f"flipped {hemi(X).mean():.2f} max {ll.max():.2f} {time.time()-t0:.0f}s", flush=True)
            if len(keep) > 3: save()
    save()
    X = np.array(keep).transpose(1, 0, 2)
    print(f"\n{'param':>7} {'truth':>8} {'mean':>8} {'std':>8} {'bias/sig':>8} {'R-hat':>6} {'ESS':>6}")
    for i, k in enumerate(SAMPLED):
        v = X[..., i]; r, n = diagnostics(v)
        print(f"{k:>7} {L.truth[i]:8.4f} {v.mean():8.4f} {v.std():8.4f} {(v.mean()-L.truth[i])/v.std():8.2f} {r:6.3f} {n:6.0f}")
    r, n = diagnostics((np.cos(X[..., IOTA]) < 0).astype(float))
    print(f"flipped-hemisphere fraction {hemi(X.reshape(-1, D)).mean():.3f}  R-hat {r:.3f}  ESS {n:.0f}\nsaved -> {out}")


if __name__ == "__main__":
    main()
