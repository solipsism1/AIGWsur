"""Chebyshev table of the spin conversion used by the Appendix A test of the dynamics surrogate.

The test samples (q, chi1z, chi2z) with the in-plane spins fixed at the reference frequency
omega0 = 0.021, while NRSur7dq4 starts at t = -4300 M. Converting on every likelihood call
needs a root search. The result depends on three numbers only, and smoothly so once the
orbital phase accumulated between the two times is factored out, so it is tabulated here.
NRSur7dq4's own spin evolution defines the conversion.

    python scripts/pe_demo/spin_table.py --nrsur PATH/NRSur7dq4_v1.0.h5
"""
from __future__ import annotations
import argparse, os, sys, time
import numpy as np
import torch

sys.path.append(os.getcwd())
from src.dynamics.nrsur_torch import NRSur7dq4Torch, rotate_z
from src.dynamics.reference import _backward_guess, state_at_frequency
from src.dynamics.refine import DynamicsRefiner

TABLE = "scripts/pe_demo/spin_table.npz"
OMEGA0 = 0.021
IN_PLANE = (0.10, 0.05, -0.10, 0.05)                        # chi1x, chi1y, chi2x, chi2y
BOX = np.array([[1.0, 4.0], [-0.8, 0.8], [-0.8, 0.8]])      # q, chi1z, chi2z: the prior


def target_spins(x):
    f = lambda v: torch.full_like(x[:, 0], v)
    return torch.stack([f(IN_PLANE[0]), f(IN_PLANE[1]), x[:, 1], f(IN_PLANE[2]), f(IN_PLANE[3]), x[:, 2]], 1)


def convert(model, refiner, x, iterations=12, tol=1e-9):
    """Start spins (B, 6) and orbital phase at omega0 (B,), by Newton steps with differences."""
    q, goal = x[:, 0], target_spins(x)
    om = torch.full_like(q, OMEGA0)
    norms = [goal[:, a:a + 3].norm(dim=1, keepdim=True) for a in (0, 3)]
    onto = lambda s: torch.cat([s[:, a:a + 3] / s[:, a:a + 3].norm(dim=1, keepdim=True) * n
                                for a, n in zip((0, 3), norms)], 1)

    def f(s, idx):
        y = model.dynamics(torch.cat([q[idx, None], s], 1))
        st = state_at_frequency(refiner, q[idx], y, om[idx])
        return torch.cat([rotate_z(st[:, 5:8], st[:, 4]), rotate_z(st[:, 8:11], st[:, 4])], 1) - goal[idx], st[:, 4]

    n = len(x); s = onto(_backward_guess(refiner, q, goal, om)); every = torch.arange(n)
    r, phase = f(s, every); J = None
    for it in range(iterations):
        if r.abs().max() < tol: break
        if it % 4 == 0:
            e = 1e-5 * torch.eye(6, dtype=s.dtype)
            J = torch.stack([(f(s + e[k], every)[0] - r) / 1e-5 for k in range(6)], -1)
        step = torch.linalg.lstsq(J, r[..., None]).solution[..., 0]
        scale = torch.ones_like(q)[:, None]
        for _ in range(5):
            new = onto(s - scale * step); rn, pn = f(new, every)
            bad = rn.norm(dim=1, keepdim=True) > r.norm(dim=1, keepdim=True).clamp_min(tol)
            if not bad.any(): break
            scale = torch.where(bad, scale / 2, scale)
        s, r, phase = new, rn, pn
    return s, phase, r.abs().amax(1)


def smooth_form(s, phase):
    """Start spins seen from the axes rotated by the accumulated phase, plus that phase."""
    return torch.cat([rotate_z(s[:, :3], phase), rotate_z(s[:, 3:], phase), phase[:, None]], 1)


class SpinTable:
    """Differentiable (q, chi1z, chi2z) -> start parameters (q, chi1, chi2) at t = -4300 M."""

    def __init__(self, path=TABLE, dtype=torch.float64):
        d = np.load(path)
        self.c = torch.as_tensor(d["coef"], dtype=dtype); self.box = torch.as_tensor(d["box"], dtype=dtype)

    def __call__(self, x):
        u = 2 * (x - self.box[:, 0]) / (self.box[:, 1] - self.box[:, 0]) - 1
        T = [torch.ones_like(u), u]
        for _ in range(2, max(self.c.shape[:3])): T.append(2 * u * T[-1] - T[-2])
        T = torch.stack(T, -1); a, b, c = self.c.shape[:3]
        v = torch.einsum("ijkm,nk->nijm", self.c, T[:, 2, :c])
        v = torch.einsum("nijm,nj->nim", v, T[:, 1, :b]); v = torch.einsum("nim,ni->nm", v, T[:, 0, :a])
        return torch.cat([x[:, :1], rotate_z(v[:, :3], -v[:, 6]), rotate_z(v[:, 3:6], -v[:, 6])], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrsur", required=True)
    ap.add_argument("--nodes", type=int, nargs=3, default=[18, 16, 14])
    ap.add_argument("--part", type=int, nargs=2, default=[0, 1], help="index and number of parallel parts")
    ap.add_argument("--out", default=TABLE)
    a = ap.parse_args()
    model = NRSur7dq4Torch(a.nrsur); ref = DynamicsRefiner(model)
    ax = [np.cos(np.pi * (np.arange(n) + 0.5) / n) for n in a.nodes]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    X = torch.as_tensor(BOX[:, 0] + (g + 1) / 2 * (BOX[:, 1] - BOX[:, 0]))
    mine = torch.arange(len(X))[a.part[0]::a.part[1]]; out = torch.full((len(X), 7), np.nan, dtype=torch.float64)
    t0 = time.time(); part = f"{a.out}.part{a.part[0]}.npy"
    with torch.no_grad():
        for idx in mine.split(90):
            s, ph, r = convert(model, ref, X[idx]); out[idx] = smooth_form(s, ph)
            print(f"{int(idx[-1]) + 1}/{len(X)} worst residual {r.max():.1e} {time.time() - t0:.0f}s", flush=True)
    np.save(part, out.numpy())
    if a.part[1] > 1:
        return
    combine(a.nodes, [part], a.out)


def combine(nodes, parts, out):
    v = np.nanmax([np.load(p) for p in parts], 0).reshape(*nodes, 7)
    for k, n in enumerate(nodes):                            # values at Chebyshev nodes -> coefficients
        T = np.cos(np.pi * np.outer(np.arange(n), np.arange(n) + 0.5) / n) * 2 / n; T[0] /= 2
        v = np.moveaxis(np.tensordot(T, v, axes=(1, k)), 0, k)
    np.savez_compressed(out, coef=v, box=BOX, omega0=OMEGA0, in_plane=IN_PLANE)
    for p in parts: os.remove(p)
    print("largest last coefficients per axis:", [float(np.abs(np.take(v, [-1, -2], k)).max()) for k in range(3)])


if __name__ == "__main__":
    main()
