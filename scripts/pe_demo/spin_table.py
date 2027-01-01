"""Chebyshev table of the spin conversion used by the Appendix A test of the standalone network.

The test samples (q, chi1z, chi2z) with the in-plane spins fixed at the reference frequency
omega0 = 0.021, while the network starts at t = -4300 M. Converting on every likelihood call
needs a root search. The result depends on three numbers only, and smoothly so once the
orbital phase accumulated between the two times is factored out, so it is tabulated here.
The network's own spin evolution defines the conversion; NRSur7dq4 is not used.

    python scripts/pe_demo/spin_table.py
"""
from __future__ import annotations
import argparse, os, sys, time
from functools import partial
import numpy as np
import torch

sys.path.append(os.getcwd())
from src.dynamics.nrsur_torch import rotate_z
from src.dynamics.reference import inverse_jacobian, spins_at_start, state_at_frequency, with_norms_of
from src.dynamics.standalone import NeuralSurrogate

TABLE = "scripts/pe_demo/spin_table.npz"
OMEGA0 = 0.021
IN_PLANE = (0.10, 0.05, -0.10, 0.05)                        # chi1x, chi1y, chi2x, chi2y
BOX = np.array([[1.0, 4.0], [-0.8, 0.8], [-0.8, 0.8]])      # q, chi1z, chi2z: the prior


def at_reference(x):
    """(q, chi1, chi2) at omega0 for rows (q, chi1z, chi2z)."""
    f = lambda v: torch.full_like(x[:, 0], v)
    return torch.stack([x[:, 0], f(IN_PLANE[0]), f(IN_PLANE[1]), x[:, 1], f(IN_PLANE[2]), f(IN_PLANE[3]), x[:, 2]], 1)


def convert_network(net, x, guess=None):
    """Start parameters (B, 7) from the network, by root search. ``guess``: an approximate result."""
    om = torch.full_like(x[:, 0], OMEGA0); g = net.guess_start if guess is None else lambda *_: guess[:, 1:]
    return spins_at_start(net.motion, net.state_at, g, at_reference(x), om, tol=3e-6, fail=1e-4)


def convert_exact(model, refiner, net, x, guess, tol=1e-8):
    """Start parameters (B, 7) from NRSur7dq4, by root search from ``guess``. The network supplies
    the Jacobian, which is much cheaper; the residual, and so the result, is NRSur7dq4's own."""
    p = at_reference(x); q, target, om = p[:, :1], p[:, 1:], torch.full_like(x[:, 0], OMEGA0)

    def residual(dynamics, state_at, y):
        s = state_at(q[:, 0], dynamics(torch.cat([q, y], 1)), om)
        return torch.cat([rotate_z(s[:, 5:8], s[:, 4]), rotate_z(s[:, 8:11], s[:, 4])], 1) - target

    with torch.no_grad():
        onto = with_norms_of(target); y = onto(guess[:, 1:])
        inv = inverse_jacobian(partial(residual, net.motion, net.state_at), y)
        for _ in range(12):
            r = residual(model.dynamics, partial(state_at_frequency, refiner), y)
            if r.abs().max() < tol: return torch.cat([q, y], 1)
            y = onto(y - (inv @ r[..., None])[..., 0])
    raise RuntimeError(f"conversion did not converge: {r.abs().max():.1e}")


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
    ap.add_argument("--model", default="runs/standalone_v2/model.pt")
    ap.add_argument("--nodes", type=int, nargs=3, default=[24, 20, 18])
    ap.add_argument("--out", default=TABLE)
    a = ap.parse_args(); net = NeuralSurrogate.load(a.model); t0 = time.time(); out = []
    ax = [np.cos(np.pi * (np.arange(n) + 0.5) / n) for n in a.nodes]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    X = torch.as_tensor(BOX[:, 0] + (g + 1) / 2 * (BOX[:, 1] - BOX[:, 0]))
    with torch.no_grad():
        for x in X.split(256):
            s = convert_network(net, x); p = net.state_at(x[:, 0], net.motion(s), torch.full_like(x[:, 0], OMEGA0))[:, 4]
            out.append(torch.cat([rotate_z(s[:, 1:4], p), rotate_z(s[:, 4:7], p), p[:, None]], 1))
            print(f"{256 * len(out)}/{len(X)} {time.time() - t0:.0f}s", flush=True)
    v = torch.cat(out).numpy().reshape(*a.nodes, 7)
    for k, n in enumerate(a.nodes):                          # values at Chebyshev nodes -> coefficients
        C = 2 / n * np.cos(np.pi * np.outer(np.arange(n), np.arange(n) + 0.5) / n); C[0] /= 2
        v = np.moveaxis(np.tensordot(C, v, (1, k)), 0, k)
    np.savez_compressed(a.out, coef=v.astype(np.float32), box=BOX)


if __name__ == "__main__":
    main()
