"""Batched, differentiable PyTorch evaluation of NRSur7dq4 (arXiv:1905.09300).

NRSur7dq4 is itself a set of small polynomial fits: at each of 230 time nodes, nine
fits give the time derivatives of the orbital phase, the coprecessing frame and the
two spins, which are advanced with a fixed Adams-Bashforth scheme; 248 further fits
give the co-orbital modes at empirical nodes. All fits share a small set of monomials
in (log q, spins), so a batch of binaries is one matrix product per node.

This module reproduces the reference implementation (gwsurrogate) with spins given at
the start of the model, t = -4300 M. It is used to generate training data on the fly,
to supply the co-orbital modes, and to refine network-predicted dynamics.

The coefficients are read from the public LAL data file NRSur7dq4_v1.0.h5
(https://zenodo.org/records/14999310).
"""

from __future__ import annotations

import h5py
import numpy as np
import torch
from scipy.interpolate import CubicSpline

Q_OFFSET, Q_SLOPE = -0.9857019407834238, 1.4298059216576398
MODES = [(l, m) for l in range(2, 5) for m in range(-l, l + 1)]


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a0, a1, a2, a3 = a.unbind(-1)
    b0, b1, b2, b3 = b.unbind(-1)
    return torch.stack([
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a2 * b3 - b2 * a3 + a0 * b1 + b0 * a1,
        a3 * b1 - b3 * a1 + a0 * b2 + b0 * a2,
        a1 * b2 - b1 * a2 + a0 * b3 + b0 * a3], -1)


def rotate_z(chi: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """Components of ``chi`` in a frame rotated by ``phase`` about z."""
    c, s = torch.cos(phase), torch.sin(phase)
    return torch.stack([chi[..., 0] * c + chi[..., 1] * s,
                        -chi[..., 0] * s + chi[..., 1] * c, chi[..., 2]], -1)


def fit_variables(q: torch.Tensor, chiA: torch.Tensor, chiB: torch.Tensor) -> torch.Tensor:
    """(q, co-orbital spins) -> the seven variables the NRSur7dq4 fits are written in."""
    q = q.expand(chiA.shape[:-1])
    az, bz = chiA[..., 2], chiB[..., 2]
    eta = q / (1 + q) ** 2
    hat = ((q * az + bz) / (1 + q) - 38 * eta / 113 * (az + bz)) / (1 - 76 * eta / 113)
    return torch.stack([Q_OFFSET + Q_SLOPE * torch.log(q), chiA[..., 0], chiA[..., 1], hat,
                        chiB[..., 0], chiB[..., 1], (az - bz) / 2], -1)


class _Fits:
    """Many polynomial fits evaluated together on their shared monomials."""

    def __init__(self, fits, dtype, device):
        orders = np.unique(np.concatenate([o for o, _ in fits]), axis=0)
        index = {tuple(o): i for i, o in enumerate(orders)}
        coef = np.zeros((len(orders), len(fits)))
        for k, (o, c) in enumerate(fits):
            for oi, ci in zip(o, c):
                coef[index[tuple(oi)], k] += ci
        # Build products as (spin A part) x (spin B part): far fewer multiplications.
        a, ia = np.unique(orders[:, :4], axis=0, return_inverse=True)
        b, ib = np.unique(orders[:, 4:], axis=0, return_inverse=True)
        t = lambda x: torch.as_tensor(np.asarray(x).ravel() if np.ndim(x) == 1 else x, device=device)
        self.a, self.b, self.ia, self.ib = t(a), t(b), t(ia.ravel()), t(ib.ravel())
        self.coef = torch.as_tensor(coef, dtype=dtype, device=device)

    @staticmethod
    def _products(x, orders):
        p = torch.stack([torch.ones_like(x), x, x * x, x * x * x], -1)     # (..., d, 4)
        out = p[..., 0, :][..., orders[:, 0]]
        for j in range(1, orders.shape[1]):
            out = out * p[..., j, :][..., orders[:, j]]
        return out

    def monomials(self, x):
        return (self._products(x[..., :4], self.a)[..., self.ia]
                * self._products(x[..., 4:], self.b)[..., self.ib])


def _ab4_weights(dt1, dt2, dt3, dt4):
    """Weights of (k1, k2, k3, k4) in one variable-step Adams-Bashforth step."""
    d12, d123, d23 = dt1 + dt2, dt1 + dt2 + dt3, dt2 + dt3
    D1, D2, D3 = dt1 * d12 * d123, dt1 * dt2 * d23, dt2 * d12 * dt3
    B = np.array([dt3 * d23 / D1, -dt3 * d123 / D2, d23 * d123 / D3])
    C = np.array([(d23 + dt3) / D1, -(d123 + dt3) / D2, (d123 + d23) / D3])
    D = np.array([1 / D1, -1 / D2, 1 / D3])
    w = -dt4 * (dt4 * 0.5 * B + dt4 ** 2 * C / 3 + dt4 ** 3 * 0.25 * D)
    return np.append(w, dt4 - w.sum())


class NRSur7dq4Torch:
    """``dynamics`` integrates the model's ODE; ``coorbital_modes`` evaluates its modes."""

    def __init__(self, path: str, device="cpu", dtype=torch.float64):
        self.device, self.dtype = device, dtype
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
        with h5py.File(path, "r") as f:
            t = f["t_ds"][:]
            names = ["omega_orb_0", "omega_orb_1", "omega"] + \
                    [f"chi{s}_{i}" for s in "AB" for i in range(3)]
            fits = [(f[f"ds_node_{i}/{n}_bfOrders"][:], f[f"ds_node_{i}/{n}_coefs"][:])
                    for i in range(len(t)) for n in names]
            self.t_coorb = f["t_coorb"][:]
            mode_fits, node_idx, self.pieces, basis = [], [], [], []
            for l in range(2, 5):
                for m in range(l + 1):
                    parts = ["real", "imag"] if m == 0 else ["Re+", "Re-", "Im+", "Im-"]
                    for p in parts:
                        g = f[f"hCoorb_{l}_{m}_{p}"]
                        idx = g["nodeIndices"][:]
                        s = len(node_idx)
                        for i in range(len(idx)):
                            mode_fits.append((g[f"nodeModelers/bfOrders_{i}"][:],
                                              g[f"nodeModelers/coefs_{i}"][:]))
                        node_idx.extend(idx.tolist())
                        self.pieces.append((l, m, p, slice(s, len(node_idx))))
                        basis.append(g["EIBasis"][:])
        self.t_all = t
        self.t = np.append(t[:6:2], t[6:])                    # the 230 solution nodes
        self.fits = _Fits(fits, dtype, device)
        self.ds_coef = self.fits.coef.reshape(-1, len(t), 9).permute(1, 0, 2).contiguous()
        self.node_of_step = np.append(np.arange(0, 6, 2), np.arange(6, len(t)))
        d = np.diff(self.t)
        self.ab4 = {n: _ab4_weights(d[n - 3], d[n - 2], d[n - 1], d[n]) for n in range(3, len(d))}
        self.rk_dt = np.diff(t)[:6:2]
        # co-orbital modes
        self.mode_fits = _Fits(mode_fits, dtype, device)
        self.basis = [T(b) for b in basis]
        # The modes are only needed at the distinct empirical time nodes.
        uniq, inv = np.unique(node_idx, return_inverse=True)
        self.mode_node, self.mode_node_inv = uniq, torch.as_tensor(inv.ravel(), device=device)
        self.to_mode_nodes = T(self.spline_matrix(self.t_coorb[uniq]))
        self.to_coorb = T(self.spline_matrix(self.t_coorb))

    def spline_matrix(self, t_out) -> np.ndarray:
        """Linear map from values on the 230 nodes to a natural cubic spline at ``t_out``."""
        return CubicSpline(self.t, np.eye(len(self.t)), bc_type="natural")(t_out)

    # ---- dynamics -----------------------------------------------------------------
    def rates(self, i, q, y):
        """dy/dt at node ``i`` of ``t_all`` for y = (quat, phase, chiA, chiB) coprecessing."""
        phase = y[..., 4]
        x = fit_variables(q, rotate_z(y[..., 5:8], phase), rotate_z(y[..., 8:11], phase))
        return self.assemble(self.fits.monomials(x) @ self.ds_coef[i], y)

    @staticmethod
    def assemble(k, y):
        phase = y[..., 4]
        c, s = torch.cos(phase), torch.sin(phase)
        rot = lambda a, b: (a * c - b * s, a * s + b * c)
        ox, oy = rot(k[..., 0], k[..., 1])
        q0, q1, q2, q3 = y[..., :4].unbind(-1)
        ax, ay = rot(k[..., 3], k[..., 4])
        bx, by = rot(k[..., 6], k[..., 7])
        return torch.stack([
            -0.5 * q1 * ox - 0.5 * q2 * oy, -0.5 * q3 * oy + 0.5 * q0 * ox,
            0.5 * q3 * ox + 0.5 * q0 * oy, 0.5 * q1 * oy - 0.5 * q2 * ox,
            k[..., 2], ax, ay, k[..., 5], bx, by, k[..., 8]], -1)

    @staticmethod
    def _normalize(y, nA, nB):
        # the tiny floor only matters for exactly zero spins
        unit = lambda v: v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-30)
        return torch.cat([unit(y[..., :4]), y[..., 4:5], unit(y[..., 5:8]) * nA,
                          unit(y[..., 8:11]) * nB], -1)

    def dynamics(self, params: torch.Tensor) -> torch.Tensor:
        """``params`` (B, 7) = (q, chiA, chiB) at t = -4300 M -> y (B, 230, 11)."""
        p = params.to(self.dtype)
        q, A, Bs = p[:, 0], p[:, 1:4], p[:, 4:7]
        nA, nB = A.norm(dim=-1, keepdim=True), Bs.norm(dim=-1, keepdim=True)
        y = torch.zeros(len(p), 11, dtype=self.dtype, device=p.device)
        y[:, 0] = 1
        y = torch.cat([y[:, :5], A, Bs], -1)
        ys, ks = [y], []
        for i, dt in enumerate(self.rk_dt):
            k1 = self.rates(2 * i, q, y)
            k2 = self.rates(2 * i + 1, q, y + dt * k1)
            k3 = self.rates(2 * i + 1, q, y + dt * k2)
            k4 = self.rates(2 * i + 2, q, y + 2 * dt * k3)
            y = self._normalize(y + dt / 3 * (k1 + 2 * k2 + 2 * k3 + k4), nA, nB)
            ys.append(y)
            ks.append(k1)
        for n in range(3, len(self.t) - 1):
            ks.append(self.rates(int(self.node_of_step[n]), q, y))
            w = self.ab4[n]
            y = self._normalize(y + w[0] * ks[-4] + w[1] * ks[-3] + w[2] * ks[-2] + w[3] * ks[-1],
                                nA, nB)
            ys.append(y)
        return torch.stack(ys, 1)

    # ---- waveform -----------------------------------------------------------------
    def coorbital_nodes(self, q, y):
        """Values of the 248 co-orbital node fits for dynamics ``y`` on the 230 nodes."""
        z = torch.einsum("nt,btk->bnk", self.to_mode_nodes, y[..., 4:11])
        phase = z[..., 0]
        nA = torch.linalg.norm(y[:, :1, 5:8], dim=-1, keepdim=True)
        nB = torch.linalg.norm(y[:, :1, 8:11], dim=-1, keepdim=True)
        unit = lambda v: v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-30)
        x = fit_variables(q[:, None], rotate_z(unit(z[..., 1:4]) * nA, phase),
                          rotate_z(unit(z[..., 4:7]) * nB, phase))
        mono = self.mode_fits.monomials(x)                                   # (B, n_uniq, M)
        # pick each fit's own time node, then contract with its coefficients
        coef = self.mode_fits.coef                                           # (M, 248)
        out = []
        for u in range(len(self.mode_node)):
            cols = torch.nonzero(self.mode_node_inv == u).ravel()
            out.append((cols, mono[:, u] @ coef[:, cols]))
        vals = torch.zeros(len(q), coef.shape[1], dtype=self.dtype, device=mono.device)
        return vals.index_copy(1, torch.cat([c for c, _ in out]), torch.cat([v for _, v in out], 1))

    def coorbital_modes(self, q, y, basis=None):
        """Co-orbital modes (B, 21, N) in ``MODES`` order on ``t_coorb`` (or a resampled basis)."""
        return assemble_modes(self.coorbital_nodes(q, y), self.pieces, self.basis if basis is None else basis)

    def inertial_modes(self, q, y):
        """Inertial-frame modes r h_lm / M (B, 21, 2000) on ``t_coorb`` for dynamics ``y``."""
        from src.dynamics.rotation import rotate_modes
        z = torch.einsum("nt,btk->bnk", self.to_coorb, y[..., :5])
        return rotate_modes(self.coorbital_modes(q, y), z[..., :4] / z[..., :4].norm(dim=-1, keepdim=True), z[..., 4])


def assemble_modes(values, pieces, basis):
    """Values (B, 248) of the mode components at their time nodes -> complex modes (B, 21, N).

    ``pieces`` lists (l, m, part, slice of ``values``), and ``basis`` the interpolants of each.
    """
    c = {(l, m, p): values[:, s] @ b for (l, m, p, s), b in zip(pieces, basis)}
    out = []
    for l, m in MODES:
        if m == 0:
            out.append(torch.complex(c[l, 0, "real"], c[l, 0, "imag"]))
        else:
            a = abs(m)
            rp, rm, ip, im = (c[l, a, p] for p in ("Re+", "Re-", "Im+", "Im-"))
            out.append(torch.complex(rp - rm, im - ip) if m > 0 else torch.complex(rp + rm, ip + im))
    return torch.stack(out, 1)
