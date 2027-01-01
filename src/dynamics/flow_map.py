"""Learned flow map for the NRSur7dq4 dynamics.

The 230 time nodes are split into short segments. For each segment one small network maps
the state at its start (mass ratio and the two spins in the co-orbital frame) to the
orbital phase, spins and frame rotation at every node of the segment. The end of one
segment is the start of the next. Over a short segment this map is close to a low-order
polynomial, so each network has a polynomial skip connection and learns only the remainder.
NRSur7dq4's equations are not used at run time.
"""

from __future__ import annotations

import torch

from src.dynamics.bank import Bank, monomials
from src.dynamics.nrsur_torch import fit_variables, quat_mul, rotate_z

N_CH = 10                                            # phase, chi1 (3), chi2 (3), rotation (3)
DEFAULT_BOUNDS = (0, 14, 29, 43, 58, 72, 87, 101, 116, 128, 140, 150, 160, 167, 175, 181, 188, 194, 200, 205,
                  210, 214, 219, 224, 229)                   # 24 segments


def conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


class FlowMap(Bank):
    """One network per segment, evaluated together during training (leading axis = segment)."""

    def __init__(self, bounds=DEFAULT_BOUNDS, width=256, depth=3, degree=4):
        sizes = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
        super().__init__(len(sizes), max(sizes) * N_CH, width, depth, degree)
        self.config = dict(bounds=tuple(bounds), width=width, depth=depth, degree=degree)
        self.bounds, self.sizes = tuple(bounds), sizes

    def segment(self, k, x):
        """``x`` (B, 7) -> (B, n, 10) for segment ``k``."""
        k_ = slice(k, k + 1)
        y = monomials(x, self.degree) @ self.poly[k] + self.net(x[None], k_)[0] * self.scale[k]
        return y[:, :self.sizes[k] * N_CH].reshape(len(x), -1, N_CH)

    def forward(self, params):
        """``params`` (B, 7) at t = -4300 M -> (quaternion, phase, chi1, chi2), (B, 230, 11)."""
        return self.chain(params, lambda k, q, A, B: self.segment(k, self.features(q, A, B)))

    def chain(self, params, segment):
        """Join the segments. ``segment(k, q, chi1, chi2)`` gives (B, n, 10) from the state at its start."""
        q, A, B = params[:, 0], params[:, 1:4], params[:, 4:7]
        nA, nB = A.norm(dim=-1)[:, None, None], B.norm(dim=-1)[:, None, None]
        unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        phase = torch.zeros_like(q)
        full = torch.zeros(len(q), 4, dtype=q.dtype, device=q.device)
        full[:, 0] = 1                                                           # co-orbital frame
        zero = torch.zeros_like(q)
        out = [torch.cat([full, zero[:, None], A, B], -1)[:, None]]
        for k in range(len(self.sizes)):
            y = segment(k, q, A, B).to(q.dtype)
            dphi = y[..., 0]
            a, b = unit(y[..., 1:4]) * nA, unit(y[..., 4:7]) * nB                # start node's co-orbital frame
            ph = phase[:, None] + dphi
            rel = unit(torch.cat([torch.ones_like(dphi)[..., None], y[..., 7:]], -1))
            turn = lambda p: torch.stack([torch.cos(p / 2), torch.zeros_like(p), torch.zeros_like(p),
                                          torch.sin(p / 2)], -1)
            n = ph.shape[1]
            cop = quat_mul(quat_mul(full[:, None].expand(-1, n, -1), rel),
                           turn(-phase)[:, None].expand(-1, n, -1))              # coprecessing frame
            p0 = -phase[:, None].expand(-1, n)
            out.append(torch.cat([cop, ph[..., None], rotate_z(a, p0), rotate_z(b, p0)], -1))
            A, B = rotate_z(a[:, -1], dphi[:, -1]), rotate_z(b[:, -1], dphi[:, -1])
            phase = ph[:, -1]
            full = quat_mul(cop[:, -1], turn(phase))
        return torch.cat(out, 1)


def segment_targets(y, q, bounds):
    """Inputs (K, N, 7 raw variables) and outputs [(N, n, 10)] of every segment from trajectories ``y`` (N, 230, 11)."""
    X, Y = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        s, t = y[:, a], y[:, a + 1:b + 1]
        n, ph = b - a, s[:, 4]
        P = ph[:, None].expand(-1, n)
        rz = torch.stack([torch.cos(ph / 2), torch.zeros_like(ph), torch.zeros_like(ph), torch.sin(ph / 2)], -1)
        full = quat_mul(s[:, :4], rz)
        rel = quat_mul(quat_mul(conj(full)[:, None].expand(-1, n, -1), t[..., :4]), rz[:, None].expand(-1, n, -1))
        X.append(fit_variables(q, rotate_z(s[:, 5:8], ph), rotate_z(s[:, 8:], ph)))
        Y.append(torch.cat([(t[..., 4] - P)[..., None], rotate_z(t[..., 5:8], P), rotate_z(t[..., 8:], P),
                            rel[..., 1:] / rel[..., :1]], -1))
    return torch.stack(X), Y
