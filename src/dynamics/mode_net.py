"""Learned co-orbital modes: from the binary's motion to the waveform in its co-orbital frame.

Every component of the modes is sampled at a few times of its own (empirical interpolation, 202
different times in all). A bank holds one small network per time, which maps the mass ratio and the
spins at that moment, in the co-orbital frame, to the components sampled then. Fixed
interpolants turn the samples into full time series. NRSur7dq4 is not used at run time.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from src.dynamics.bank import Bank
from src.dynamics.nrsur_torch import assemble_modes, rotate_z


def spline_matrix(t_in, t_out) -> torch.Tensor:
    """Linear map from values at ``t_in`` to their natural cubic spline at ``t_out``."""
    return torch.as_tensor(CubicSpline(t_in, np.eye(len(t_in)), bc_type="natural")(t_out))


class ModeNet(Bank):
    def __init__(self, n_times, n_values, n_samples, pieces, width=64, depth=3, degree=3):
        """``pieces`` lists (l, m, part, first value, last value + 1) for the mode components."""
        super().__init__(n_times, 4, width, depth, degree)
        self.config = dict(n_times=n_times, n_values=n_values, n_samples=n_samples,
                           pieces=[list(p) for p in pieces], width=width, depth=depth, degree=degree)
        self.pieces = [(l, m, part, slice(a, b)) for l, m, part, a, b in pieces]
        self.register_buffer("where", torch.zeros(2, n_values, dtype=torch.long))      # (network, output) of each value
        self.register_buffer("basis", torch.zeros(n_values, n_samples, dtype=torch.float64))
        self.register_buffer("to_times", torch.zeros(n_times, 230, dtype=torch.float64))

    def states(self, q, y):
        """Inputs (n_times, B, 7) of the networks for dynamics ``y`` (B, 230, 11)."""
        z = torch.einsum("nt,btk->nbk", self.to_times.to(y.dtype), y[..., 4:11])
        unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        A, B = (unit(z[..., a:a + 3]) * y[:, 0, a + 4:a + 7].norm(dim=-1)[None, :, None] for a in (1, 4))
        return self.features(q, rotate_z(A, z[..., 0]), rotate_z(B, z[..., 0]))

    def values(self, x):
        """Mode components (B, n_values) at their own times from the networks' inputs."""
        out = self.polynomial(x) + self.net(x) * self.scale
        return out[self.where[0], :, self.where[1]].T

    def forward(self, q, y):
        """Co-orbital modes (B, 21, n_samples)."""
        v = self.values(self.states(q, y)).to(self.basis.dtype)
        return assemble_modes(v, self.pieces, [self.basis[s] for *_, s in self.pieces])
