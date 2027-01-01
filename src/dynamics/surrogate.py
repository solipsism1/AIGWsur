"""Neural dynamics surrogate for NRSur7dq4.

    parameters -> network -> orbital phase and spins -> refinement -> frame -> modes

The network gives the dynamics on the 230 time nodes of NRSur7dq4. There are two kinds:
``FlowMap`` (chained short segments; also predicts the frame) and ``DynamicsNet`` (phase and
spins over the whole time range at once). ``DynamicsRefiner`` can correct either
prediction with the model's own rates, and the co-orbital modes follow
from the model's fits. Spins are given at t = -4300 M, or, with ``omega_ref``, at a
reference orbital frequency (dimensionless, per total mass) in the frame defined there,
as in NRSur7dq4 and LALSimulation.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import CubicSpline

from src.dynamics.flow_map import FlowMap
from src.dynamics.nrsur_torch import NRSur7dq4Torch, fit_variables
from src.dynamics.reference import spins_at_start, state_at_frequency, to_reference_frame
from src.dynamics.refine import DynamicsRefiner
from src.dynamics.rotation import rotate_modes


class DynamicsNet(nn.Module):
    """Residual MLP from the seven fit variables to principal components."""

    def __init__(self, width=768, depth=5, n_out=200):
        super().__init__()
        self.config = dict(width=width, depth=depth, n_out=n_out)
        self.inp = nn.Linear(7, width)
        self.hidden = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.out = nn.Linear(width, n_out)
        self.linear = nn.Linear(7, n_out)
        self.register_buffer("out_scale", torch.ones(n_out))
        self.register_buffer("in_scale", torch.tensor([1.0] + [1.25] * 6))

    def forward(self, params):
        """``params`` (B, 7) = (q, chi1, chi2) with spins at t = -4300 M."""
        x = fit_variables(params[:, 0], params[:, 1:4], params[:, 4:7]).to(self.in_scale.dtype) * self.in_scale
        z = nn.functional.silu(self.inp(x))
        for layer in self.hidden:
            z = z + nn.functional.silu(layer(z))
        return (self.out(z) + self.linear(x)) * self.out_scale


class DynamicsSurrogate:
    def __init__(self, nrsur_path: str, net: nn.Module, basis: dict | None = None, device="cpu"):
        self.model = NRSur7dq4Torch(nrsur_path, device=device)
        self.refiner = DynamicsRefiner(self.model)
        self.net = net.to(device).eval()
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=self.model.dtype, device=device)
        if basis is not None:
            self.mean, self.components, self.weights = T(basis["mean"]), T(basis["components"]), T(basis["weights"])
        self.to_coorb = T(self.model.spline_matrix(self.model.t_coorb))
        self.t = self.model.t_coorb

    @classmethod
    def load(cls, checkpoint: str, nrsur_path: str, device="cpu") -> "DynamicsSurrogate":
        ck = torch.load(checkpoint, map_location=device, weights_only=True)
        flow = "bounds" in ck["config"]
        net = (FlowMap if flow else DynamicsNet)(**ck["config"])
        net.load_state_dict(ck["state_dict"])
        if flow:
            return cls(nrsur_path, net, device=device)
        return cls(nrsur_path, net, {k: ck[k].cpu() for k in ("mean", "components", "weights")}, device)

    def predict_dynamics(self, params):
        """Unrefined network prediction: (B, 230, 7) = (phase, chi1, chi2)."""
        if isinstance(self.net, FlowMap):
            return self.net(params)[..., 4:]
        c = self.net(params).to(self.model.dtype)
        u = ((c @ self.components.T + self.mean) / self.weights).reshape(-1, 230, 7)
        return self.refiner._norm_u(u, params[:, 1:4].norm(dim=-1)[:, None, None],
                                    params[:, 4:7].norm(dim=-1)[:, None, None])

    def dynamics(self, params, refinements=1):
        """Quaternion, phase and spins (B, 230, 11); ``refinements=0`` is the bare network."""
        params = params.to(self.model.dtype)
        if refinements == 0 and isinstance(self.net, FlowMap):
            return self.net(params)
        u = self.predict_dynamics(params)
        if refinements:
            u = self.refiner.refine(params, u, refinements)
        return torch.cat([self.refiner.frame(params, u, 3), u], -1)

    def modes_from_dynamics(self, params, y):
        """Inertial-frame modes (B, 21, 2000) of r h / M on ``self.t`` (in units of M)."""
        params = params.to(self.model.dtype)
        h = self.model.coorbital_modes(params[:, 0], y)
        z = torch.einsum("nt,btk->bnk", self.to_coorb, y[..., :5])
        quat = z[..., :4] / z[..., :4].norm(dim=-1, keepdim=True)
        return rotate_modes(h, quat, z[..., 4])

    def _modes(self, params, omega_ref, dynamics):
        params = params.to(self.model.dtype)
        if omega_ref is None:
            return self.modes_from_dynamics(params, dynamics(params))
        omega_ref = torch.as_tensor(omega_ref, dtype=params.dtype, device=params.device).expand(len(params))
        start = spins_at_start(dynamics, self.refiner, params, omega_ref)
        y = dynamics(start)
        return self.modes_from_dynamics(
            start, to_reference_frame(y, state_at_frequency(self.refiner, start[:, 0], y, omega_ref)))

    def modes(self, params, refinements=1, omega_ref=None):
        return self._modes(params, omega_ref, lambda p: self.dynamics(p, refinements))

    def reference_modes(self, params, omega_ref=None):
        """Modes of NRSur7dq4 itself, by stepping its equations."""
        return self._modes(params, omega_ref, self.model.dynamics)


def resample(t_in, modes, t_out):
    """Cubic-spline resampling of modes in time (NumPy; for evaluation and plotting)."""
    return CubicSpline(t_in, np.asarray(modes), axis=-1)(t_out)
