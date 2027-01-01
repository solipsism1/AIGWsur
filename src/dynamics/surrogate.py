"""Neural dynamics surrogate for NRSur7dq4.

    parameters -> network -> orbital phase, spins and frame (-> optional refinement) -> modes

The network (``FlowMap``, a chain of short time segments) gives the phase, spins and frame on
the 230 time nodes of NRSur7dq4. ``DynamicsRefiner`` can correct the prediction with the
model's own rates, and the co-orbital modes follow from the model's fits. Spins are given at
t = -4300 M, or, with ``omega_ref``, at a reference orbital frequency (dimensionless, per total
mass) in the frame defined there, as in NRSur7dq4 and LALSimulation.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from src.dynamics.flow_map import FlowMap
from src.dynamics.nrsur_torch import NRSur7dq4Torch
from src.dynamics.reference import spins_at_start, state_at_frequency, to_reference_frame
from src.dynamics.refine import DynamicsRefiner
from src.dynamics.rotation import rotate_modes


class DynamicsSurrogate:
    def __init__(self, nrsur_path: str, net: FlowMap, device="cpu"):
        self.model = NRSur7dq4Torch(nrsur_path, device=device)
        self.refiner = DynamicsRefiner(self.model)
        self.net = net.to(device).eval()
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=self.model.dtype, device=device)
        self.to_coorb = T(self.model.spline_matrix(self.model.t_coorb))
        self.t = self.model.t_coorb

    @classmethod
    def load(cls, checkpoint: str, nrsur_path: str, device="cpu") -> "DynamicsSurrogate":
        ck = torch.load(checkpoint, map_location=device, weights_only=True)
        net = FlowMap(**ck["config"])
        net.load_state_dict(ck["state_dict"])
        return cls(nrsur_path, net, device)

    def predict_dynamics(self, params):
        """Unrefined network prediction: (B, 230, 7) = (phase, chi1, chi2)."""
        return self.net(params)[..., 4:]

    def dynamics(self, params, refinements=1):
        """Quaternion, phase and spins (B, 230, 11); ``refinements=0`` is the bare network."""
        params = params.to(self.model.dtype)
        if refinements == 0:
            return self.net(params)
        u = self.refiner.refine(params, self.predict_dynamics(params), refinements)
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
