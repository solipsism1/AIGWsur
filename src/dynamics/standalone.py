"""Standalone neural surrogate of NRSur7dq4: parameters -> networks -> waveform modes.

    from src.dynamics.standalone import NeuralSurrogate
    h = NeuralSurrogate.load("runs/standalone_v2/model.pt").modes(params)

``FlowMap`` gives the binary's motion and ``ModeNet`` the modes in the co-orbital frame; the rest
is the rotation to the inertial frame. A third, small bank gives the orbital frequency, which is
needed only when spins are specified at a reference frequency. One checkpoint file holds
everything, NRSur7dq4's data file is not needed, and every step is differentiable.
"""

from __future__ import annotations

import torch

from src.dynamics.bank import Bank
from src.dynamics.flow_map import FlowMap
from src.dynamics.mode_net import ModeNet, spline_matrix
from src.dynamics.nrsur_torch import rotate_z
from src.dynamics.reference import (_lagrange, _renormalize, newton, spins_at_start, time_of_frequency,
                                    to_reference_frame, with_norms_of)
from src.dynamics.rotation import rotate_modes


def is_standalone(path):
    """Whether a checkpoint holds the full surrogate, and not only the motion networks."""
    return "motion" in torch.load(path, map_location="cpu", weights_only=True)


class FrequencyNet(Bank):
    """Orbital frequency (B, K) at the first ``K`` time nodes, from the co-orbital state at each."""

    def __init__(self, K, width=32, depth=2, degree=2):
        super().__init__(K, 1, width, depth, degree)
        self.config = dict(K=K, width=width, depth=depth, degree=degree)

    def states(self, q, y):
        """Inputs (K, B, 7) of the networks for dynamics ``y`` (B, 230, 11)."""
        u = y[:, :len(self.w_in), 4:].transpose(0, 1)
        return self.features(q, rotate_z(u[..., 1:4], u[..., 0]), rotate_z(u[..., 4:7], u[..., 0]))

    def forward(self, x):
        return (self.polynomial(x) + self.net(x) * self.scale)[..., 0].T.double()


class NeuralSurrogate(torch.nn.Module):
    def __init__(self, motion: FlowMap, modes: ModeNet, frequency: FrequencyNet, t_nodes, t):
        """``t_nodes``: the 230 times of the motion; ``t``: sample times of the modes (in M)."""
        super().__init__()
        self.motion, self.mode_net, self.frequency = motion, modes, frequency
        self.register_buffer("t_nodes", torch.as_tensor(t_nodes, dtype=torch.float64))
        self.register_buffer("t", torch.as_tensor(t, dtype=torch.float64))
        self.register_buffer("to_samples", spline_matrix(self.t_nodes.cpu().numpy(), self.t.cpu().numpy()), persistent=False)

    def modes(self, params, omega_ref=None):
        """Inertial-frame modes r h_lm / M, (B, 21, len(t)), for (q, chi1, chi2), (B, 7).

        The spins are those at t = -4300 M or, with ``omega_ref``, where the orbital frequency (in units
        of 1 / total mass) has that value, in the frame defined there, as in LALSimulation.
        """
        params = params.to(torch.float64)
        if omega_ref is None:
            y = self.motion(params)
        else:
            omega_ref = torch.as_tensor(omega_ref, dtype=params.dtype, device=params.device).expand(len(params))
            # the networks work in single precision, so the iteration cannot go below about 1e-6
            params = spins_at_start(self.motion, self.state_at, self.guess_start, params, omega_ref, tol=3e-6, fail=1e-4)
            y = self.motion(params)
            y = to_reference_frame(y, self.state_at(params[:, 0], y, omega_ref))
        h = self.mode_net(params[:, 0], y)
        z = torch.einsum("nt,btk->bnk", self.to_samples, y[..., :5])
        return rotate_modes(h, z[..., :4] / z[..., :4].norm(dim=-1, keepdim=True), z[..., 4])

    forward = modes

    def state_at(self, q, y, omega_ref):
        """Quaternion, phase and coprecessing spins (B, 11) where the orbital frequency is ``omega_ref``."""
        om = self.frequency(self.frequency.states(q, y))
        time, idx = time_of_frequency(self.t_nodes[:om.shape[1]], om, omega_ref)
        nodes = y.gather(1, idx[..., None].expand(-1, -1, y.shape[-1]))
        return _renormalize(_lagrange(self.t_nodes[idx], nodes, time), y)

    def guess_start(self, q, target, omega_ref):
        """Approximate start spins, from walking back in time through the segments of the motion."""
        x = self.frequency.features(q, target[:, :3], target[:, 3:])
        t = self.t_nodes[:len(self.frequency.w_in)]
        om = self.frequency(x.expand(len(t), -1, -1))                           # as if the spins stayed fixed in the orbit
        time, _ = time_of_frequency(t, torch.cummax(om, 1).values, omega_ref)
        for _ in range(3):
            start = self._walk_back(q, target, time)
            y = self.motion(torch.cat([q[:, None], start], 1))                   # when it really gets there
            time, _ = time_of_frequency(t, torch.cummax(self.frequency(self.frequency.states(q, y)), 1).values, omega_ref)
        return self._walk_back(q, target, time)

    def _walk_back(self, q, target, time):
        """Spins at the start, given those at ``time``: the segments of the motion inverted one by one."""
        end, b, onto = target, torch.arange(len(q), device=q.device), with_norms_of(target)
        turn = lambda s, p: torch.cat([rotate_z(s[:, :3], p), rotate_z(s[:, 3:], p)], 1)
        for k in range(len(self.motion.sizes) - 1, -1, -1):
            tk = self.t_nodes[self.motion.bounds[k]:self.motion.bounds[k + 1] + 1]
            here = time > tk[0]
            if not bool(here.any()):
                continue
            at = time.clamp(tk[0], tk[-1])
            pos = (torch.searchsorted(tk, at[:, None], right=True)[:, 0] - 1).clamp(0, len(tk) - 2)
            frac = ((at - tk[pos]) / (tk[pos + 1] - tk[pos]))[:, None]

            def forward(s):
                """Phase and spins at ``at``, in the co-orbital frame of the segment's start."""
                seg = self.motion.segment(k, self.motion.features(q, s[:, :3], s[:, 3:])).to(s.dtype)[..., :7]
                seg = torch.cat([torch.cat([torch.zeros_like(q)[:, None], s], 1)[:, None], seg], 1)
                return seg[b, pos] * (1 - frac) + seg[b, pos + 1] * frac

            start = end
            for _ in range(4):                                                   # rough solution: fixed-point steps
                u = forward(start)
                start = onto(turn(end, -u[:, 0]) - (u[:, 1:] - start))
            start, _ = newton(lambda s: turn(forward(s)[:, 1:], forward(s)[:, 0]) - end, start, onto, tol=1e-4)
            end = torch.where(here[:, None], start, end)
        return end

    def save(self, path):
        torch.save({"motion": self.motion.config, "modes": self.mode_net.config,
                    "frequency": self.frequency.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        s = ck["state_dict"]
        out = cls(FlowMap(**ck["motion"]), ModeNet(**ck["modes"]), FrequencyNet(**ck["frequency"]), s["t_nodes"], s["t"])
        out.load_state_dict(s)
        return out.to(device).eval()
