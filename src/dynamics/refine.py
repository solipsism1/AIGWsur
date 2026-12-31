"""Parallel-in-time refinement of predicted NRSur7dq4 dynamics.

The model's dynamics are 229 sequential time steps. Given an approximate trajectory at
all 230 nodes, every step can be checked at once: evaluate the known rates at all nodes
in one batch, form the residual of each step, and propagate the residuals with a
linearized step matrix. The propagation is a prefix product, computed in eight doubling
steps. Each pass is a quasi-Newton iteration whose fixed point is the exact NRSur7dq4
solution, so a rough network prediction becomes an accurate one.
"""

from __future__ import annotations

import numpy as np
import torch

from src.dynamics.nrsur_torch import NRSur7dq4Torch, fit_variables, quat_mul, rotate_z


def _affine_scan(M, r):
    """Solve d_{n+1} = M_n d_n + r_n, d_0 = 0, for all n (Hillis-Steele doubling)."""
    N, step = M.shape[1], 1
    while step < N:
        # element n covers steps (n-2^k, n]; combine with the one ending at n-step
        r = torch.cat([r[:, :step], r[:, step:] + (M[:, step:] @ r[:, :-step, :, None])[..., 0]], 1)
        M = torch.cat([M[:, :step], M[:, step:] @ M[:, :-step]], 1)
        step *= 2
    return r


class DynamicsRefiner:
    def __init__(self, sur: NRSur7dq4Torch, jacobian_degree: int = 99):
        self.s = sur
        n = len(sur.t)
        w = np.zeros((n - 1, 4))                      # weights of (k_{n-3}, ..., k_n)
        for i in range(3, n - 1):
            w[i] = sur.ab4[i]
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=sur.dtype, device=sur.device)
        self.w = T(w)
        self.dt = T(np.diff(sur.t))
        self.coef = sur.ds_coef[torch.as_tensor(sur.node_of_step, device=sur.device)]   # (230, M, 9)
        self.rk = T(sur.rk_dt)
        orders = torch.cat([sur.fits.a[sur.fits.ia], sur.fits.b[sur.fits.ib]], 1)
        keep = (orders[:, 1:].sum(1) <= jacobian_degree) & (orders[:, 1:].sum(1) > 0)
        self.low, self.low_coef = orders[keep], self.coef[:, keep]

    # ---- rates at all nodes at once -------------------------------------------------
    def _fits(self, q, u, coef=None):
        x = fit_variables(q[:, None], rotate_z(u[..., 1:4], u[..., 0]), rotate_z(u[..., 4:7], u[..., 0]))
        mono = self.s.fits.monomials(x)
        return torch.einsum("bnm,nmk->bnk", mono, self.coef if coef is None else coef)

    @staticmethod
    def _du(k, phase):
        c, s = torch.cos(phase), torch.sin(phase)
        rot = lambda a, b: (a * c - b * s, a * s + b * c)
        ax, ay = rot(k[..., 3], k[..., 4])
        bx, by = rot(k[..., 6], k[..., 7])
        return torch.stack([k[..., 2], ax, ay, k[..., 5], bx, by, k[..., 8]], -1)

    def _rates_and_jacobian(self, q, u):
        """du/dt at every node, and its 7x7 Jacobian from the low-order terms of the fits.

        An approximate Jacobian only slows convergence a little; it does not move the
        fixed point, which is set by the exact rates in the residual.
        """
        phase = u[..., 0]
        c, s = torch.cos(phase), torch.sin(phase)
        A, Bs = rotate_z(u[..., 1:4], phase), rotate_z(u[..., 4:7], phase)
        x = fit_variables(q[:, None], A, Bs)
        k = torch.einsum("bnm,nmk->bnk", self.s.fits.monomials(x), self.coef)
        d = self._du(k, phase)
        # dk/dx from the low-order monomials
        p = torch.stack([torch.ones_like(x), x, x * x, x * x * x], -1)                # (B,n,7,4)
        fac = torch.stack([p[..., j, :][..., self.low[:, j]] for j in range(7)], -2)   # (B,n,7,m)
        dfac = torch.stack([p[..., j, :][..., (self.low[:, j] - 1).clamp_min(0)] * self.low[:, j]
                            for j in range(1, 7)], -2)
        left = torch.cumprod(torch.cat([torch.ones_like(fac[..., :1, :]), fac[..., :-1, :]], -2), -2)
        right = torch.flip(torch.cumprod(torch.flip(
            torch.cat([fac[..., 1:, :], torch.ones_like(fac[..., :1, :])], -2), [-2]), -2), [-2])
        dm = dfac * left[..., 1:, :] * right[..., 1:, :]                               # (B,n,6,m)
        n, m = dm.shape[1], dm.shape[-1]
        dk = torch.matmul(dm.reshape(*dm.shape[:2], 6, m), self.low_coef)              # (B,n,6,9)
        # the third variable of each spin block mixes the two z components
        eta = q / (1 + q) ** 2
        den = 1 - 76 * eta / 113
        ha = ((q / (1 + q) - 38 * eta / 113) / den)[:, None, None]
        hb = ((1 / (1 + q) - 38 * eta / 113) / den)[:, None, None]
        zA = ha * dk[..., 2, :] + 0.5 * dk[..., 5, :]
        zB = hb * dk[..., 2, :] - 0.5 * dk[..., 5, :]
        G = torch.stack([dk[..., 0, :], dk[..., 1, :], zA, dk[..., 3, :], dk[..., 4, :], zB], -2)
        # rotate the perturbation (rows) to the coprecessing frame; phase moves the spins too
        c_, s_ = c[..., None], s[..., None]
        rows = torch.stack([
            -A[..., 0:1] * G[..., 1, :] + A[..., 1:2] * G[..., 0, :]
            - Bs[..., 0:1] * G[..., 4, :] + Bs[..., 1:2] * G[..., 3, :],
            c_ * G[..., 0, :] - s_ * G[..., 1, :], s_ * G[..., 0, :] + c_ * G[..., 1, :], G[..., 2, :],
            c_ * G[..., 3, :] - s_ * G[..., 4, :], s_ * G[..., 3, :] + c_ * G[..., 4, :], G[..., 5, :]], -2)
        J = self._du(rows, phase[..., None]).transpose(-1, -2).clone()                 # (B,n,7,7)
        # the rates themselves are rotated by the phase
        J[..., 1, 0] -= d[..., 2]
        J[..., 2, 0] += d[..., 1]
        J[..., 4, 0] -= d[..., 5]
        J[..., 5, 0] += d[..., 4]
        return d, k, J

    @staticmethod
    def _norm_u(u, nA, nB):
        unit = lambda v: v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-30)
        return torch.cat([u[..., :1], unit(u[..., 1:4]) * nA, unit(u[..., 4:7]) * nB], -1)

    def _rk_steps(self, q, u, fun):
        """The three Runge-Kutta start-up steps, applied to all three start nodes in parallel."""
        c = self.s.ds_coef
        dt = self.rk[None, :, None]
        k1 = fun(u, c[[0, 2, 4]])
        k2 = fun(u + dt * k1, c[[1, 3, 5]])
        k3 = fun(u + dt * k2, c[[1, 3, 5]])
        k4 = fun(u + 2 * dt * k3, c[[2, 4, 6]])
        return u + dt / 3 * (k1 + 2 * k2 + 2 * k3 + k4)

    def _ab4(self, y, k):
        """One explicit step from each node 3..n-2 using the four latest rates."""
        n = y.shape[1]
        w = self.w[3:, None]                                                         # (n-4,1,4)
        return y[:, 3:n - 1] + (w[..., 0] * k[:, :n - 4] + w[..., 1] * k[:, 1:n - 3]
                                + w[..., 2] * k[:, 2:n - 2] + w[..., 3] * k[:, 3:n - 1])

    def refine(self, params, u, iterations=1, jacobian=None):
        """``u`` (B, 230, 7) = guess for (phase, chiA, chiB) in the coprecessing frame."""
        q, A, Bs = params[:, 0], params[:, 1:4], params[:, 4:7]
        nA, nB = A.norm(dim=-1)[:, None, None], Bs.norm(dim=-1)[:, None, None]
        start = torch.cat([torch.zeros_like(q)[:, None], A, Bs], -1)[:, None]
        u = torch.cat([start, u[:, 1:]], 1)
        fun = lambda v, c: self._du(self._fits(q, v, c), v[..., 0])
        for _ in range(iterations):
            u = self._norm_u(u, nA, nB)
            d, _, J = self._rates_and_jacobian(q, u)
            nxt = self._norm_u(torch.cat([self._rk_steps(q, u[:, :3], fun), self._ab4(u, d)], 1), nA, nB)
            M, r = self._linear_steps(J, nxt - u[:, 1:])
            u = torch.cat([start, u[:, 1:] + _affine_scan(M, r)], 1)
        return self._norm_u(u, nA, nB)

    def _linear_steps(self, J, r):
        """Linearized steps d_{n+1} = M_n d_n + r_n equivalent to the four-rate scheme.

        The step uses the perturbation at the three previous nodes as well. Those are
        written in terms of d_n by running the linear steps backwards, which keeps the
        propagated state at seven numbers.
        """
        n = J.shape[1]
        w = self.w[3:, None, None]
        eye = torch.eye(7, dtype=J.dtype, device=J.device)
        K = [w[..., i] * J[:, i:n - 4 + i] for i in range(4)]                         # oldest first
        early = eye + self.dt[:3, None, None] * 0.5 * (J[:, :3] + J[:, 1:4])
        M = torch.cat([early, eye + K[0] + K[1] + K[2] + K[3]], 1)
        r = r[..., None]
        for _ in range(2):
            inv = torch.linalg.inv(M)
            late, rl = eye + K[3], r[:, 3:]
            back, off = eye, 0.0                     # d_{n-k} = back d_n - off
            for k in range(1, 4):
                iv, rr = inv[:, 3 - k:n - 1 - k], r[:, 3 - k:n - 1 - k]
                off = iv @ (off + rr)
                back = iv @ back
                late = late + K[3 - k] @ back
                rl = rl - K[3 - k] @ off
            M = torch.cat([early, late], 1)
        return M, torch.cat([r[:, :3], rl], 1)[..., 0]

    def frame(self, params, u, iterations=2):
        """Coprecessing-frame quaternion (B, 230, 4) for refined dynamics ``u``."""
        q = params[:, 0]
        c, s = torch.cos(u[..., 0]), torch.sin(u[..., 0])
        k = self._fits(q, u)
        ox, oy = k[..., 0] * c - k[..., 1] * s, k[..., 0] * s + k[..., 1] * c
        zero = torch.zeros_like(ox)
        om = torch.stack([zero, ox, oy, zero], -1)                                   # (B, 230, 4)
        ini = torch.zeros_like(om[:, :1]); ini[..., 0] = 1
        # first guess: ordered product of the per-step rotations
        w = self.w[3:, None]
        step = torch.cat([0.5 * self.dt[:3, None] * (om[:, :3] + om[:, 1:4]),
                          w[..., 0] * om[:, :-4] + w[..., 1] * om[:, 1:-3]
                          + w[..., 2] * om[:, 2:-2] + w[..., 3] * om[:, 3:-1]], 1)
        a = torch.linalg.norm(step, dim=-1, keepdim=True).clamp_min(1e-30)
        rot = torch.cat([torch.cos(a / 2), torch.sin(a / 2) * step[..., 1:] / a], -1)
        scan, j = rot, 1
        while j < scan.shape[1]:
            scan = torch.cat([scan[:, :j], quat_mul(scan[:, :-j], scan[:, j:])], 1)
            j *= 2
        Q = torch.cat([ini, scan], 1)
        unit = lambda v: v / torch.linalg.norm(v, dim=-1, keepdim=True)
        qdot = lambda p, o: 0.5 * quat_mul(p, o)

        def rk(p):
            y = torch.cat([p, u[:, :3]], -1)                                         # quat + u
            ds = self.s.ds_coef
            def g(y, cf):
                kk = self._fits(q, y[..., 4:], cf)
                cc, ss = torch.cos(y[..., 4]), torch.sin(y[..., 4])
                x_, y_ = kk[..., 0] * cc - kk[..., 1] * ss, kk[..., 0] * ss + kk[..., 1] * cc
                o = torch.stack([torch.zeros_like(x_), x_, y_, torch.zeros_like(x_)], -1)
                return torch.cat([qdot(y[..., :4], o), self._du(kk, y[..., 4])], -1)
            dt = self.rk[None, :, None]
            k1 = g(y, ds[[0, 2, 4]]); k2 = g(y + dt * k1, ds[[1, 3, 5]])
            k3 = g(y + dt * k2, ds[[1, 3, 5]]); k4 = g(y + 2 * dt * k3, ds[[2, 4, 6]])
            return (y + dt / 3 * (k1 + 2 * k2 + 2 * k3 + k4))[..., :4]

        for _ in range(iterations):
            nxt = unit(torch.cat([rk(Q[:, :3]), self._ab4(Q, qdot(Q, om))], 1))
            # residual as a small rotation carried in the inertial frame, where it adds up
            conj = Q[:, 1:] * torch.tensor([1., -1, -1, -1], dtype=Q.dtype, device=Q.device)
            e = quat_mul(nxt, conj)[..., 1:]
            v = torch.cumsum(e, 1)
            corr = unit(torch.cat([torch.ones_like(v[..., :1]), v], -1))
            Q = torch.cat([ini, unit(quat_mul(corr, Q[:, 1:]))], 1)
        return Q
