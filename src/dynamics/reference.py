"""Spins specified at a reference orbital frequency instead of the start of the time grid.

Parameter estimation quotes spins at a reference frequency, in the frame set there by the
orbital angular momentum and the line between the holes. NRSur7dq4 steps its equations
from t = -4300 M. ``spins_at_start`` finds the start spins whose evolution passes through the requested
ones, by Newton iteration on whatever dynamics function is given. Its last step
carries derivatives, which makes the conversion differentiable (implicit function theorem).
"""

from __future__ import annotations

import torch

from src.dynamics.nrsur_torch import fit_variables, quat_mul, rotate_z


def _hermite(t, t0, h, y0, y1, d0, d1):
    s = ((t - t0) / h)[:, None]
    h = h[:, None]
    return ((1 + 2 * s) * (1 - s) ** 2 * y0 + s * (1 - s) ** 2 * h * d0
            + s ** 2 * (3 - 2 * s) * y1 + s ** 2 * (s - 1) * h * d1)


def state_at_frequency(refiner, q, y, omega_ref):
    """Quaternion, phase and coprecessing spins (B, 11) where the orbital frequency is ``omega_ref``."""
    k = refiner._fits(q, y[..., 4:])
    om, t, b = k[..., 2], refiner.s.t, torch.arange(len(y), device=y.device)
    t = torch.as_tensor(t, dtype=y.dtype, device=y.device)
    if bool((om[:, 0] > omega_ref).any()) or bool((om.amax(1) <= omega_ref).any()):
        raise ValueError("omega_ref is outside the range covered by NRSur7dq4 for some binary")
    i = ((om > omega_ref[:, None]).to(torch.int8).argmax(1) - 1).clamp(1, len(t) - 3)
    idx = i[:, None] + torch.arange(-1, 3, device=y.device)                       # four nodes around it
    tn, wn = t[idx], om[b[:, None], idx]
    time = tn[:, 1] + (omega_ref - wn[:, 1]) * (tn[:, 2] - tn[:, 1]) / (wn[:, 2] - wn[:, 1])

    def omega_at(x):                                                             # cubic through the four nodes
        out = 0
        for a in range(4):
            term = wn[:, a]
            for c in range(4):
                if c != a:
                    term = term * (x - tn[:, c]) / (tn[:, a] - tn[:, c])
            out = out + term
        return out

    for _ in range(4):
        slope = (omega_at(time + 0.5) - omega_at(time - 0.5)).detach()
        time = time - (omega_at(time) - omega_ref) / slope
    rate = refiner.s.assemble(k.reshape(-1, 9), y.reshape(-1, 11)).reshape(y.shape)
    s = _hermite(time, t[i], t[i + 1] - t[i], y[b, i], y[b, i + 1], rate[b, i], rate[b, i + 1])
    fix = lambda v, size: v / v.norm(dim=1, keepdim=True).clamp_min(1e-30) * size   # undo interpolation error
    return torch.cat([fix(s[:, :4], 1.0), s[:, 4:5], fix(s[:, 5:8], y[:, 0, 5:8].norm(dim=1, keepdim=True)),
                      fix(s[:, 8:11], y[:, 0, 8:11].norm(dim=1, keepdim=True))], 1)


def _backward_guess(refiner, q, target, omega_ref):
    """Approximate start spins from second-order steps back in time, node to node."""
    t = torch.as_tensor(refiner.s.t, dtype=target.dtype, device=target.device)
    n, b = len(t), torch.arange(len(q), device=q.device)
    x = fit_variables(q, target[:, :3], target[:, 3:])
    mono = refiner.s.fits.monomials(x)
    om = torch.einsum("bm,nm->bn", mono, refiner.coef[..., 2])                    # spins held fixed in the orbit
    i = ((om > omega_ref[:, None]).to(torch.int8).argmax(1) - 1).clamp(0, n - 2)
    frac = (omega_ref - om[b, i]) / (om[b, i + 1] - om[b, i])
    pos = i + frac                                                                # position in units of nodes
    u = torch.cat([torch.zeros_like(q)[:, None], target], 1)

    def rate(where, u):
        lo = where.floor().long().clamp(0, n - 2)
        w = (where - lo)[:, None]
        m = refiner.s.fits.monomials(fit_variables(q, rotate_z(u[:, 1:4], u[:, 0]), rotate_z(u[:, 4:7], u[:, 0])))
        k = torch.einsum("bm,bmk->bk", m, refiner.coef[lo]) * (1 - w) \
            + torch.einsum("bm,bmk->bk", m, refiner.coef[lo + 1]) * w
        return refiner._du(k, u[:, 0])

    def time(where):
        lo = where.floor().long().clamp(0, n - 2)
        return t[lo] + (where - lo) * (t[lo + 1] - t[lo])

    while bool((pos > 0).any()):
        new = torch.where(pos > 0, (pos.ceil() - 1).clamp_min(0), pos)
        h = (time(new) - time(pos))[:, None]
        k1 = rate(pos, u)
        u, pos = u + h / 2 * (k1 + rate(new, u + h * k1)), new
    return torch.cat([rotate_z(u[:, 1:4], u[:, 0]), rotate_z(u[:, 4:7], u[:, 0])], 1)


def spins_at_start(dynamics, refiner, params, omega_ref, iterations=12, tol=1e-10):
    """Parameters (B, 7) at t = -4300 M equivalent to ``params`` given at ``omega_ref``.

    ``dynamics(params) -> (B, 230, 11)``. Raises ``RuntimeError`` if the iteration stalls.
    """
    def residual(x, q, target, omega):
        s = state_at_frequency(refiner, q[:, 0], dynamics(torch.cat([q, x], 1)), omega)
        return torch.cat([rotate_z(s[:, 5:8], s[:, 4]), rotate_z(s[:, 8:11], s[:, 4])], 1) - target

    given = params[:, :1], params[:, 1:], omega_ref
    # the solution is found without derivatives; they enter through the last line only
    q, target, omega = (v.detach() for v in given)
    f = lambda x: residual(x, q, target, omega)
    norms = [target[:, a:a + 3].norm(dim=1, keepdim=True) for a in (0, 3)]
    unit = lambda v: v / v.norm(dim=1, keepdim=True).clamp_min(1e-30)
    onto = lambda x: torch.cat([unit(x[:, :3]) * norms[0], unit(x[:, 3:]) * norms[1]], 1)

    def inverse_jacobian(x):
        J = torch.stack([torch.func.jvp(f, (x,), (e.expand_as(x).clone(),))[1]
                         for e in torch.eye(6, dtype=x.dtype, device=x.device)], -1)
        return torch.linalg.pinv(J, rtol=1e-10)                                  # singular for zero spins

    with torch.no_grad():
        x = onto(_backward_guess(refiner, q[:, 0], target, omega))
        r = f(x)
        for _ in range(iterations):
            if r.abs().max() < tol:
                break
            dx = (inverse_jacobian(x) @ r[..., None])[..., 0]
            step = torch.ones_like(r[:, :1])
            for _ in range(6):                                                   # halve steps that do not help
                new = onto(x - step * dx)
                rn = f(new)
                bad = rn.norm(dim=1, keepdim=True) > r.norm(dim=1, keepdim=True).clamp_min(tol)
                if not bad.any():
                    break
                step = torch.where(bad, step / 2, step)
            x, r = new, rn
        if r.abs().max() > 1e-6:
            raise RuntimeError(f"conversion to the start of the grid did not converge: {r.abs().max():.1e}")
        inv = inverse_jacobian(x).detach()
    return torch.cat([given[0], x - (inv @ residual(x, *given)[..., None])[..., 0]], 1)


def to_reference_frame(y, state):
    """Rotate dynamics ``y`` so that the co-orbital frame at the reference point is the inertial one."""
    c, s, zero = torch.cos(state[:, 4] / 2), torch.sin(state[:, 4] / 2), torch.zeros_like(state[:, 4])
    full = quat_mul(state[:, :4], torch.stack([c, zero, zero, s], -1))
    inv = full * torch.tensor([1.0, -1, -1, -1], dtype=y.dtype, device=y.device)
    return torch.cat([quat_mul(inv[:, None].expand(-1, y.shape[1], -1), y[..., :4]), y[..., 4:]], -1)
