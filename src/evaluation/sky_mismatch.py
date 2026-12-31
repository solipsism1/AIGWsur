"""Sky-averaged, noise-weighted mismatch between two sets of inertial modes.

Follows the convention of the NR-surrogate literature (arXiv:1705.07089 App. D,
arXiv:1905.09300) as used for the neural NRSur7dq4 surrogate of arXiv:2607.24960:
27 directions on the source sphere, both polarizations, minimized over time shift,
polarization angle and orbital phase; Planck roll-on over the first 500 M; the band
runs from the (2,2) frequency at the end of the roll-on to twice the (2,2) frequency
at peak amplitude (m = 4).
"""

from __future__ import annotations

import numpy as np
import torch

from src.physics.swsh import SWSHProjector

MTSUN = 4.925490947641267e-06
MODES = [(l, m) for l in range(2, 5) for m in range(-l, l + 1)]


def sky_points(n: int = 27):
    """Near-uniform (Fibonacci) directions on the sphere."""
    k = np.arange(n) + 0.5
    return np.arccos(1 - 2 * k / n), np.mod(np.pi * (1 + 5 ** 0.5) * k, 2 * np.pi)


def design_psd(name: str = "aLIGOLateHighSensitivityP1200087"):
    """Interpolant of a LALSimulation design PSD, infinite below 9 Hz.

    The tabulated curves start at 9 Hz; LAL extrapolates below that to unphysically
    small values, which would otherwise dominate the integral at high total mass.
    """
    import lal
    import lalsimulation as ls
    n, df = 32769, 0.125
    s = lal.CreateREAL8FrequencySeries("", 0, 0, df, lal.DimensionlessUnit, n)
    getattr(ls, "SimNoisePSD" + name)(s, 5.0)
    f, p = np.arange(n) * df, s.data.data.copy()
    ok = np.isfinite(p) & (p > 0) & (f >= 9.0)
    lf, lp = np.log(f[ok]), np.log(p[ok])
    return lambda x: np.exp(np.interp(np.log(np.maximum(x, 1e-9)), lf, lp, left=np.inf, right=np.inf))


def _planck_on(x):
    x = np.clip(x, 0, 1)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        w = 1 / (1 + np.exp(1 / x - 1 / (1 - x)))
    return np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, w))


def sky_mismatch(ref, sur, t, masses=(60.0, 120.0, 300.0), psd=None, t_start=None,
                 roll_on=500.0, roll_off=20.0, n_sky=27, newton=6):
    """``ref``, ``sur``: complex (21, N) modes in ``MODES`` order on the uniform grid ``t`` (in M).

    Returns an array (len(masses), n_sky).
    """
    psd = psd or design_psd()
    t = np.asarray(t)
    dt = t[1] - t[0]
    t0 = t[0] if t_start is None else max(t_start, t[0])
    win = _planck_on((t - t0) / roll_on) * _planck_on((t[-1] - t) / roll_off)
    ref, sur = np.asarray(ref), np.asarray(sur)
    # (2,2) angular frequency from the l=2 modes, insensitive to the frame
    amp = np.sqrt((np.abs(ref[:5]) ** 2).sum(0))
    om = np.sqrt((np.abs(np.gradient(ref[:5], dt, axis=1)) ** 2).sum(0)) / np.maximum(amp, 1e-300)
    ipk = int(np.argmax(np.sqrt((np.abs(ref) ** 2).sum(0))))
    fmin = om[np.searchsorted(t, t0 + roll_on)] / (2 * np.pi)
    fmax = 2 * om[ipk] / (2 * np.pi)
    n = 2 ** int(np.ceil(np.log2(2 * len(t))))
    f = np.fft.fftfreq(n, dt)
    band = np.flatnonzero((np.abs(f) >= fmin) & (np.abs(f) <= fmax))
    A = torch.as_tensor(np.fft.fft(sur * win, n, axis=1)[:, band])
    R = torch.as_tensor(np.fft.fft(ref * win, n, axis=1)[:, band])
    w2 = torch.as_tensor(2 * np.pi * f[band])
    th, ph = sky_points(n_sky)
    Y = SWSHProjector(MODES)(torch.as_tensor(th), torch.as_tensor(ph))  # (S, 21)
    ms = torch.tensor([m for _, m in MODES])
    mvals = torch.arange(-4, 5)
    sel = (ms[None] == mvals[:, None]).to(Y.dtype)                                    # (9, 21)
    Am = torch.einsum("sk,mk,kf->smf", Y, sel, A)
    Rd = Y @ R
    lag = torch.arange(-40, 41) * 1.0
    dphi = torch.arange(0, 48) * (2 * np.pi / 48)
    out = np.zeros((len(masses), n_sky))
    for i, M in enumerate(masses):
        S = psd(np.abs(f[band]) / (M * MTSUN))
        W = torch.as_tensor(np.where(np.isfinite(S), S.min() / S, 0.0))
        X = Am * (Rd.conj() * W)[:, None]                                             # (S, 9, F)
        nr = (Rd.abs() ** 2 * W).sum(-1)
        # coarse search over time shift and orbital phase
        C = X @ torch.exp(1j * w2[:, None] * lag[None])                               # (S, 9, L)
        P = torch.exp(-1j * mvals[None] * dphi[:, None]).to(C.dtype)
        # the norm of the rotated surrogate also depends on the phase offset
        G = torch.einsum("smf,snf->smn", Am * W, Am.conj())
        na = torch.einsum("pm,smn,pn->sp", P, G, P.conj()).real
        O = torch.einsum("pm,sml->spl", P, C).abs() ** 2 / (na * nr[:, None])[..., None]
        k = O.flatten(1).argmax(1)
        z = torch.stack([lag[k % len(lag)], dphi[k // len(lag)]], -1).double().requires_grad_(True)
        mv = mvals.double()

        def neg(z):
            c = (X * torch.exp(1j * w2 * z[:, 0:1])[:, None]).sum(-1)
            p = torch.exp(-1j * mv * z[:, 1:2])
            a2 = (p * c).sum(-1).abs() ** 2
            nn = torch.einsum("sm,smn,sn->s", p, G, p.conj()).real
            return 1 - torch.sqrt(a2 / (nn * nr))

        best = neg(z).detach()
        for _ in range(newton):
            v = neg(z)
            g = torch.autograd.grad(v.sum(), z, create_graph=True)[0]
            H = torch.stack([torch.autograd.grad(g[:, j].sum(), z, retain_graph=True)[0]
                             for j in range(2)], 1)
            step = torch.linalg.solve(H + 1e-14 * torch.eye(2), g.detach())
            z = (z - step).detach().requires_grad_(True)
            best = torch.minimum(best, torch.nan_to_num(neg(z).detach(), nan=1.0))
        out[i] = best.numpy()
    return out
