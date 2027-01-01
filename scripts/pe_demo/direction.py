"""Strain in one direction from co-orbital modes, without forming the inertial modes.

The harmonics are themselves a row of the rotation matrix, so
    sum_m Y_lm(iota, phi) D^l_{m,m'}(Q) = sqrt((2l+1) / 4 pi) D^l_{2,m'}(S Q),
with S the rotation to the viewing direction. One composite rotation per time replaces the
rotation of all modes, which is the slowest step of a likelihood call.
"""
from __future__ import annotations
from math import comb, factorial, pi
import torch

from src.dynamics.nrsur_torch import MODES, quat_mul


def _terms(l, a, b):
    """Terms (r, c) of D^l_ab = sum_r c Ra^(l+a-r) Ra*^(l-r-b) Rb^(r-a+b) Rb*^r (arXiv:1302.2919)."""
    pref = (factorial(l + b) * factorial(l - b) / (factorial(l + a) * factorial(l - a))) ** 0.5
    for r in range(max(0, a - b), min(l + a, l - b) + 1):
        yield r, (-1) ** r * pref * comb(l + a, r) * comb(l - a, l - r - b)


def strain(h, quat, phase, iota, phi):
    """h_+ - i h_x (B, N) at (iota, phi) from co-orbital modes ``h`` (B, 21, N) and the frame."""
    zero, z = torch.zeros_like(phase), torch.zeros_like(iota)
    c, s = torch.cos, torch.sin
    look = quat_mul(torch.stack([c(iota / 2), z, -s(iota / 2), z], -1), torch.stack([c(phi / 2), z, z, -s(phi / 2)], -1))
    full = quat_mul(quat, torch.stack([c(phase / 2), zero, zero, s(phase / 2)], -1))
    full = quat_mul(look[:, None].expand_as(full), full)
    ra, rb = torch.complex(full[..., 0], -full[..., 3]), torch.complex(full[..., 2], -full[..., 1])

    def powers(x):
        out = [None, x]
        for _ in range(7):
            out.append(out[-1] * x)
        return out
    P, out = [powers(x) for x in (ra, ra.conj(), rb, rb.conj())], 0
    for i, (l, m) in enumerate(MODES):
        row = 0
        for r, coef in _terms(l, 2, m):
            t = None
            for p, k in zip(P, (l + 2 - r, l - r - m, r - 2 + m, r)):
                if k:
                    t = p[k] if t is None else t * p[k]
            row = row + coef * t
        out = out + ((2 * l + 1) / (4 * pi)) ** 0.5 * row * h[:, i]
    return out
