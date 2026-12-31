"""Rotation of spin-weighted modes by unit quaternions, batched and differentiable."""

from __future__ import annotations

from math import comb, factorial

import torch

from src.dynamics.nrsur_torch import quat_mul


def _wigner_terms(l, a, b):
    """Terms (r, c) of D^l_ab = sum_r c Ra^(l+a-r) Ra*^(l-r-b) Rb^(r-a+b) Rb*^r (arXiv:1302.2919)."""
    pref = (factorial(l + b) * factorial(l - b) / (factorial(l + a) * factorial(l - a))) ** 0.5
    for r in range(max(0, a - b), min(l + a, l - b) + 1):
        yield r, (-1) ** r * pref * comb(l + a, r) * comb(l - a, l - r - b)


def rotate_modes(h: torch.Tensor, quat: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """Co-orbital modes (B, 21, N) -> inertial modes.

    ``quat`` (B, N, 4) is the coprecessing frame and ``phase`` (B, N) the orbital phase.
    """
    zero = torch.zeros_like(phase)
    full = quat_mul(quat, torch.stack([torch.cos(phase / 2), zero, zero, torch.sin(phase / 2)], -1))
    # inverse rotation, Cayley-Klein parameters
    ra = torch.complex(full[..., 0], -full[..., 3])
    rb = torch.complex(full[..., 2], -full[..., 1])
    pw = lambda z: [torch.ones_like(z)] + [z ** k for k in range(1, 9)]
    A, Ac, Bp, Bc = pw(ra), pw(ra.conj()), pw(rb), pw(rb.conj())
    out, i = [], 0
    for l in range(2, 5):
        block = h[:, i:i + 2 * l + 1]
        for m in range(-l, l + 1):
            tot = 0
            for mp in range(-l, l + 1):
                D = 0
                for r, c in _wigner_terms(l, m, mp):
                    D = D + c * A[l + m - r] * Ac[l - r - mp] * Bp[r - m + mp] * Bc[r]
                tot = tot + D * block[:, mp + l]
            out.append(tot)
        i += 2 * l + 1
    return torch.stack(out, 1)
