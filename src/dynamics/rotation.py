"""Rotation of spin-weighted modes by unit quaternions, batched and differentiable."""

from __future__ import annotations

from functools import lru_cache
from math import comb, factorial

import numpy as np
import torch

from src.dynamics.nrsur_torch import quat_mul


@lru_cache(maxsize=None)
def _wigner_polynomials(l):
    """Coefficients (2l+1, 2l+1, l+1) in powers of v = |Rb|^2 of the real factor of each D^l_ab.

    D^l_ab = [Ra]^(a+b) [Rb]^(b-a) P_ab(v), where [z]^k means conj(z)^-k for negative k, for a unit
    quaternion with Cayley-Klein parameters Ra, Rb (|Ra|^2 = 1 - v; arXiv:1302.2919).
    """
    out = np.zeros((2 * l + 1, 2 * l + 1, l + 1))
    for a in range(-l, l + 1):
        for b in range(-l, l + 1):
            pref = (factorial(l + b) * factorial(l - b) / (factorial(l + a) * factorial(l - a))) ** 0.5
            for r in range(max(0, a - b), min(l + a, l - b) + 1):
                c = (-1) ** r * pref * comb(l + a, r) * comb(l - a, l - r - b)
                i, j = min(l + a - r, l - r - b), min(r - a + b, r)              # powers of |Ra|^2 and |Rb|^2
                for k in range(i + 1):
                    out[a + l, b + l, j + k] += c * (-1) ** k * comb(i, k)
    return out


def rotate_modes(h: torch.Tensor, quat: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """Co-orbital modes (B, 21, N) -> inertial modes.

    ``quat`` (B, N, 4) is the coprecessing frame (unit quaternions) and ``phase`` (B, N) the orbital phase.
    """
    zero = torch.zeros_like(phase)
    full = quat_mul(quat, torch.stack([torch.cos(phase / 2), zero, zero, torch.sin(phase / 2)], -1))
    # inverse rotation, Cayley-Klein parameters
    ra = torch.complex(full[..., 0], -full[..., 3])
    rb = torch.complex(full[..., 2], -full[..., 1])

    def powers(z):
        """[z]^k for k = -8 ... 8, along axis 1."""
        up = [torch.ones_like(z), z]
        for _ in range(7):
            up.append(up[-1] * z)
        return torch.stack([u.conj() for u in up[:0:-1]] + up, 1)

    A, C = powers(ra), powers(rb)
    v = full[..., 1] ** 2 + full[..., 2] ** 2
    V = torch.stack([v ** k for k in range(5)], 1)
    out, i = [], 0
    for l in range(2, 5):
        n = 2 * l + 1
        block = h[:, i:i + n]
        P = torch.as_tensor(_wigner_polynomials(l), dtype=v.dtype, device=v.device)
        for a in range(-l, l + 1):
            real = torch.einsum("bk,wkn->wbn", P[a + l], V[:, :l + 1])           # b runs over -l ... l
            D = A[:, 8 + a - l:8 + a + l + 1] * C[:, 8 - a - l:8 - a + l + 1]
            out.append((D * (real * block)).sum(1))
        i += n
    return torch.stack(out, 1)
