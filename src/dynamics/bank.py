"""A bank of small networks, one per time segment or time node, evaluated together.

Each network has a polynomial skip connection: a least-squares polynomial of its seven
inputs (mass ratio and the two spins) plus a multilayer perceptron for the remainder.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations_with_replacement

import torch
import torch.nn as nn

from src.dynamics.nrsur_torch import fit_variables


@lru_cache(maxsize=None)
def _products(n, degree):
    """For each degree above one: which monomial of the degree below, and which variable, to multiply."""
    last, table = list(range(n)), []
    for _ in range(degree - 1):
        pairs = [(i, j) for i, v in enumerate(last) for j in range(v, n)]
        table.append(tuple(torch.tensor(c) for c in zip(*pairs)))
        last = [j for _, j in pairs]
    return table


def monomials(x, degree):
    """All products of the columns of ``x`` up to ``degree``."""
    cols = [torch.ones_like(x[..., :1]), x]
    for i, j in _products(x.shape[-1], degree):
        cols.append(cols[-1][..., i.to(x.device)] * x[..., j.to(x.device)])
    return torch.cat(cols, -1)


def n_monomials(degree, n=7):
    return sum(len(list(combinations_with_replacement(range(n), k))) for k in range(degree + 1))


class Bank(nn.Module):
    """``K`` networks with seven inputs and ``n_out`` outputs each; the leading axis is the network."""

    def __init__(self, K, n_out, width, depth, degree):
        super().__init__()
        self.degree = degree
        w0 = lambda *s: nn.Parameter(torch.randn(*s) / s[-2] ** 0.5)
        self.w_in, self.b_in = w0(K, 7, width), nn.Parameter(torch.randn(K, 1, width) * 0.5)
        self.w = nn.ParameterList([w0(K, width, width) for _ in range(depth - 1)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(K, 1, width)) for _ in range(depth - 1)])
        self.w_out = nn.Parameter(torch.zeros(K, width, n_out))
        self.register_buffer("poly", torch.zeros(K, n_monomials(degree), n_out))
        self.register_buffer("scale", torch.ones(K, 1, n_out))
        self.register_buffer("in_scale", torch.tensor([1.0] + [1.25] * 6))

    def features(self, q, chiA, chiB):
        return fit_variables(q, chiA, chiB).to(self.in_scale.dtype) * self.in_scale

    def net(self, x, k=slice(None)):
        """``x`` (K, B, 7) -> remainder (K, B, n_out) in units of ``scale``."""
        z = torch.baddbmm(self.b_in[k], x, self.w_in[k])
        z = nn.functional.silu(z)
        for w, b in zip(self.w, self.b):
            z = z + nn.functional.silu(torch.baddbmm(b[k], z, w[k]))
        return torch.bmm(z, self.w_out[k])

    def polynomial(self, x):
        """The polynomial part, (K, B, 7) -> (K, B, n_out)."""
        return torch.bmm(monomials(x, self.degree), self.poly)
