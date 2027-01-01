"""Compare automatic derivatives of the refined modes with finite differences of NRSur7dq4.

    python scripts/check_dynamics_gradients.py --model runs/flow_map_v1/model.pt --nrsur NRSur7dq4_v1.0.h5

For every intrinsic parameter it prints the relative difference between d h_lm / d parameter
from forward-mode differentiation of the surrogate and a central difference of NRSur7dq4
itself (the exact model), and checks one reverse-mode gradient against the forward one.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.append(os.getcwd())
from src.dynamics.surrogate import DynamicsSurrogate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--nrsur", required=True)
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--step", type=float, default=1e-5)
a = ap.parse_args()

rng = np.random.default_rng(a.seed)
s = rng.normal(size=(a.n, 2, 3))
s *= rng.uniform(0.1, 0.75, (a.n, 2, 1)) / np.linalg.norm(s, axis=-1, keepdims=True)
p = torch.as_tensor(np.c_[rng.uniform(1.1, 3.9, a.n), s.reshape(a.n, 6)])
sur = DynamicsSurrogate.load(a.model, a.nrsur)
norm = lambda x: x.abs().pow(2).sum((1, 2)).sqrt()

print("relative derivative error, median / worst of", a.n, "binaries")
with torch.no_grad():
    exact = [(sur.reference_modes(p + d) - sur.reference_modes(p - d)) / (2 * a.step)
             for d in torch.eye(7, dtype=p.dtype)[:, None] * a.step]
for k in (0, 1, 2):
    row = []
    for j, ref in enumerate(exact):
        v = torch.zeros_like(p)
        v[:, j] = 1
        _, jvp = torch.func.jvp(lambda x: sur.modes(x, k), (p,), (v,))
        row.append((norm(jvp - ref) / norm(ref)).detach())
    print(f"  {k} refinements ", "  ".join(f"{n}: {r.median():.1e}/{r.max():.1e}" for n, r in
          zip(("q", "x1", "y1", "z1", "x2", "y2", "z2"), row)), flush=True)

x = p[:2].clone().requires_grad_(True)
weight = torch.randn(21, 2000, dtype=torch.complex128, generator=torch.Generator().manual_seed(0))
(sur.modes(x, 1) * weight).real.sum().backward()
fwd = [(torch.func.jvp(lambda z: sur.modes(z, 1), (p[:2],), (e.expand(2, 7).clone(),))[1] * weight).real.sum((1, 2))
       for e in torch.eye(7, dtype=p.dtype)]
print("reverse vs forward mode, worst relative difference:",
      f"{((torch.stack(fwd, 1) - x.grad).abs().max() / x.grad.abs().max()).item():.1e}")
