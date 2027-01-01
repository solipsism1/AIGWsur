"""Compare automatic derivatives of the surrogate's modes with finite differences of NRSur7dq4.

    python scripts/check_dynamics_gradients.py --model runs/standalone_v1/model.pt --nrsur NRSur7dq4_v1.0.h5

For every intrinsic parameter it prints the relative difference between d h_lm / d parameter
from forward-mode differentiation of the surrogate and a central difference of NRSur7dq4
itself (the exact model), and checks one reverse-mode gradient against the forward one.
For a checkpoint of the motion networks alone, the modes come from NRSur7dq4's fits, with 0, 1 and 2
refinements by its rate equations.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.append(os.getcwd())
from src.dynamics.nrsur_torch import NRSur7dq4Torch  # noqa: E402
from src.dynamics.standalone import NeuralSurrogate, is_standalone  # noqa: E402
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
exact_model = NRSur7dq4Torch(a.nrsur)
reference = lambda x: exact_model.inertial_modes(x[:, 0], exact_model.dynamics(x))
if is_standalone(a.model):
    versions = {"standalone network": NeuralSurrogate.load(a.model).modes}
else:
    sur = DynamicsSurrogate.load(a.model, a.nrsur)
    versions = {f"{k} refinements": lambda x, k=k: sur.modes(x, k) for k in (0, 1, 2)}
norm = lambda x: x.abs().pow(2).sum((1, 2)).sqrt()

print("relative derivative error, median / worst of", a.n, "binaries")
with torch.no_grad():
    exact = [(reference(p + d) - reference(p - d)) / (2 * a.step)
             for d in torch.eye(7, dtype=p.dtype)[:, None] * a.step]
for name, modes in versions.items():
    row = []
    for j, ref in enumerate(exact):
        v = torch.zeros_like(p)
        v[:, j] = 1
        _, jvp = torch.func.jvp(modes, (p,), (v,))
        row.append((norm(jvp - ref) / norm(ref)).detach())
    print(f"  {name} ", "  ".join(f"{n}: {r.median():.1e}/{r.max():.1e}" for n, r in
          zip(("q", "x1", "y1", "z1", "x2", "y2", "z2"), row)), flush=True)

x = p[:2].clone().requires_grad_(True)
weight = torch.randn(21, 2000, dtype=torch.complex128, generator=torch.Generator().manual_seed(0))
(modes(x) * weight).real.sum().backward()
fwd = [(torch.func.jvp(modes, (p[:2],), (e.expand(2, 7).clone(),))[1] * weight).real.sum((1, 2))
       for e in torch.eye(7, dtype=p.dtype)]
print("reverse vs forward mode, worst relative difference:",
      f"{((torch.stack(fwd, 1) - x.grad).abs().max() / x.grad.abs().max()).item():.1e}")
