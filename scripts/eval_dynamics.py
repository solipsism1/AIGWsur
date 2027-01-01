"""Sky-averaged mismatch of the dynamics surrogate against NRSur7dq4.

    python scripts/eval_dynamics.py --model runs/dynamics_v1/model.pt --nrsur NRSur7dq4_v1.0.h5 \
        --n 1000 --refinements 0 1 2 --workers 4 --out runs/dynamics_v1/eval.npz
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import get_context

import numpy as np

sys.path.append(os.getcwd())

MASSES = (60.0, 120.0, 300.0)
BENCHMARK = {"median": (7.96e-5, 1.31e-4, 1.68e-4), "95%": (3.21e-4, 5.27e-4, 7.32e-4),
             "99%": (6.17e-4, 1.05e-3, 1.57e-3)}                      # arXiv:2607.24960, Table IV


def test_points(n, seed):
    """Sampling of arXiv:2607.24960: uniform cube in each spin, clipped to |chi| = 0.8."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(-0.8, 0.8, (n, 2, 3))
    r = np.linalg.norm(s, axis=-1, keepdims=True)
    return np.c_[rng.uniform(1, 4, n), np.where(r > 0.8, s * 0.8 / r, s).reshape(n, 6)]


def work(job):
    import torch
    from src.dynamics.surrogate import DynamicsSurrogate, resample
    from src.evaluation.sky_mismatch import design_psd, sky_mismatch
    model, nrsur, params, refinements = job
    torch.set_num_threads(1)
    sur = DynamicsSurrogate.load(model, nrsur)
    psd, t = design_psd(), np.arange(-4000, 100, 0.5)
    p = torch.as_tensor(params)
    with torch.no_grad():
        ref = resample(sur.t, sur.reference_modes(p), t)
        pred = [resample(sur.t, sur.modes(p, k), t) for k in refinements]
    # outside no_grad: the metric maximizes over time and phase with automatic derivatives
    out = [[sky_mismatch(x, y, t, MASSES, psd) for x, y in zip(ref, h)] for h in pred]
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--nrsur", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--refinements", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    p = test_points(a.n, a.seed)
    jobs = [(a.model, a.nrsur, c, a.refinements) for c in np.array_split(p, max(1, a.n // 16))]
    with get_context("spawn").Pool(a.workers) as pool:
        mm = np.concatenate(pool.map(work, jobs, chunksize=1), axis=1)            # (K, n, mass, sky)
    avg = mm.mean(-1)
    if a.out:
        np.savez_compressed(a.out, params=p, refinements=a.refinements, masses=MASSES,
                            sky_average=avg, worst_sky=mm.max(-1))
    print(f"{a.n} waveforms; columns are total mass {MASSES} Msun")
    for stat, val in BENCHMARK.items():
        print(f"  arXiv:2607.24960 {stat:6s}", " ".join(f"{v:.2e}" for v in val))
    for k, m in zip(a.refinements, avg):
        for stat, val in (("median", np.median(m, 0)), ("95%", np.percentile(m, 95, 0)),
                          ("99%", np.percentile(m, 99, 0)), ("max", m.max(0))):
            print(f"  {k} refinements     {stat:6s}", " ".join(f"{v:.2e}" for v in val))


if __name__ == "__main__":
    main()
