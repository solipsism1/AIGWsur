"""Which form of the binary's dynamics is easiest for a network to learn?

Continues scripts/compare_representations.py within the best target found there. Every variant
predicts the orbital phase and spins; the same binaries, number of training steps and nearly
the same number of parameters are used, and NRSur7dq4's fits turn the result into modes.

    python scripts/compare_dynamics_targets.py --nrsur NRSur7dq4_v1.0.h5 --variant chain-12 --seed 0

Variants:
    phase        phase and spins at all times, from the spins at the start ("dyn" in the other script)
    omega        orbital frequency instead of phase, integrated afterwards
    clock        time and spins as functions of the orbital phase
    late-input   as "phase", but the input spins are those at t = -100 M
    chain-K      K consecutive segments; each maps the state at its start to the segment's nodes
    chain-K-cubic   the same with cubic instead of linear skip connections
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.interpolate import CubicSpline, PchipInterpolator

sys.path.append(os.getcwd())
from scripts.compare_representations import N_OUT, T_EVAL, Context, Net, compress  # noqa: E402
from scripts.train_dynamics import draw  # noqa: E402
from src.dynamics.flow_map import N_CH, FlowMap, monomials, segment_targets  # noqa: E402
from src.dynamics.nrsur_torch import fit_variables, rotate_z  # noqa: E402
from src.dynamics.rotation import rotate_modes  # noqa: E402
from src.evaluation.sky_mismatch import design_psd, sky_mismatch  # noqa: E402

SCALE = torch.tensor([1.0] + [1.25] * 6, dtype=torch.float64)
CH = np.array([1, 10, 10, 10, 3, 3, 3.0])


def schedule(opt, it, steps):
    for g in opt.param_groups:
        g["lr"] = 2e-3 * min(1, (it + 1) / 300) * 0.5 * (1 + np.cos(np.pi * it / steps)) + 1e-6


def fit_global(features, Y, w, n_train, a):
    """PCA outputs and one network, exactly as in compare_representations.py."""
    mean, V, c = compress(Y.astype("f4"), w.astype("f4"), N_OUT, n_train)
    c = torch.as_tensor(c)
    norm = c[:n_train].pow(2).sum(1).mean().sqrt()
    scale = (c[:n_train].std(0) / norm).clamp_min(1e-4) * norm
    F = features.float()
    net = Net(256, 4, N_OUT)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    for it in range(a.steps):
        schedule(opt, it, a.steps)
        i = torch.randint(0, n_train, (512,))
        loss = ((net(F[i]) * scale - c[i]) / norm).pow(2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        pred = (net(F[n_train:]) * scale if a.steps else c[n_train:]).numpy().astype("f8")
    return (pred @ V.T) / w + mean, sum(p.numel() for p in net.parameters())


def fit_chain(ctx, p, y, n_train, a, K, degree):
    late = 1 / (1 + np.exp((ctx.sur.t - 45) / 8)) + 0.02
    bounds = np.unique(np.round(np.linspace(0, 229, K + 1)).astype(int))
    width = next(w for w in range(256, 8, -4) if K * (8 * w + 2 * w * w + w * N_CH * int(max(np.diff(bounds)))) < 280_000)
    net = FlowMap(tuple(int(b) for b in bounds), width, 3, degree)
    X, Y = segment_targets(y, p[:, 0], net.bounds)
    X = X.float() * net.in_scale
    T, w = torch.zeros(K, len(p), net.w_out.shape[-1]), torch.zeros(K, 1, net.w_out.shape[-1])
    ch = np.r_[CH, 0, 0, 0]                                  # the frame is not part of this comparison
    for k, (s, e) in enumerate(zip(net.bounds[:-1], net.bounds[1:])):
        T[k, :, :net.sizes[k] * N_CH] = Y[k].flatten(1).float()
        w[k, 0, :net.sizes[k] * N_CH] = torch.as_tensor((late[s + 1:e + 1, None] * ch).ravel())
        M = monomials(X[k, :n_train].double(), degree)
        G = M.T @ M
        net.poly[k] = torch.linalg.solve(G + 1e-7 * G.diagonal().mean() * torch.eye(len(G)), M.T @ T[k, :n_train].double()).float()
        T[k] -= monomials(X[k], degree) @ net.poly[k]
    net.scale.copy_(T[:, :n_train].std(1, keepdim=True).clamp_min(1e-6))
    unit = ((net.scale * w) ** 2).sum(-1, keepdim=True)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    for it in range(a.steps):
        schedule(opt, it, a.steps)
        i = torch.randint(0, n_train, (512,))
        loss = (((net.net(X[:, i]) * net.scale - T[:, i]) * w).pow(2).sum(-1, keepdim=True) / unit).mean(1).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(p[n_train:])[..., 4:].numpy(), sum(q.numel() for q in net.parameters())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nrsur", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=12288)
    ap.add_argument("--n-eval", type=int, default=48)
    ap.add_argument("--steps", type=int, default=6000, help="0 scores the 300 exact components instead of a network")
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ctx, rng, n_train = Context(a.nrsur), np.random.default_rng(300), a.n - 512
    p = torch.as_tensor(draw(a.n, rng))
    y = torch.cat([ctx.sur.dynamics(c) for c in p.split(1024)])
    u, t = y[..., 4:].numpy(), np.asarray(ctx.sur.t)
    late = 1 / (1 + np.exp((t - 45) / 8)) + 0.02
    w_phase = (late[:, None] * CH).ravel()
    start = fit_variables(p[:, 0], p[:, 1:4], p[:, 4:7]) * SCALE
    torch.manual_seed(a.seed)
    t0 = time.time()
    if a.variant == "phase":
        v, size = fit_global(start, u.reshape(a.n, -1), w_phase, n_train, a)
        v = v.reshape(-1, 230, 7)
    elif a.variant == "late-input":
        j = int(np.argmin(abs(t + 100)))
        ph = y[:, j, 4]
        f = fit_variables(p[:, 0], rotate_z(y[:, j, 5:8], ph), rotate_z(y[:, j, 8:], ph)) * SCALE
        # phase counted from the same point, and spins seen from the frame there
        P = y[:, j:j + 1, 4].expand(-1, 230)
        z = torch.cat([(y[..., 4] - P)[..., None], rotate_z(y[..., 5:8], P), rotate_z(y[..., 8:], P)], -1)
        v, size = fit_global(f, z.reshape(a.n, -1).numpy(), w_phase, n_train, a)
        v = torch.as_tensor(v.reshape(-1, 230, 7))
        P = -v[:, :1, 0]                                     # predicted phase at the start
        Q = P.expand(-1, 230)
        v = torch.cat([(v[..., 0] + Q)[..., None], rotate_z(v[..., 1:4], -Q), rotate_z(v[..., 4:], -Q)], -1).numpy()
    elif a.variant == "omega":
        om = ctx.refiner._fits
        k = torch.cat([om(p[i:i + 1024, 0], y[i:i + 1024, :, 4:])[..., 2] for i in range(0, a.n, 1024)]).numpy()
        Y = u.copy()
        Y[..., 0] = k
        w = np.tile(CH, (230, 1)) * late[:, None]
        w[:, 0] = late * np.sqrt(np.gradient(t)) / np.maximum(k[:n_train].std(0), 1e-2 * k[:n_train].std(0).max()) * u[:n_train, -1, 0].std() / np.sqrt(t[-1] - t[0])
        v, size = fit_global(start, Y.reshape(a.n, -1), w.ravel(), n_train, a)
        v = v.reshape(-1, 230, 7)
        v[..., 0] = CubicSpline(t, v[..., 0], axis=1).antiderivative()(t).reshape(len(v), 230)
    elif a.variant == "clock":
        # a clock must keep running: after t = 45 M, in the late ringdown, continue at the last rate
        j = int(np.searchsorted(t, 45))
        u = u.copy()
        u[:, j + 1:, 0] = u[:, j:j + 1, 0] + (u[:, j, 0] - u[:, j - 1, 0])[:, None] / (t[j] - t[j - 1]) * (t[j + 1:] - t[j])
        assert (np.diff(u[..., 0], axis=1) > 0).all()
        ref = int(np.argmin(abs(t)))                          # phase normalized by its value at t = 0
        grid = u[:n_train, :, 0].mean(0) / u[:n_train, ref, 0].mean()
        Y, tot = np.empty_like(u), u[:, ref, 0]
        end = u[:, -1, 0] / tot
        for i in range(a.n):
            s = u[i, :, 0] / tot[i]
            g = np.minimum(grid, end[i])
            Y[i, :, 0] = PchipInterpolator(s, t)(g)
            Y[i, :, 1:] = CubicSpline(s, u[i, :, 1:])(g)
        rate = np.gradient(u[:n_train, :, 0].mean(0), t)
        w = np.tile(CH, (230, 1)) * late[:, None]
        w[:, 0] = late * rate                                 # a time error counts as the phase it costs
        Y = np.c_[Y.reshape(a.n, -1), tot]
        v, size = fit_global(start, Y, np.r_[w.ravel(), 15.0], n_train, a)
        tot, Y = v[:, -1], v[:, :-1].reshape(-1, 230, 7)
        v = np.empty_like(Y)
        for i in range(len(Y)):
            m = np.maximum.accumulate(Y[i, :, 0] + 1e-9 * np.arange(230))
            keep = np.r_[True, np.diff(m) > 1e-6]
            s = CubicSpline(m[keep], grid[keep] * tot[i])(t)
            v[i, :, 0] = s
            v[i, :, 1:] = CubicSpline(grid, Y[i, :, 1:])(np.clip(s / tot[i], 0, grid[-1]))
    elif a.variant.startswith("chain-"):
        parts = a.variant.split("-")
        v, size = fit_chain(ctx, p, y, n_train, a, int(parts[1]), 3 if len(parts) > 2 else 1)
    else:
        raise SystemExit("unknown variant")
    seconds = time.time() - t0

    idx, psd = np.arange(a.n - a.n_eval, a.n), design_psd()
    q, v = p[idx], torch.as_tensor(np.asarray(v[-a.n_eval:], dtype="f8"))

    def modes(u_):
        u_ = ctx.refiner._norm_u(u_, q[:, 1:4].norm(dim=-1)[:, None, None], q[:, 4:].norm(dim=-1)[:, None, None])
        z = torch.cat([ctx.refiner.frame(q, u_, 3), u_], -1)
        h = rotate_modes(ctx.sur.coorbital_modes(q[:, 0], z), *ctx.frame_and_phase(z)).numpy()
        return CubicSpline(ctx.t, h, axis=-1)(T_EVAL)

    with torch.no_grad():
        ref_h, h = modes(y[idx][..., 4:]), modes(v)
    err = np.abs(v[..., 0].numpy() - u[idx][..., 0])[:, t < 50].max(1)
    torch.set_num_threads(1)
    with ThreadPoolExecutor(a.threads) as ex:
        m = np.array(list(ex.map(lambda ab: sky_mismatch(*ab, T_EVAL, (60.0, 120.0), psd, n_sky=9).mean(-1), zip(ref_h, h))))
    print(f"{a.variant:16s} seed {a.seed}  {size} parameters  {seconds:4.0f} s  60 Msun: median {np.median(m[:, 0]):.1e}  "
          f"95% {np.percentile(m[:, 0], 95):.1e}   largest phase error, median {np.median(err):.1e} rad", flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        np.savez(os.path.join(a.out, f"{a.variant}_{a.seed}.npz"), mismatch=m, phase_error=err, parameters=size)


if __name__ == "__main__":
    main()
