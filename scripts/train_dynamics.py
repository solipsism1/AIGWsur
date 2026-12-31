"""Train the dynamics network on trajectories generated from NRSur7dq4.

    # 1. make training data (repeat with other --seed values, in parallel if you like)
    python scripts/train_dynamics.py data --nrsur NRSur7dq4_v1.0.h5 --out data/dyn --seed 0 --n 409600
    # 2. train
    python scripts/train_dynamics.py train --data data/dyn --out runs/dynamics_v1/model.pt --minutes 60
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

sys.path.append(os.getcwd())

from src.dynamics.nrsur_torch import NRSur7dq4Torch
from src.dynamics.surrogate import DynamicsNet

N_COMP = 200


def draw(n, rng):
    """Half as in arXiv:2607.24960 (uniform cube, clipped to |chi|=0.8), half isotropic."""
    q = rng.uniform(1, 4, n)
    cube = rng.uniform(-0.8, 0.8, (n, 2, 3))
    r = np.linalg.norm(cube, axis=-1, keepdims=True)
    cube = np.where(r > 0.8, cube * 0.8 / r, cube)
    iso = rng.normal(size=(n, 2, 3))
    iso *= 0.8 * rng.uniform(size=(n, 2, 1)) / np.linalg.norm(iso, axis=-1, keepdims=True)
    return np.c_[q, np.where(rng.uniform(size=(n, 1, 1)) < 0.5, cube, iso).reshape(n, 6)]


def fit_basis(sur, n=20480):
    """Joint principal components of phase and spins, weighted by their effect on the signal."""
    rng = np.random.default_rng(123)
    u = torch.cat([sur.dynamics(torch.as_tensor(draw(1024, rng), device=sur.device))[..., 4:]
                   for _ in range(n // 1024)]).cpu().numpy()
    late = 1 / (1 + np.exp((sur.t - 45) / 8)) + 0.02                 # the late ringdown matters little
    channel = np.array([1, 10, 10, 10, 3, 3, 3.0])                   # 1 rad of phase ~ 0.1 of primary spin
    w = (late[:, None] * channel).ravel() / np.sqrt(len(sur.t))
    z = u.reshape(len(u), -1) * w
    mean = z.mean(0)
    _, v = np.linalg.eigh((z - mean).T @ (z - mean))
    return dict(mean=mean, components=v[:, ::-1][:, :N_COMP].copy(), weights=w)


def make_data(a):
    os.makedirs(a.out, exist_ok=True)
    sur = NRSur7dq4Torch(a.nrsur, device=a.device)
    path = os.path.join(a.out, "basis.npz")
    if not os.path.exists(path):
        np.savez(path, **fit_basis(sur))
    b = np.load(path)
    mean, comp, w = b["mean"], b["components"], b["weights"]
    rng = np.random.default_rng(5000 + a.seed)
    X, C = [], []
    for _ in range(0, a.n, 1024):
        x = draw(1024, rng)
        u = sur.dynamics(torch.as_tensor(x, device=a.device))[..., 4:].cpu().numpy().reshape(1024, -1)
        X.append(x.astype("f4"))
        C.append(((u * w - mean) @ comp).astype("f4"))
    np.savez(os.path.join(a.out, f"part_{a.seed:03d}.npz"), x=np.concatenate(X), c=np.concatenate(C))


def train(a):
    torch.manual_seed(0)
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(a.data, "part_*.npz")))]
    x = torch.as_tensor(np.concatenate([p["x"] for p in parts])).to(a.device)
    c = torch.as_tensor(np.concatenate([p["c"] for p in parts])).to(a.device)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(1)).to(a.device)
    va, tr = perm[:16384], perm[16384:]
    net = DynamicsNet(a.width, a.depth, c.shape[1]).to(a.device)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=a.device, weights_only=True)["state_dict"])
    std = c[tr].std(0)
    net.out_scale.copy_(std.clamp_min(1e-3 * std.max()))
    unit = c[tr].pow(2).sum(1).mean()
    ema = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-6)
    t0, last, step, total = time.time(), 0.0, 0, 60 * a.minutes

    def val():
        with torch.no_grad():
            e = (net(x[va]) - c[va]).pow(2).sum(1) / unit
        return e.mean().item(), e.median().item()

    while (el := time.time() - t0) < total:
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 500) * 0.5 * (1 + np.cos(np.pi * el / total)) + 1e-6
        i = tr[torch.randint(0, len(tr), (a.batch,), device=a.device)]
        loss = (net(x[i]) - c[i]).pow(2).sum(1).mean() / unit
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            for e, p in zip(ema, net.parameters()):
                e.lerp_(p, 1.0 if step < 1000 else 0.002)
        if el - last > 60:
            last = el
            print(f"{el:6.0f} s  step {step}  train {loss.item():.2e}  val mean/median %.2e %.2e" % val(), flush=True)
    with torch.no_grad():
        for e, p in zip(ema, net.parameters()):
            p.copy_(e)
    print(f"done: {step} steps, val mean/median %.2e %.2e" % val())
    b = np.load(os.path.join(a.data, "basis.npz"))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"config": net.config, "state_dict": net.cpu().state_dict(),
                **{k: torch.as_tensor(b[k].astype("f4")) for k in ("mean", "components", "weights")}}, a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--nrsur", required=True); d.add_argument("--seed", type=int, default=0)
    d.add_argument("--n", type=int, default=409600)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--minutes", type=float, default=60)
    t.add_argument("--width", type=int, default=768); t.add_argument("--depth", type=int, default=5)
    t.add_argument("--batch", type=int, default=1024); t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--init", default=None)
    for p in (d, t):
        p.add_argument("--out", required=True)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    make_data(a) if a.cmd == "data" else train(a)
