"""Train the flow-map network of NRSur7dq4's dynamics (src/dynamics/flow_map.py).

    python scripts/train_flow_map.py data  --nrsur NRSur7dq4_v1.0.h5 --out data/flow --seed 0 --n 122880
    python scripts/train_flow_map.py train --nrsur NRSur7dq4_v1.0.h5 --data data/flow --out runs/motion.pt --minutes 40

Run ``data`` with several seeds (in parallel if you like). On a GPU, ``train --stream`` needs no
``data`` step: it makes new binaries all the time. Training has two stages: first every
segment alone, on exact start states, then the whole chain end to end.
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
from src.dynamics.flow_map import DEFAULT_BOUNDS, N_CH, FlowMap, conj, monomials, segment_targets  # noqa: E402
from src.dynamics.nrsur_torch import NRSur7dq4Torch, quat_mul  # noqa: E402

CHANNEL_WEIGHT = [1, 10, 10, 10, 3, 3, 3, 2, 2, 2.0]     # 1 rad of phase ~ 0.1 of primary spin


def draw(n, rng):
    """Half as in arXiv:2607.24960 (uniform cube, clipped to |chi|=0.8), half isotropic."""
    q = rng.uniform(1, 4, n)
    cube = rng.uniform(-0.8, 0.8, (n, 2, 3))
    r = np.linalg.norm(cube, axis=-1, keepdims=True)
    cube = np.where(r > 0.8, cube * 0.8 / r, cube)
    iso = rng.normal(size=(n, 2, 3))
    iso *= 0.8 * rng.uniform(size=(n, 2, 1)) / np.linalg.norm(iso, axis=-1, keepdims=True)
    return np.c_[q, np.where(rng.uniform(size=(n, 1, 1)) < 0.5, cube, iso).reshape(n, 6)]


def make_data(a):
    os.makedirs(a.out, exist_ok=True)
    sur, rng = NRSur7dq4Torch(a.nrsur, device=a.device), np.random.default_rng(70000 + a.seed)
    X, Y = [], []
    for _ in range(0, a.n, 1024):
        x = draw(1024, rng)
        X.append(x.astype("f4"))
        Y.append(sur.dynamics(torch.as_tensor(x, device=a.device)).cpu().numpy().astype("f4"))
    np.save(os.path.join(a.out, f"x_{a.seed}.npy"), np.concatenate(X))
    np.save(os.path.join(a.out, f"y_{a.seed}.npy"), np.concatenate(Y))


class Pool:
    """Training examples of every segment, kept in memory: X (K, N, 7), Y (K, N, n_out)."""

    def __init__(self, net, n, device):
        K = len(net.sizes)
        self.net, self.n, self.subtract = net, 0, False
        self.X = torch.empty(K, n, 7, device=device)
        self.Y = torch.zeros(K, n, net.w_out.shape[-1], device=device)
        self.params = torch.empty(n, 7, device=device)

    def put(self, at, x, y):
        X, Y = segment_targets(y.double(), x[:, 0].double(), self.net.bounds)
        s = slice(at, at + len(x))
        self.params[s], self.X[:, s] = x.float(), X.float() * self.net.in_scale
        for k, v in enumerate(Y):
            self.Y[k, s, :self.net.sizes[k] * N_CH] = v.flatten(1).float()
        self.n = max(self.n, at + len(x))
        if self.subtract:
            self.Y[:, s] -= self.polynomial(self.X[:, s])

    def polynomial(self, X):
        return torch.bmm(monomials(X, self.net.degree), self.net.poly)

    def keep_remainder(self):
        """From now on store only what the polynomials leave for the networks."""
        self.subtract = True
        for i in range(0, self.n, 8192):
            self.Y[:, i:i + 8192] -= self.polynomial(self.X[:, i:i + 8192])


def fit_polynomials(net, pool):
    """Least-squares polynomial skip connections, and the scale of what they leave to the networks."""
    for k in range(len(net.sizes)):
        G = R = 0
        for i in range(0, pool.n, 16384):
            s = slice(i, min(i + 16384, pool.n))
            M = monomials(pool.X[k, s].double(), net.degree)
            G, R = G + M.T @ M, R + M.T @ pool.Y[k, s].double()
        eye = torch.eye(len(G), dtype=G.dtype, device=G.device)
        net.poly[k] = torch.linalg.solve(G + 1e-8 * G.diagonal().mean() * eye, R).float()


def phase_report(net, x, y, late):
    """Largest phase, primary-spin and frame errors along the chain before t = 50 M: 50, 95, 99%."""
    with torch.no_grad():
        o = torch.cat([net(c) for c in x.double().split(1024)])
    live = slice(0, int((late > 0.3).sum()))
    d = (o - y)[:, live]
    frame = 2 * quat_mul(conj(o[:, live, :4]), y[:, live, :4])[..., 1:].norm(dim=-1)
    q = lambda v: "/".join(f"{z:.1e}" for z in np.percentile(v.amax(1).cpu().numpy(), (50, 95, 99)))
    return f"phase {q(d[..., 4].abs())}  chi1 {q(d[..., 5:8].norm(dim=-1))}  frame {q(frame)}"


def train(a):
    torch.manual_seed(a.seed)
    dev = a.device
    bounds = tuple(map(int, a.bounds.split(","))) if a.bounds else DEFAULT_BOUNDS
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=True)
        bounds, net = ck["config"]["bounds"], FlowMap(**ck["config"]).to(dev)
        net.load_state_dict(ck["state_dict"])
    else:
        net = FlowMap(bounds, a.width, a.depth, a.degree).to(dev)
    sur, rng = NRSur7dq4Torch(a.nrsur, device=dev), np.random.default_rng(10 ** 6 + a.seed)
    new = lambda n: (lambda x: (x, sur.dynamics(x)))(torch.as_tensor(draw(n, rng), device=dev))
    xv, yv = new(4096)                                            # validation, never trained on
    late = torch.as_tensor(1 / (1 + np.exp((sur.t - 45) / 8)) + 0.02, device=dev)
    ch = torch.tensor(CHANNEL_WEIGHT, dtype=torch.float64, device=dev)
    w = torch.zeros(len(net.sizes), 1, net.w_out.shape[-1], device=dev)
    for k, (s, e) in enumerate(zip(bounds[:-1], bounds[1:])):
        w[k, 0, :net.sizes[k] * N_CH] = (late[s + 1:e + 1, None] * ch).flatten().float()

    if a.stream:
        pool = Pool(net, a.pool, dev)
        for i in range(0, a.pool, 8192):
            pool.put(i, *new(min(8192, a.pool - i)))
    else:
        files = sorted(glob.glob(os.path.join(a.data, "x_*.npy")))
        xs = [np.load(f) for f in files]
        pool, at = Pool(net, sum(map(len, xs)), dev), 0
        for f, x in zip(files, xs):
            y = np.load(f.replace("x_", "y_"), mmap_mode="r")
            for i in range(0, len(x), 8192):
                pool.put(at + i, torch.as_tensor(x[i:i + 8192], device=dev), torch.as_tensor(y[i:i + 8192], device=dev))
            at += len(x)
    if not a.init:
        fit_polynomials(net, pool)
    pool.keep_remainder()
    if not a.init:
        net.scale.copy_(pool.Y[:, :65536].std(1, keepdim=True).clamp_min(1e-6))
    print(f"{pool.n} binaries, {sum(p.numel() for p in net.parameters())} network parameters")
    print("at the start: ", phase_report(net, xv, yv, late), flush=True)

    # quaternion components count twice as an angle; 2 x 2 matches the weight of the rotation vector
    chain_w = (late[:, None] * torch.tensor([2.0] * 4 + CHANNEL_WEIGHT[:7], device=dev)).float()
    unit = ((net.scale * w) ** 2).sum(-1, keepdim=True)
    ema = [p.detach().clone() for p in net.parameters()]

    def run(minutes, lr, loss_fn, tag, warm):
        opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.98))
        t0, last, step, slot, el = time.time(), 0.0, 0, 0, 0.0
        while el < 60 * minutes:
            s = min(1, (step + 1) / warm) * 0.5 * (1 + np.cos(np.pi * el / (60 * minutes))) + 1e-4
            for g in opt.param_groups:
                g["lr"] = lr * s
            loss = loss_fn()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            step += 1
            with torch.no_grad():
                for e, p in zip(ema, net.parameters()):
                    e.lerp_(p, 1.0 if step < 300 and tag == "segments" else 0.005)
            if a.stream and step % a.refresh == 0:                # replace the oldest examples
                pool.put(slot, *new(4096))
                slot = (slot + 4096) % (a.pool - 4095)
            el = time.time() - t0
            if el - last > a.log:
                last = el
                swap(net, ema)
                print(f"{tag} {el:6.0f} s  step {step}  loss {loss.item():.2e}  {phase_report(net, xv, yv, late)}", flush=True)
                save(net, a.out)
                swap(net, ema)

    def segment_loss():
        i = torch.randint(0, pool.n, (a.batch,), device=dev)
        x, y = pool.X[:, i], pool.Y[:, i]
        return (((net.net(x) * net.scale - y) * w).pow(2).sum(-1, keepdim=True) / unit).mean(1).sum()

    def chain_loss():
        """End-to-end error of frame, phase and spins: prediction errors feed the later segments."""
        i = torch.randint(0, pool.n, (a.batch // 2,), device=dev)
        p, Y = pool.params[i], pool.Y[:, i] + pool.polynomial(pool.X[:, i])
        with torch.no_grad():
            true = net.chain(p, lambda k, *_: Y[k, :, :net.sizes[k] * N_CH].reshape(len(p), -1, N_CH))
        d = net(p) - true
        return (d * chain_w).pow(2).sum(-1).mean()

    if a.chain < 1:
        run(a.minutes * (1 - a.chain), a.lr, segment_loss, "segments", 200)
    if a.chain:
        swap(net, ema)
        ema[:] = [p.detach().clone() for p in net.parameters()]
        run(a.minutes * a.chain, a.lr * 0.1, chain_loss, "chain", 50)
    swap(net, ema)
    save(net, a.out)
    print("final: ", phase_report(net, xv, yv, late))


def swap(net, ema):
    with torch.no_grad():
        for e, p in zip(ema, net.parameters()):
            t = p.clone()
            p.copy_(e)
            e.copy_(t)


def save(net, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"config": net.config, "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}}, path + ".tmp")
    os.replace(path + ".tmp", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    d, t = sub.add_parser("data"), sub.add_parser("train")
    for p in (d, t):
        p.add_argument("--nrsur", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    d.add_argument("--n", type=int, default=122880)
    d.set_defaults(fn=make_data)
    t.add_argument("--data")
    t.add_argument("--stream", action="store_true")
    t.add_argument("--init", help="continue from this checkpoint")
    t.add_argument("--pool", type=int, default=262144, help="binaries kept in memory with --stream")
    t.add_argument("--refresh", type=int, default=50, help="steps between new batches of 4096 binaries")
    t.add_argument("--minutes", type=float, default=30)
    t.add_argument("--chain", type=float, default=0.3, help="fraction of the time spent on the whole chain")
    t.add_argument("--width", type=int, default=256)
    t.add_argument("--depth", type=int, default=3)
    t.add_argument("--degree", type=int, default=4, help="order of the polynomial skip connection")
    t.add_argument("--bounds", default="", help="time nodes that separate the segments, comma-separated")
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=4e-3)
    t.add_argument("--log", type=float, default=60)
    t.set_defaults(fn=train)
    a = ap.parse_args()
    a.fn(a)
