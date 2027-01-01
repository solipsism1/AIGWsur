"""Train the networks for the co-orbital modes and the orbital frequency, and join them with a
trained flow map into one standalone surrogate (src/dynamics/standalone.py).

    python scripts/train_mode_net.py --nrsur NRSur7dq4_v1.0.h5 --data data/flow \
        --motion runs/flow_map_v1/model.pt --out runs/standalone_v1/model.pt --minutes 30

``--data`` is the folder written by ``train_flow_map.py data``. The targets are the values of
NRSur7dq4's co-orbital modes on those trajectories, each at its own time node; the time nodes are those of
NRSur7dq4, and the interpolants between them are fitted to its waveforms.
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
from scripts.train_flow_map import swap  # noqa: E402
from src.dynamics.bank import monomials  # noqa: E402
from src.dynamics.flow_map import FlowMap  # noqa: E402
from src.dynamics.mode_net import ModeNet, spline_matrix  # noqa: E402
from src.dynamics.nrsur_torch import NRSur7dq4Torch, assemble_modes  # noqa: E402
from src.dynamics.refine import DynamicsRefiner  # noqa: E402
from src.dynamics.standalone import FrequencyNet, NeuralSurrogate  # noqa: E402


def interpolants(sur, params, y):
    """Least-squares map from the node values of each mode component to its full time series."""
    v = sur.coorbital_nodes(params[:, 0], y)
    h = assemble_modes(v, sur.pieces, sur.basis)                       # the waveforms themselves
    index = {lm: i for i, lm in enumerate([(l, m) for l in range(2, 5) for m in range(-l, l + 1)])}
    out = torch.zeros(v.shape[1], h.shape[-1], dtype=v.dtype, device=v.device)
    for l, m, part, s in sur.pieces:
        a, b = h[:, index[l, m]], h[:, index[l, -m]]
        # symmetric and antisymmetric combinations of the +m and -m modes
        series = {"real": a.real, "imag": a.imag, "Re+": (a.real + b.real) / 2, "Re-": (b.real - a.real) / 2,
                  "Im+": (b.imag - a.imag) / 2, "Im-": (a.imag + b.imag) / 2}[part]
        out[s] = torch.linalg.lstsq(v[:, s], series).solution
    return out


def empty_net(sur, a):
    node = sur.mode_node_inv.cpu().numpy()                             # which network gives each value
    slot = np.array([(node[:i] == k).sum() for i, k in enumerate(node)])
    pieces = [(l, m, part, s.start, s.stop) for l, m, part, s in sur.pieces]
    net = ModeNet(len(sur.mode_node), len(node), len(sur.t_coorb), pieces, a.width, a.depth, a.degree).to(sur.device)
    net.where.copy_(torch.as_tensor(np.stack([node, slot])))
    net.to_times.copy_(spline_matrix(sur.t, sur.t_coorb[sur.mode_node]))
    return net


def load(a, sur, net):
    """Network inputs (202, N, 7) and targets (202, N, 4) for all trajectories in ``a.data``."""
    files = sorted(glob.glob(os.path.join(a.data, "x_*.npy")))[:a.files]
    xs = [np.load(f) for f in files]
    N, (k, j), at = sum(map(len, xs)), net.where, 0
    X, Y = torch.empty(len(net.w_in), N, 7), torch.zeros(len(net.w_in), N, 4)
    with torch.no_grad():
        for f, x in zip(files, xs):
            y = np.load(f.replace("x_", "y_"), mmap_mode="r")
            for i in range(0, len(x), 1024):
                p = torch.as_tensor(x[i:i + 1024], device=sur.device).double()
                u = torch.as_tensor(np.array(y[i:i + 1024]), device=sur.device).double()
                s = slice(at + i, at + i + len(p))
                X[:, s] = net.states(p[:, 0], u).cpu()
                Y[k.cpu(), s, j.cpu()] = sur.coorbital_nodes(p[:, 0], u).T.float().cpu()
            at += len(x)
    return X, Y


def fit_polynomials(net, X, Y, n):
    """Least-squares polynomial part from the first 65,536 binaries; ``Y`` keeps what it leaves."""
    for i in range(len(net.poly)):
        M = monomials(X[i, :min(n, 65536)].double(), net.degree)
        G = M.T @ M
        eye = torch.eye(len(G), dtype=G.dtype)
        net.poly[i] = torch.linalg.solve(G + 1e-9 * G.diagonal().mean() * eye, M.T @ Y[i, :len(M)].double()).float()
    dev = net.poly.device
    for i in range(0, X.shape[1], 16384):
        Y[:, i:i + 16384] -= net.cubic(X[:, i:i + 16384].to(dev)).cpu()
    net.scale.copy_(Y[:, :65536].std(1, keepdim=True).clamp_min(1e-9))


def fit_networks(net, X, Y, w, n, a, minutes, report):
    """Train the perceptrons on the remainders ``Y`` (K, N, n_out) with output weights ``w`` (K, 1, n_out)."""
    unit = ((net.scale * w) ** 2).sum(-1, keepdim=True)
    ema = [q.detach().clone() for q in net.parameters()]
    print("polynomials only: ", report(), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.9, 0.98))
    t0, last, step = time.time(), 0.0, 0
    while (el := time.time() - t0) < 60 * minutes:
        for g in opt.param_groups:
            g["lr"] = a.lr * (min(1, (step + 1) / 200) * 0.5 * (1 + np.cos(np.pi * el / (60 * minutes))) + 1e-5)
        i = torch.randint(0, n, (a.batch,))
        x, y = X[:, i].to(a.device), Y[:, i].to(a.device)
        loss = (((net.net(x) * net.scale - y) * w).pow(2).sum(-1, keepdim=True) / unit).mean(1).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        with torch.no_grad():
            for e, q in zip(ema, net.parameters()):
                e.lerp_(q, 1.0 if step < 300 else 0.005)
        if el - last > 60:
            last = el
            swap(net, ema)
            print(f"{el:6.0f} s  step {step}  loss {loss.item() / len(w):.2e}  error {report()}", flush=True)
            swap(net, ema)
    swap(net, ema)
    print("final: ", report(), flush=True)


def train_modes(a, sur):
    net, t0 = empty_net(sur, a), time.time()
    X, Y = load(a, sur, net)
    n_val = 4096                                                       # the last binaries are never trained on
    n = X.shape[1] - n_val
    p = torch.as_tensor(np.load(sorted(glob.glob(os.path.join(a.data, "x_*.npy")))[0])[:1024], device=a.device).double()
    net.basis.copy_(interpolants(sur, p, sur.dynamics(p)))
    print(f"{n} training binaries loaded in {time.time() - t0:.0f} s, {sum(q.numel() for q in net.parameters())} parameters")

    full = lambda v: assemble_modes(v.double(), net.pieces, [net.basis[s] for *_, s in net.pieces])
    dt = torch.as_tensor(np.gradient(sur.t_coorb), device=a.device)
    size2 = lambda h: (h.abs() ** 2 * dt).sum((1, 2))
    k, j = net.where
    w = torch.zeros(len(net.w_in), 1, 4, device=a.device)              # strain error made by a unit error of each value
    w[k, 0, j] = torch.cat([size2(full(e[None])) for e in torch.eye(len(net.basis), device=a.device)]).sqrt().float()
    fit_polynomials(net, X, Y, n)
    Xv, Yv = X[:, n:n + 1024].to(a.device), Y[:, n:n + 1024].to(a.device)

    def report():
        """Relative L2 error of the co-orbital modes: median, 95, 99%."""
        with torch.no_grad():
            r = []
            for x, y in zip(Xv.split(128, 1), Yv.split(128, 1)):
                true = (net.cubic(x) + y)[k, :, j].T
                r.append((size2(full((net.net(x) * net.scale - y)[k, :, j].T)) / size2(full(true))) ** 0.5)
        return "/".join(f"{v:.1e}" for v in np.percentile(torch.cat(r).cpu().numpy(), (50, 95, 99)))

    fit_networks(net, X, Y, w, n, a, a.minutes, report)
    return net


def train_frequency(a, sur):
    """Orbital frequency at the time nodes up to 100 M before merger."""
    K = int((sur.t <= -100).sum())
    net, refiner = FrequencyNet(K).to(a.device), DynamicsRefiner(sur)
    f = sorted(glob.glob(os.path.join(a.data, "x_*.npy")))[0]
    x, y = np.load(f), np.load(f.replace("x_", "y_"), mmap_mode="r")
    X, Y = torch.empty(K, len(x), 7), torch.empty(K, len(x), 1)
    with torch.no_grad():
        for i in range(0, len(x), 1024):
            p = torch.as_tensor(x[i:i + 1024], device=a.device).double()
            u = torch.as_tensor(np.array(y[i:i + 1024]), device=a.device).double()
            X[:, i:i + 1024] = net.states(p[:, 0], u).cpu()
            Y[:, i:i + 1024, 0] = refiner._fits(p[:, 0], u[..., 4:])[:, :K, 2].T.float().cpu()
    n = len(x) - 1024
    mean = Y[:, :n].mean(1).to(a.device)
    fit_polynomials(net, X, Y, n)
    Xv, Yv = X[:, n:].to(a.device), Y[:, n:].to(a.device)

    def report():
        """Relative error of the frequency: median, 95, 99%."""
        with torch.no_grad():
            e = ((net.net(Xv) * net.scale - Yv)[..., 0] / mean).abs()
        return "/".join(f"{v:.1e}" for v in np.percentile(e.cpu().numpy(), (50, 95, 99)))

    fit_networks(net, X, Y, torch.ones(K, 1, 1, device=a.device), n, a, a.minutes_frequency, report)
    return net


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nrsur", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--motion", required=True, help="checkpoint of train_flow_map.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", type=int, default=None, help="use only the first files of --data")
    ap.add_argument("--reuse", default=None, help="standalone checkpoint to take the other two banks from")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--minutes-frequency", type=float, default=3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(0)
    sur = NRSur7dq4Torch(a.nrsur, device=a.device)
    if a.reuse:
        old = NeuralSurrogate.load(a.reuse)
        modes, frequency = old.mode_net, old.frequency
    else:
        modes, frequency = train_modes(a, sur).cpu(), train_frequency(a, sur).cpu()
    ck = torch.load(a.motion, map_location="cpu", weights_only=True)
    motion = FlowMap(**ck["config"])
    motion.load_state_dict(ck["state_dict"])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    NeuralSurrogate(motion, modes, frequency, sur.t, sur.t_coorb).save(a.out)


if __name__ == "__main__":
    main()
