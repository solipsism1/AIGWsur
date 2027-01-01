"""Which description of the signal is easiest for a network to learn?

Same binaries, same network, same number of training steps and 300 outputs; only the
description of the signal changes.

    python scripts/compare_representations.py data  --nrsur NRSur7dq4_v1.0.h5 --out DIR --seed 0
    python scripts/compare_representations.py train --nrsur NRSur7dq4_v1.0.h5 --data DIR --rep in_t

Representations (``--rep``; blocks joined by "+" share the 300 outputs equally):
    in_t                inertial modes against time (the choice of the direct-mode network)
    in_f                inertial modes against frequency
    cp_t+quat           coprecessing modes against time, and the frame quaternion
    cp_f+quat           coprecessing modes against frequency, and the frame quaternion
    coorb+phase+quat    co-orbital modes, orbital phase, and the frame quaternion
    dyn                 orbital phase and spins; NRSur7dq4's fits supply everything else
    dynrefined          the same network followed by one refinement
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.interpolate import CubicSpline

sys.path.append(os.getcwd())
from scripts.train_flow_map import draw  # noqa: E402
from src.dynamics.nrsur_torch import MODES, NRSur7dq4Torch, fit_variables  # noqa: E402
from src.dynamics.refine import DynamicsRefiner  # noqa: E402
from src.dynamics.rotation import rotate_modes  # noqa: E402
from src.evaluation.sky_mismatch import _planck_on, design_psd, sky_mismatch  # noqa: E402

M_OF = np.array([m for _, m in MODES])
M0 = np.flatnonzero(M_OF == 0)                       # memory modes: no phase, kept as re/im in time
SUB = np.arange(0, 2000, 4)
SUB[-1] = 1999                                       # 500 of the model's 2000 output times
DT, T_FFT, NF = 0.5, np.arange(-4300, 100, 0.5), 16384
FREQ = np.fft.fftfreq(NF, DT)
POS = FREQ[1:NF // 2]
F_NODES = np.geomspace(0.0012, 0.2, 500)             # cycles per M
WINDOW = _planck_on((T_FFT + 4300) / 300) * _planck_on((100 - T_FFT) / 20)
T_EVAL = np.arange(-4000, 100, 0.5)
N_TEST, N_OUT = 512, 300


class Context:
    def __init__(self, nrsur):
        self.sur = NRSur7dq4Torch(nrsur)
        self.refiner = DynamicsRefiner(self.sur)
        self.to_coorb = torch.as_tensor(self.sur.spline_matrix(self.sur.t_coorb))
        self.t = self.sur.t_coorb

    def frame_and_phase(self, y):
        z = torch.einsum("nt,btk->bnk", self.to_coorb, y[..., :5])
        return z[..., :4] / z[..., :4].norm(dim=-1, keepdim=True), z[..., 4]


# ---- targets ---------------------------------------------------------------------------
def amp_phase(h):
    a, f = np.abs(h), np.unwrap(np.angle(h), axis=-1)
    a[:, M0], f[:, M0] = h[:, M0].real, h[:, M0].imag
    return np.stack([a, f], 2)[..., SUB]


def amp_phase_fd(t, h):
    """Amplitude and phase on the side of the frequency axis where each m != 0 mode lives."""
    H = np.fft.fft(CubicSpline(t, h, axis=-1)(T_FFT) * WINDOW, NF, axis=-1) * np.exp(2j * np.pi * FREQ * 4300) * DT
    H = np.stack([H[:, j, 1:NF // 2] if m <= 0 else H[:, j, :NF // 2:-1] for j, m in enumerate(M_OF)], 1)
    f = np.unwrap(np.angle(H), axis=-1)
    ref = POS.searchsorted(0.03)
    f -= 2 * np.pi * np.round(f[..., ref:ref + 1] / (2 * np.pi))
    i = np.clip(np.searchsorted(POS, F_NODES), 1, len(POS) - 1)
    w = (F_NODES - POS[i - 1]) / (POS[i] - POS[i - 1])
    out = np.stack([np.abs(H), f], 2)
    out = out[..., i - 1] * (1 - w) + out[..., i] * w
    out[:, M0] = np.stack([h[:, M0].real, h[:, M0].imag], 2)[..., SUB]
    return out


def targets(ctx, p):
    y = ctx.sur.dynamics(p)
    hc = ctx.sur.coorbital_modes(p[:, 0], y)
    quat, phase = ctx.frame_and_phase(y)
    inertial = rotate_modes(hc, quat, phase).numpy()
    hc, ph = hc.numpy(), phase.numpy()
    coprec = hc * np.exp(-1j * M_OF[None, :, None] * ph[:, None])
    out = {"coorb": np.stack([hc.real, hc.imag], 2)[..., SUB], "quat": quat[:, SUB].numpy(), "phase": ph[:, SUB],
           "in_t": amp_phase(inertial), "cp_t": amp_phase(coprec),
           "in_f": amp_phase_fd(ctx.t, inertial), "cp_f": amp_phase_fd(ctx.t, coprec), "dyn": y[..., 4:].numpy()}
    return {k: v.reshape(len(p), -1).astype("f4") for k, v in out.items()}


def make_data(a):
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(1)
    ctx, rng = Context(a.nrsur), np.random.default_rng(300 + a.seed)
    for j in range(0, a.n, 512):
        x = draw(512, rng)
        parts = [targets(ctx, torch.as_tensor(x[i:i + 128])) for i in range(0, 512, 128)]
        for k in parts[0]:
            np.save(os.path.join(a.out, f"{k}_{a.seed}_{j:05d}.npy"), np.concatenate([d[k] for d in parts]))
        np.save(os.path.join(a.out, f"x_{a.seed}_{j:05d}.npy"), x)


# ---- weighting: first-order effect of each output on the strain --------------------------
def output_weights(key, Y, ctx):
    if key == "dyn":
        late = 1 / (1 + np.exp((ctx.sur.t - 45) / 8)) + 0.02
        return (late[:, None] * np.array([1, 10, 10, 10, 3, 3, 3.0])).ravel().astype("f4")
    if key in ("coorb", "quat", "phase"):
        return np.full(Y.shape[1], {"coorb": 1.0, "quat": 0.8, "phase": 0.6}[key], "f4")
    Y = Y[:2000].reshape(-1, 21, 2, 500)
    w = np.ones((21, 2, 500), "f4")
    w[:, 1] = np.sqrt((Y[:, :, 0] ** 2).mean(0))             # a phase error counts by the amplitude
    w[M0, 1] = 1
    if key.endswith("_f"):
        w[M_OF != 0] *= np.sqrt(np.gradient(F_NODES)) * np.exp(-(0.007 / F_NODES) ** 8)
        w[M0] *= 0.05
    return w.ravel()


def compress(Y, w, k, n_train):
    mean = Y[:n_train].mean(0)
    Z = (Y - mean) * w
    U, s, _ = np.linalg.svd(Z[:3000] @ Z[:3000].T)
    V = Z[:3000].T @ U[:, :k] / np.sqrt(s[:k])
    return mean, V, Z @ V


# ---- coefficients back to inertial modes ---------------------------------------------------
def rebuild(ctx, rep, blocks, coef, p):
    n, f, o = len(coef), {}, 0
    for key, mean, V, w, k in blocks:
        f[key] = (coef[:, o:o + k] @ V.T) / np.where(w > 1e-12, w, np.inf) + mean
        o += k
    up = lambda a: CubicSpline(ctx.t[SUB], a, axis=-1)(ctx.t)
    if "dyn" in f:
        u = ctx.refiner._norm_u(torch.as_tensor(f["dyn"].reshape(n, 230, 7)), p[:, 1:4].norm(dim=-1)[:, None, None],
                                p[:, 4:].norm(dim=-1)[:, None, None])
        if rep == "dynrefined":
            u = ctx.refiner.refine(p, u)
        y = torch.cat([ctx.refiner.frame(p, u, 3), u], -1)
        h = rotate_modes(ctx.sur.coorbital_modes(p[:, 0], y), *ctx.frame_and_phase(y)).numpy()
        return CubicSpline(ctx.t, h, axis=-1)(T_EVAL)
    if "quat" in f:
        quat = torch.as_tensor(up(f["quat"].reshape(n, 500, 4).transpose(0, 2, 1)).transpose(0, 2, 1))
        quat = quat / quat.norm(dim=-1, keepdim=True)
    if "coorb" in f:
        h = up(f["coorb"].reshape(n, 21, 2, 500))
        h = rotate_modes(torch.as_tensor(h[:, :, 0] + 1j * h[:, :, 1]), quat, torch.as_tensor(up(f["phase"])))
        return CubicSpline(ctx.t, h.numpy(), axis=-1)(T_EVAL)
    key = blocks[0][0]
    Y = f[key].reshape(n, 21, 2, 500)
    if key.endswith("_t"):
        Y = up(Y)
        h = Y[:, :, 0] * np.exp(1j * Y[:, :, 1])
        h[:, M0] = Y[:, M0, 0] + 1j * Y[:, M0, 1]
    else:
        s = CubicSpline(np.log(F_NODES), Y, axis=-1)(np.log(np.clip(POS, F_NODES[0], F_NODES[-1])))
        s = s[:, :, 0] * np.exp(1j * s[:, :, 1]) * ((POS >= F_NODES[0]) & (POS <= F_NODES[-1]))
        H = np.zeros((n, 21, NF), complex)
        for j, m in enumerate(M_OF):
            H[:, j, slice(1, NF // 2) if m <= 0 else slice(None, NF // 2, -1)] = s[:, j]
        h = np.fft.ifft(H * np.exp(-2j * np.pi * FREQ * 4300) / DT, axis=-1)[..., :len(T_FFT)]
        h = CubicSpline(T_FFT, h, axis=-1)(np.minimum(ctx.t, T_FFT[-1]))
        z = up(Y[:, M0])
        h[:, M0] = z[:, :, 0] + 1j * z[:, :, 1]
    if key.startswith("cp"):
        h = rotate_modes(torch.as_tensor(h), quat, torch.zeros(n, len(ctx.t), dtype=torch.float64)).numpy()
    return CubicSpline(ctx.t, h, axis=-1)(T_EVAL)


class Net(torch.nn.Module):
    def __init__(self, width, depth, n_out):
        super().__init__()
        self.inp = torch.nn.Linear(7, width)
        self.hidden = torch.nn.ModuleList([torch.nn.Linear(width, width) for _ in range(depth - 1)])
        self.out, self.lin = torch.nn.Linear(width, n_out), torch.nn.Linear(7, n_out)

    def forward(self, x):
        z = torch.nn.functional.silu(self.inp(x))
        for layer in self.hidden:
            z = z + torch.nn.functional.silu(layer(z))
        return self.out(z) + self.lin(x)


def train(a):
    ctx = Context(a.nrsur)
    keys = ["dyn"] if a.rep == "dynrefined" else a.rep.split("+")
    load = lambda k: np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(a.data, f"{k}_[0-9]*.npy")))])
    x = load("x")
    n, ntr = len(x), len(x) - N_TEST
    blocks, coef = [], []
    for k in keys:
        Y = load(k)
        w = output_weights(k, Y, ctx)
        mean, V, c = compress(Y, w, N_OUT // len(keys), ntr)
        blocks.append((k, mean, V, w, c.shape[1]))
        coef.append(c)
        del Y
    # each block is scaled to unit total variance, so every block counts equally
    norm = np.concatenate([np.full(c.shape[1], np.sqrt((c[:ntr] ** 2).sum(1).mean())) for c in coef]).astype("f4")
    c, norm, p = torch.as_tensor(np.concatenate(coef, 1)), torch.as_tensor(norm), torch.as_tensor(x)
    scale = (c[:ntr].std(0) / norm).clamp_min(1e-4) * norm
    F = (fit_variables(p[:, 0], p[:, 1:4], p[:, 4:7]) * torch.tensor([1.0] + [1.25] * 6, dtype=p.dtype)).float()
    torch.manual_seed(a.seed)
    net = Net(256, 4, c.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    for it in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * min(1, (it + 1) / 300) * 0.5 * (1 + np.cos(np.pi * it / a.steps)) + 1e-6
        i = torch.randint(0, ntr, (512,))
        loss = ((net(F[i]) * scale - c[i]) / norm).pow(2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    idx, psd = np.arange(n - a.n_eval, n), design_psd()
    y = ctx.sur.dynamics(p[idx])
    ref = rotate_modes(ctx.sur.coorbital_modes(p[idx, 0], y), *ctx.frame_and_phase(y)).numpy()
    ref = CubicSpline(ctx.t, ref, axis=-1)(T_EVAL)
    with torch.no_grad():
        pred = (net(F[idx]) * scale).numpy().astype("f8")
        res = []
        torch.set_num_threads(1)                                        # the scoring runs four at a time
        for q in (c[idx].numpy().astype("f8"), pred):
            h = rebuild(ctx, a.rep, blocks, q, p[idx])
            with ThreadPoolExecutor(4) as ex:
                res.append(list(ex.map(lambda ab: sky_mismatch(*ab, T_EVAL, (60.0, 120.0), psd, n_sky=9).mean(-1),
                                       zip(ref, h))))
    res = np.array(res)                                                 # (compression|network, n, mass)
    q = lambda r: f"median {np.median(r[:, 0]):.1e}  95% {np.percentile(r[:, 0], 95):.1e}"
    print(f"{a.rep:18s} seed {a.seed}  compression only: {q(res[0])}  network: {q(res[1])}", flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        np.savez(os.path.join(a.out, f"{a.rep}_{a.seed}.npz"), mismatch=res, params=x[idx])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    d, t = sub.add_parser("data"), sub.add_parser("train")
    for s in (d, t):
        s.add_argument("--nrsur", required=True)
        s.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", required=True)
    d.add_argument("--n", type=int, default=3072)
    d.set_defaults(fn=make_data)
    t.add_argument("--data", required=True)
    t.add_argument("--rep", required=True)
    t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--n-eval", type=int, default=48)
    t.add_argument("--out", default=None)
    t.set_defaults(fn=train)
    a = ap.parse_args()
    a.fn(a)
