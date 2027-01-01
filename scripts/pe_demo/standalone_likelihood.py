"""Appendix A likelihood with the standalone network (Sec. "dynamics" of the paper) as the template.

Same signal, band, PSD, priors and sampled parameters as run_hmc_chains.py. ``level`` picks
the template: "network", or "exact" for NRSur7dq4 itself, which needs its data file. Spins are
converted from the reference frequency to t = -4300 M with the network's own spin evolution,
tabulated by spin_table.py.

The signal file holds NRSur7dq4 modes cut where the orbital frequency corresponds to 25 Hz
and tapered over 192 samples, so templates are cut and tapered at the same frequency.
"""
from __future__ import annotations
import os, sys
import multiprocessing as mp
import numpy as np
import torch

sys.path.append(os.getcwd())
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import yaml
from direction import strain
from spin_table import OMEGA0, SpinTable, convert_exact, convert_network
from src.dynamics.nrsur_torch import MODES, NRSur7dq4Torch
from src.dynamics.reference import state_at_frequency, to_reference_frame
from src.dynamics.refine import DynamicsRefiner
from src.dynamics.standalone import NeuralSurrogate
from src.physics.swsh import SWSHProjector
from scipy.interpolate import CubicSpline

MODEL = "runs/standalone_v2/model.pt"
INJ_NPZ, PSD_NPZ = "scripts/pe_demo/injection_true_modes.npz", "data/psd_weights_band.npz"
MTOT, FS, N, PEAK, TAPER = 50.0, 4096.0, 4544, 4352, 192      # the grid of src/data/mode_waveforms.py
MSEC = MTOT * 4.925490947641267e-6
AMP = MTOT * 1.476625038 / 3.0856775814913673e19              # r h / M -> strain at 1 Mpc


def _forked(name, x, level):
    return getattr(_shared, name)(x, level)


class StandaloneLikelihood:
    def __init__(self, nrsur=None, level="network", snr=25.0):
        """``nrsur``: path of NRSur7dq4's data file, needed only for level "exact"."""
        self.net = NeuralSurrogate.load(MODEL); self.level = level
        if nrsur:
            self.model = NRSur7dq4Torch(nrsur); self.refiner = DynamicsRefiner(self.model)
        self.table = SpinTable(); self.dtype = torch.float64
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=self.dtype)
        self.t_const = T
        cfg = yaml.safe_load(open("config.modes_v1.yaml"))["data"]
        f = np.fft.rfftfreq(N, 1 / FS); band = (f >= cfg["f_lower"]) & (f <= cfg["f_final"])
        w = np.load(PSD_NPZ); assert np.allclose(w["freqs"], f[band], atol=1e-6)
        self.w2 = T(w["weights"]); self.freqs = T(f[band]); self.df = f[1]
        # strain on the model's uneven time nodes -> samples -> band-limited transform, as one matrix
        t = self.net.t.numpy(); grid = (np.arange(N) - PEAK) / FS / MSEC
        live = (grid >= t[0]) & (grid <= t[-1]); S = np.zeros((N, len(t)))
        S[live] = CubicSpline(t, np.eye(len(t)))(grid[live])
        F = np.fft.rfft(S, axis=0)[band]; self.F = T(np.concatenate([F.real, F.imag]))
        self.nodes = T(t); self.omega_low = np.pi * cfg["f_lower"] * MSEC
        self.swsh = SWSHProjector(MODES)
        inj = np.load(INJ_NPZ); self.psi = float(inj["psi"]); p = inj["params"]
        assert p[7] == OMEGA0
        self.truth = np.array([p[0], p[3], p[6], float(inj["iota"]), 0.0, 0.0, float(inj["phi"])])
        keys = list(inj["keys"]); m = inj["modes_real"] + 1j * inj["modes_imag"]
        y = self.swsh.forward(T(self.truth[3]), T(self.truth[6])).numpy()
        z = (y[:, None] * np.stack([m[keys.index(f"{a}:{b}")] for a, b in MODES])).sum(0)
        h = np.cos(2 * self.psi) * z.real - np.sin(2 * self.psi) * z.imag
        H = np.fft.rfft(h)[band]; d = torch.cat([T(H.real), T(H.imag)])
        self.A = snr / torch.sqrt(self.inner(d, d)); self.d = self.A * d
        # the signal file puts sample PEAK at the (2,2) peak; templates have t = 0 at the total
        # amplitude peak. The fixed difference is the injected value of tc.
        self.truth[5] = self._align()
        self._start_workers()

    def inner(self, a, b):
        n = len(self.freqs)
        return 4 * self.df * ((a[..., :n] * b[..., :n] + a[..., n:] * b[..., n:]) * self.w2).sum(-1)

    def waveform(self, x, level):
        """Strain (B, 2000) on the model's time nodes, tapered, for (q, chi1z, chi2z, iota, .., phi)."""
        net, om = self.net, torch.full_like(x[:, 0], OMEGA0)
        start = x[:, 7:] if x.shape[1] > 7 else self.table(x[:, :3]); q = start[:, 0]
        if level == "exact":
            y = self.model.dynamics(start); state = state_at_frequency(self.refiner, q, y, om)
        else:
            y = net.motion(start); state = net.state_at(q, y, om)
        y = to_reference_frame(y, state)
        h = self.model.coorbital_modes(q, y) if level == "exact" else net.mode_net(q, y)
        z = torch.einsum("nt,btk->bnk", net.to_samples, y[..., :5])
        z = strain(h, z[..., :4] / z[..., :4].norm(dim=-1, keepdim=True), z[..., 4], x[:, 3], x[:, 6])
        h = np.cos(2 * self.psi) * z.real - np.sin(2 * self.psi) * z.imag
        with torch.no_grad():                                 # the cut moves by less than a sample per HMC step
            k = self.refiner._fits(q, y[..., 4:])[..., 2] if level == "exact" else net.frequency(net.frequency.states(q, y))
            tn = net.t_nodes[:k.shape[1]]
            i = ((k > self.omega_low).to(torch.int8).argmax(1)).clamp_min(1)[:, None]
            a, b = k.gather(1, i - 1), k.gather(1, i)
            t0 = tn[i - 1] + ((self.omega_low - a) / (b - a)).clamp_min(0) * (tn[i] - tn[i - 1])
            u = ((self.nodes - t0) * MSEC * FS + 1) / (TAPER + 1)
            win = torch.sigmoid(1 / (1 - u.clamp(1e-6, 1 - 1e-6)) - 1 / u.clamp(1e-6, 1 - 1e-6))
        return h * win

    def _template(self, x, level):
        g = (self.waveform(x, level) * (self.A * AMP)) @ self.F.T * torch.exp(-x[:, 4:5])
        n = len(self.freqs); a = 2 * np.pi * self.freqs * x[:, 5:6]; c, s = torch.cos(a), torch.sin(a)
        return torch.cat([g[:, :n] * c - g[:, n:] * s, g[:, :n] * s + g[:, n:] * c], 1)

    def _align(self):
        tc = np.linspace(-3e-4, 3e-4, 601); x = np.repeat(self.truth[None], 2, 0)
        with torch.no_grad():
            x[:, 5] = 0; h = self._template(self.t_const(x[:1]), self.level)[0]; n = len(self.freqs)
            H = torch.complex(h[:n], h[n:]); D = torch.complex(self.d[:n], self.d[n:])
            sh = torch.exp(2j * np.pi * self.freqs * self.t_const(tc)[:, None])
            return float(tc[int((4 * self.df * (D.conj() * H * sh).real * self.w2).sum(1).argmax())])

    def _ll(self, x, level=None):
        r = self.d - self._template(x, self.level if level is None else level)
        return -0.5 * self.inner(r, r)

    # the interface used by run_hmc_chains.py
    def t(self, x):
        return self.t_const(x)

    def _usable(self, x):
        """Inside the spin table's box; elsewhere lnL is -inf and the force is zero."""
        b = self.table.box.numpy()
        return ((x[:, :3] >= b[:, 0]) & (x[:, :3] <= b[:, 1])).all(1) & np.isfinite(x).all(1)

    def _start_workers(self):
        """Batches are split over forked processes, one per thread of torch: the many small
        operations of a waveform would wait for each other in threads. The processes start at
        the first call and keep the data of that moment; call this again if the data change."""
        self.workers = torch.get_num_threads(); self.forks = None

    def _values(self, x, level):
        with torch.no_grad(): return (self._ll(self.t_const(x), level).numpy(),)

    def _gradients(self, x, level):
        y = self.t_const(x).requires_grad_(); ll = self._ll(y, level); ll.sum().backward()
        return ll.detach().numpy(), y.grad.numpy()

    def _templates(self, x, level):
        with torch.no_grad(): return (self._template(self.t_const(x), level).numpy(),)

    def _starts(self, x, level):
        y = self.t_const(x[:, :3]); near = self.table(y)
        out = convert_exact(self.model, self.refiner, self.net, y, near) if level == "exact" else convert_network(self.net, y, near)
        return (out.detach().numpy(),)

    def _run(self, name, x, level):
        """Outputs of the method ``name`` for the usable rows of x, and the mask of these rows."""
        global _shared
        ok = self._usable(x); jobs = [(name, c, level) for c in np.array_split(x[ok], self.workers) if len(c)]
        if self.workers == 1:
            out = [getattr(self, name)(c, level) for _, c, _ in jobs]
        else:
            if self.forks is None:
                _shared = self; self.forks = mp.get_context("fork").Pool(self.workers, torch.set_num_threads, (1,))
            out = self.forks.starmap(_forked, jobs, 1)
        return [np.concatenate(u) for u in zip(*out)], ok

    def value(self, x, level=None):
        """lnL of every row (q, chi1z, chi2z, iota, lndL, tc, phi). Seven more columns, if present,
        are (q, chi1, chi2) at t = -4300 M and replace the spin table."""
        out = np.full(len(x), -np.inf); v, ok = self._run("_values", x, level)
        if v: out[ok] = v[0]
        return out

    def templates(self, x):
        """Scaled frequency-domain template of every row; zero for unusable rows."""
        out = np.zeros((len(x), 2 * len(self.freqs))); v, ok = self._run("_templates", x, self.level)
        if v: out[ok] = v[0]
        return out

    def start_spins(self, x, level):
        """(q, chi1, chi2) at t = -4300 M by root search instead of the table, for rows inside its box."""
        v, ok = self._run("_starts", x, level); assert ok.all()
        return v[0]

    def grad(self, x):
        out, g = np.full(len(x), -np.inf), np.zeros_like(x); v, ok = self._run("_gradients", x, None)
        if v: out[ok], g[ok] = v
        return out, g

    def best_tc(self, x, width, n=321):
        """Set tc of every row to the peak of its cross-correlation with the data."""
        tc = np.linspace(-width, width, n)[1:-1]; x = x.copy(); x[:, 5] = 0; k = len(self.freqs)
        h = self.templates(x); E = np.exp(2j * np.pi * np.outer(tc, self.freqs.numpy()))
        d = self.d.numpy(); D = (d[:k] - 1j * d[k:]) * self.w2.numpy()
        x[:, 5] = tc[((D * (h[:, :k] + 1j * h[:, k:])) @ E.T).real.argmax(1)]
        return x

    def find_starts(self, rng, n, lo, hi, scale, iterations=25):
        """Damped Gauss-Newton from prior draws, with tc from the cross-correlation with the
        data. No injected values are used. Returns points, lnL and local covariances."""
        x = self.best_tc(rng.uniform(lo, hi, (n, 7)), hi[5]); D = 7
        sw = np.tile((4 * self.df * self.w2).sqrt().numpy(), 2); d = self.d.numpy()
        res = lambda y: (d - self.templates(y)) * sw

        def clip(y):
            y = y.copy(); m = [0, 1, 2, 4, 5]; eps = 1e-3 * (hi - lo)
            y[:, m] = np.clip(y[:, m], (lo + eps)[m], (hi - eps)[m]); return y
        step = scale * 1e-3; lam = np.full(n, 1.0); r = res(x); c = (r ** 2).sum(1) / 2
        for _ in range(iterations):
            Y = np.repeat(x[:, None], D, 1); sgn = np.where(x + step < hi, 1.0, -1.0)
            Y[:, range(D), range(D)] += sgn * step
            J = (res(Y.reshape(-1, D)).reshape(n, D, -1) - r[:, None]) / 1e-3 * sgn[..., None]   # scaled units
            H = np.einsum("nia,nja->nij", J, J); g = np.einsum("nia,na->ni", J, r)
            dg = np.einsum("nii->ni", H)[..., None] * np.eye(D) + 1e-9 * np.eye(D)
            for _ in range(3):
                dx = -np.linalg.solve(H + lam[:, None, None] * dg, g[..., None])[..., 0]
                new = clip(x + np.clip(dx, -6, 6) * scale); rn = res(new); cn = (rn ** 2).sum(1) / 2
                ok = cn < c; x[ok], r[ok], c[ok] = new[ok], rn[ok], cn[ok]
                lam = np.where(ok, lam / 4, lam * 5).clip(1e-6, 1e6)
                if ok.mean() > 0.6: break
        cov = np.linalg.inv(H + 0.05 * np.eye(D)) * scale * scale[:, None]
        return x, -c, cov
