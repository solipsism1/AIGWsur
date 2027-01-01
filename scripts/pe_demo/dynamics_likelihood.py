"""Appendix A likelihood with the dynamics surrogate (Sec. "dynamics") as the template.

Same signal, band, PSD, priors and sampled parameters as run_hmc_chains.py. ``level`` picks
the template: 0 is the flow-map network alone, 1 or 2 add that many refinements, "exact" is
NRSur7dq4 itself. Spins are converted to t = -4300 M with spin_table.py.

The signal file holds NRSur7dq4 modes cut where the orbital frequency corresponds to 25 Hz
and tapered over 192 samples, so templates are cut and tapered at the same frequency.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch

sys.path.append(os.getcwd())
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import yaml
from spin_table import OMEGA0, SpinTable
from src.dynamics.nrsur_torch import MODES
from src.dynamics.reference import state_at_frequency, to_reference_frame
from src.dynamics.surrogate import DynamicsSurrogate
from src.physics.swsh import SWSHProjector
from scipy.interpolate import CubicSpline

MODEL = "runs/flow_map_v1/model.pt"
INJ_NPZ, PSD_NPZ = "scripts/pe_demo/injection_true_modes.npz", "data/psd_weights_band.npz"
MTOT, FS, N, PEAK, TAPER = 50.0, 4096.0, 4544, 4352, 192      # the grid of src/data/mode_waveforms.py
MSEC = MTOT * 4.925490947641267e-6
AMP = MTOT * 1.476625038 / 3.0856775814913673e19              # r h / M -> strain at 1 Mpc


class DynamicsLikelihood:
    def __init__(self, nrsur, level=0, snr=25.0, signal="file"):
        self.sur = DynamicsSurrogate.load(MODEL, nrsur); self.level = level
        self.table = SpinTable(); self.dtype = torch.float64
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=self.dtype)
        self.t_const = T
        cfg = yaml.safe_load(open("config.modes_v1.yaml"))["data"]
        f = np.fft.rfftfreq(N, 1 / FS); band = (f >= cfg["f_lower"]) & (f <= cfg["f_final"])
        w = np.load(PSD_NPZ); assert np.allclose(w["freqs"], f[band], atol=1e-6)
        self.w2 = T(w["weights"]); self.freqs = T(f[band]); self.df = f[1]
        # strain on the model's uneven time nodes -> samples -> band-limited transform, as one matrix
        t = np.asarray(self.sur.t); grid = (np.arange(N) - PEAK) / FS / MSEC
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
        if signal == "exact":
            self.d = self._template(T(self.truth)[None], "exact")[0].detach()

    def inner(self, a, b):
        n = len(self.freqs)
        return 4 * self.df * ((a[..., :n] * b[..., :n] + a[..., n:] * b[..., n:]) * self.w2).sum(-1)

    def waveform(self, x, level):
        """Strain (B, 2000) on the model's time nodes, tapered, for (q, chi1z, chi2z, iota, .., phi)."""
        s = self.sur; start = self.table(x[:, :3])
        y = s.model.dynamics(start) if level == "exact" else s.dynamics(start, level)
        om = torch.full_like(x[:, 0], OMEGA0)
        modes = s.modes_from_dynamics(start, to_reference_frame(y, state_at_frequency(s.refiner, start[:, 0], y, om)))
        Y = self.swsh.forward(x[:, 3], x[:, 6]).to(modes.dtype)
        z = torch.einsum("bm,bmn->bn", Y, modes)
        h = np.cos(2 * self.psi) * z.real - np.sin(2 * self.psi) * z.imag
        with torch.no_grad():                                 # the cut moves by less than a sample per HMC step
            k = s.refiner._fits(start[:, 0], y[..., 4:])[..., 2]; tn = self.t_const(s.model.t)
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
            x[:, 5] = 0; h = self._template(self.t_const(x[:1]), "exact")[0]; n = len(self.freqs)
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

    def value(self, x, level=None):
        out, ok = np.full(len(x), -np.inf), self._usable(x)
        if ok.any():
            with torch.no_grad():
                out[ok] = self._ll(self.t_const(x[ok]), level).numpy()
        return out

    def grad(self, x):
        out, g, ok = np.full(len(x), -np.inf), np.zeros_like(x), self._usable(x)
        if ok.any():
            y = self.t_const(x[ok]).requires_grad_(); ll = self._ll(y); ll.sum().backward()
            out[ok], g[ok] = ll.detach().numpy(), y.grad.numpy()
        return out, g

    def find_starts(self, rng, n, lo, hi, scale, iterations=25):
        """Damped Gauss-Newton from prior draws; only tc uses the injected value, as its initial
        guess. Returns points, lnL and local covariances."""
        x = rng.uniform(lo, hi, (n, 7)); x[:, 5] = self.truth[5]; D = 7
        sw = (4 * self.df * self.w2).sqrt(); sw = torch.cat([sw, sw])

        def res(y):
            with torch.no_grad():
                return torch.cat([(self.d - self._template(self.t_const(c), self.level)) * sw
                                  for c in np.array_split(y, len(y) // 64 + 1)]).numpy()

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
