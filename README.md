# AIGWsur — Differentiable Neural-Network Surrogate for NRSur7dq4

A fast, fully differentiable neural-network surrogate for the
[NRSur7dq4](https://arxiv.org/abs/1905.09300) precessing binary black-hole
waveform model. The network predicts all 21 inertial-frame spherical-harmonic
modes h_lm (l ≤ 4) over the 8-dimensional intrinsic parameter space
`λ = (q, χ₁ₓ, χ₁ᵧ, χ₁z, χ₂ₓ, χ₂ᵧ, χ₂z, ω₀)`; polarizations at any orientation
(ι, φ) follow from an analytic, differentiable spin-weighted spherical-harmonic
projection.

[![arXiv](https://img.shields.io/badge/arXiv-2608.09978-b31b1b.svg)](https://arxiv.org/abs/2608.09978)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Paper:** [_A fast, differentiable neural-network surrogate for precessing
binary black-hole waveforms_](https://arxiv.org/abs/2608.09978), B. Modrekiladze (2026), arXiv:2608.09978.
The `paper/` directory contains the current source, which is newer than the arXiv version.

This is step one of a two-step program. Matched filtering only finds signals
that the template bank already contains ("we will only see what we expect to
see"). A fast, differentiable surrogate frees the computational budget for step
two: learning the distribution of gravitational-wave signals from data alone,
without anchoring to a theoretical template (companion paper in preparation).

---

## Highlights

| Property | Value |
|---|---|
| Outputs | all 21 h_lm modes (l ≤ 4), both polarizations, any orientation |
| Architecture | shared RFF + ResNet trunk, per-mode linear heads (5.1 M params) |
| Compression | per-mode SVD, 3548 coefficients total |
| Training data | 6×10⁵ NRSur7dq4 waveforms (Sobol; q∈[1,4], \|χ\|≤0.8) |
| Fixed-orientation match | mean 0.975, median 0.988 |
| Orientation-averaged match | mean 0.940, median 0.975 |
| Strain amplitude ratio | median 0.98 (physical, no scale drift) |
| Speed | ~12 ms single waveform; ~3.5×10⁴ wf/s batched (~430× faster than direct evaluation) |
| Differentiable | yes — full 13-parameter Fisher matrix and NUTS/HMC sampling |

Trained weights (`runs/modes_m5_600k_ft/`) and the PSD weights used for match
fine-tuning and PE (`data/psd_weights_band.npz`) are included in this
repository. The per-mode SVD basis (66 MB) is attached to the
[v1.0 release](https://github.com/solipsism1/AIGWsur/releases/tag/v1.0) —
download it once before using the model:

```bash
curl -L -o data/mode_compressor_v1.h5 \
  https://github.com/solipsism1/AIGWsur/releases/download/v1.0/mode_compressor_v1.h5
```

---

## Repository layout

```
├── src/
│   ├── data/
│   │   ├── mode_waveforms.py     # TD mode generation + conditioning (PyCBC)
│   │   ├── mode_compression.py   # Per-mode SVD compressor
│   │   ├── mode_dataset.py       # Coefficient dataset
│   │   └── generate_waveforms.py # Legacy single-polarization data generation
│   ├── models/flow.py            # ModeResNetRegressor + build_model()
│   ├── dynamics/                 # Dynamics surrogate and batched NRSur7dq4 (PyTorch)
│   ├── physics/
│   │   ├── swsh.py               # Differentiable spin-weighted spherical harmonics
│   │   └── projection.py         # Differentiable coeffs → h₊(f), strain model
│   ├── training/                 # Training loop, schedulers
│   └── evaluation/               # PSD-weighted match evaluation
├── scripts/
│   ├── generate_mode_dataset.py  # Data generation (PyCBC/WSL env)
│   ├── train_modes.py            # Coefficient-space (Huber) pretraining
│   ├── finetune_modes_match.py   # PSD-weighted match fine-tuning (norm-anchored)
│   ├── eval_modes.py             # Match statistics + figures
│   ├── fisher_modes.py           # 13-parameter Fisher matrix via autodiff
│   ├── bench_modes_speed.py      # Latency / throughput benchmark
│   └── pe_demo/                  # parameter-recovery test (paper Appendix A)
├── paper/                        # Paper source
├── runs/modes_m5_600k_ft/        # Trained weights + eval artifacts
├── runs/dynamics_v1/             # Dynamics network + benchmark results
├── data/                         # SVD compressor + PSD weights
└── config.modes_v1.yaml          # Production config
```

---

## Setup

```bash
pip install -r requirements.txt
```

Two environments are involved:

- **PyTorch only** — inference, training, Fisher, PE demo. Any OS.
- **PyCBC + LALSuite** — data generation and match evaluation
  (`environment.pycbc-wsl.yml`; on Windows use WSL).

Everything in the PyCBC environment also needs the NRSur7dq4 data file from the
[LALSuite waveform data record](https://zenodo.org/records/14999310). Put
`NRSur7dq4_v1.0.h5` in a folder and point LAL to it (LALSuite releases that
predate the versioned file names look for `NRSur7dq4.h5` instead):

```bash
export LAL_DATA_PATH=/path/to/lal_data
```

Run all commands from the repository root.

### Reference-frequency pool

The paper's training and test points draw ω₀ from a fixed list of 22 values,
included as `data/reference_omega_pool.npy` (the `reference_omega_source_pool`
dataset of the original `waveforms_val.h5`). Scripts that generate waveforms use
it by default; `--omega-pool FILE` (`.h5` or `.npy`) selects another list.

---

## Quick start: generate waveforms with the pretrained model

```python
import torch, yaml
from src.physics.projection import load_torch_strain_model

cfg = yaml.safe_load(open("config.modes_v1.yaml"))
tsm, stats = load_torch_strain_model("runs/modes_m5_600k_ft", cfg)

# raw parameters λ = (q, χ1x, χ1y, χ1z, χ2x, χ2y, χ2z, ω0), shape (batch, 8)
params_raw = torch.tensor([[1.5, 0.1, 0.2, 0.3, 0.0, -0.1, 0.2, 0.015]])

# the network takes them normalized to [-1, 1]
pmin, pmax = torch.tensor(stats["param_min"]), torch.tensor(stats["param_max"])
params_norm = 2.0 * (params_raw - pmin) / (pmax - pmin + 1e-10) - 1.0

iota = torch.tensor([0.5]); phi = torch.tensor([0.0])
h_fd = tsm.strain_fd(params_norm, iota, phi)   # differentiable h₊(f)
```

Everything is differentiable end-to-end: gradients flow through the network,
the SVD decoder, and the SWSH projection, so `torch.func.jacfwd` /
`jacrev` give waveform derivatives for Fisher forecasts or gradient-based
samplers directly.

---

## Dynamics surrogate (higher accuracy)

`src/dynamics/` holds a second surrogate of NRSur7dq4. A network predicts the
orbital phase and the two spins; NRSur7dq4's own rate equations can then correct
that prediction, all time nodes at once; the modes follow from the model's fits.
It is a learned accelerator of the original solver, not a replacement for its
fits, so it needs the NRSur7dq4 data file at run time.

Sky-averaged mismatch against NRSur7dq4 on the test of
[arXiv:2607.24960](https://arxiv.org/abs/2607.24960) (1,000 new binaries; 120 for the first row):

| Surrogate | 60 M☉, median / 99% | 120 M☉, median / 99% | 300 M☉, median / 99% |
|---|---|---|---|
| Direct-mode network (this repository, v1) | 3.2e-2 / 2.3e-1 | 4.1e-2 / 3.6e-1 | 4.2e-2 / 4.7e-1 |
| arXiv:2607.24960, as published | 8.0e-5 / 6.2e-4 | 1.3e-4 / 1.1e-3 | 1.7e-4 / 1.6e-3 |
| Dynamics network alone | 2.7e-4 / 7.6e-3 | 4.2e-4 / 8.8e-3 | 6.1e-4 / 1.3e-2 |
| + 1 refinement | 7.2e-7 / 9.6e-4 | 1.9e-6 / 2.1e-3 | 4.7e-6 / 4.0e-3 |
| + 2 refinements | 3.2e-9 / 1.2e-5 | 8.4e-9 / 3.5e-5 | 2.4e-8 / 1.0e-4 |

Speed has been measured on a 4-core CPU only. For one waveform the surrogate with one
refinement takes 37 ms and exact stepping 86 ms; in batches of 64 exact stepping is
faster (5.6 ms against 16 ms per waveform). LALSimulation needs about 12 ms for one
waveform on one core, so on a CPU this surrogate brings accuracy and derivatives, not speed.

```python
import torch
from src.dynamics.surrogate import DynamicsSurrogate

sur = DynamicsSurrogate.load("runs/dynamics_v1/model.pt", "/path/to/NRSur7dq4_v1.0.h5")
# (q, χ1x, χ1y, χ1z, χ2x, χ2y, χ2z), spins at t = -4300 M, shape (batch, 7)
p = torch.tensor([[1.5, 0.1, 0.2, 0.3, 0.0, -0.1, 0.2]], dtype=torch.float64)
h = sur.modes(p, refinements=2)        # r h_lm / M, shape (batch, 21, 2000), on sur.t
h = sur.modes(p, refinements=2, omega_ref=0.021)   # spins given at a reference frequency instead
h_exact = sur.reference_modes(p)       # NRSur7dq4 itself, batched and differentiable
```

The shipped weights were trained on the same number of samples from a slightly different
spin distribution (half isotropic with extra weight on high spins, half the benchmark's), so
retraining with these commands gives similar but not identical numbers.

Reproduce (every command also takes `--help`; `N=/path/to/NRSur7dq4_v1.0.h5`):

```bash
for s in 0 1 2 3; do python scripts/train_dynamics.py data --nrsur $N --out data/dyn --seed $s; done
python scripts/train_dynamics.py train --data data/dyn --out runs/dynamics_v1/model.pt --minutes 25
python scripts/eval_dynamics.py --model runs/dynamics_v1/model.pt --nrsur $N --out runs/dynamics_v1/eval.npz
python scripts/check_dynamics_gradients.py --model runs/dynamics_v1/model.pt --nrsur $N
python scripts/bench_dynamics_speed.py --model runs/dynamics_v1/model.pt --nrsur $N   # --device cuda
python scripts/compare_representations.py --help                                     # paper Table III
python scripts/plot_benchmark.py                                                     # paper/benchmark_cdf.png
```

---

## Reproducing the paper pipeline

1. **Generate training data** (PyCBC env; the shipped SVD basis
   `data/mode_compressor_v1.h5` compresses each waveform on the fly):
   ```bash
   python scripts/generate_mode_dataset.py \
       --compressor data/mode_compressor_v1.h5 \
       --n-valid 600000 --out data/modes_ds.h5
   ```
   (To refit the SVD basis from scratch instead, see
   `scripts/generate_mode_cache.py`, `scripts/size_modes_from_cache.py`,
   and `scripts/fit_mode_compressors.py`.)
2. **Pretrain on coefficients** (Huber loss):
   ```bash
   python scripts/train_modes.py --config config.modes_v1.yaml \
       --train-data data/modes_ds.h5 --output-dir runs/my_run
   ```
3. **Match fine-tune** (PSD-weighted, norm-anchored):
   ```bash
   python scripts/finetune_modes_match.py --train-data data/modes_ds.h5 \
       --init runs/my_run/best_model.pt --output-dir runs/my_run_ft \
       --norm-weight 1.0
   ```
4. **Evaluate** (PyCBC env):
   ```bash
   python scripts/eval_modes.py --run runs/modes_m5_600k_ft \
       --config config.modes_v1.yaml --n-test 150 --seed 999 \
       --out-dir runs/my_eval
   ```
   (Without `--out-dir` the results overwrite the shipped ones in `RUN/eval/`.)
   The shipped `runs/modes_m5_600k_ft/eval/` contains the paper's evaluation
   arrays and summary (seed 999, n=150).
5. **Redraw the figures** into `paper/`. The first needs only the shipped arrays;
   the other two need the PyCBC env:
   ```bash
   python scripts/pe_demo/plot_mismatch_hist.py   # → paper/mismatch_hist.png
   python scripts/paper_figures.py                # → paper/hplus_whitened.png
   python scripts/pe_demo/fig_orientation.py      # → paper/hplus_orientation.png
   ```

---

## Fisher matrix

```bash
python scripts/fisher_modes.py --run runs/modes_m5_600k_ft --config config.modes_v1.yaml
```

Autodiff derivatives validated against finite differences (overlap ≥ 0.9999
for all 13 parameters).

---

## Parameter-estimation demo (paper Appendix A)

A true NRSur7dq4 signal (`scripts/pe_demo/injection_true_modes.npz`, zero noise, SNR 25)
recovered with three templates: the direct-mode network, the dynamics network without
refinement, and NRSur7dq4 itself:

```bash
python scripts/pe_demo/run_nuts.py                          # short Pyro NUTS chain, end-to-end demo
python scripts/pe_demo/run_hmc_chains.py --data true        # direct-mode network, 48 chains
python scripts/pe_demo/check_hmc.py --data true             # independent check, best-fit log-likelihoods

NRSUR=path/to/NRSur7dq4_v1.0.h5                             # Zenodo record 14999310
python scripts/pe_demo/run_hmc_chains.py --model dynamics --nrsur $NRSUR --warmup 90 --samples 160
python scripts/pe_demo/check_dynamics_pe.py --nrsur $NRSUR --is-draws 8000   # exact-template posterior and checks
python scripts/pe_demo/plot_corner.py                       # → paper/pe_corner.png
```

The `run_hmc_chains.py` runs take 30 to 45 minutes each on a 4-core CPU, and
`check_dynamics_pe.py` about 10. `--data surrogate` injects the direct-mode network's own
waveform instead (a weaker control than the exact template). `spin_table.npz` stores the
conversion of the sampled spins to the start of the model's time grid; `spin_table.py`
rebuilds it in about two minutes.

---

## Citation

```bibtex
@article{Modrekiladze:2026sur,
  author        = {Modrekiladze, Beka},
  title         = {A fast, differentiable neural-network surrogate for precessing binary black-hole waveforms},
  year          = {2026},
  eprint        = {2608.09978},
  archivePrefix = {arXiv},
  primaryClass  = {gr-qc}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Author

[Beka Modrekiladze](https://inspirehep.net/authors/1749389), DESY Hamburg · beka.modrekiladze@desy.de
