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
├── runs/standalone_v2/           # Standalone network + benchmark results
├── runs/flow_map_v1/             # Earlier 12-step motion networks, scored with NRSur7dq4's mode fits
├── runs/representation_comparison/  # Which description is easiest to learn (paper Tables III, IV)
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

`src/dynamics/standalone.py` is a second, much more accurate surrogate of NRSur7dq4, made of
networks only. A chain of 24 small networks advances the binary's orbital phase, spins and
frame through 24 consecutive time segments; 202 very small networks turn the spins at 202 times into the
waveform modes of the co-orbital frame; the rest is a rotation. One 34 MB file holds all weights,
NRSur7dq4's data file and equations are not used at run time, and every step is differentiable.

Sky-averaged mismatch against NRSur7dq4 on the test of
[arXiv:2607.24960](https://arxiv.org/abs/2607.24960) (1,000 new binaries; 120 for the first row):

| Surrogate | 60 M☉, median / 99% | 120 M☉, median / 99% | 300 M☉, median / 99% |
|---|---|---|---|
| Direct-mode network (this repository, v1) | 3.2e-2 / 2.3e-1 | 4.1e-2 / 3.6e-1 | 4.2e-2 / 4.7e-1 |
| arXiv:2607.24960, as published | 8.0e-5 / 6.2e-4 | 1.3e-4 / 1.1e-3 | 1.7e-4 / 1.6e-3 |
| **Standalone network** | 8.3e-7 / 6.6e-6 | 1.6e-6 / 1.4e-5 | 2.8e-6 / 2.7e-5 |

On a 4-core CPU the standalone network takes about 17 ms for one waveform and 3.1 ms per
waveform in batches of 64. LALSimulation needs about 12 ms for one waveform on one core.

```python
import torch
from src.dynamics.standalone import NeuralSurrogate

sur = NeuralSurrogate.load("runs/standalone_v2/model.pt")       # device="cuda" for a GPU
# (q, χ1x, χ1y, χ1z, χ2x, χ2y, χ2z), spins at t = -4300 M, shape (batch, 7)
p = torch.tensor([[1.5, 0.1, 0.2, 0.3, 0.0, -0.1, 0.2]], dtype=torch.float64)
h = sur.modes(p)                       # r h_lm / M, shape (batch, 21, 2000), on sur.t
h = sur.modes(p, omega_ref=0.021)      # spins given at a reference frequency instead
```

`src/dynamics/surrogate.py` combines the motion networks with NRSur7dq4's own mode fits and, as an option,
corrects them with its rate equations; it needs the data file and serves as a reference.

Reproduce (every command also takes `--help`; `N=/path/to/NRSur7dq4_v1.0.h5`):

```bash
for s in 0 1 2 3; do python scripts/train_flow_map.py data --nrsur $N --out data/flow --seed $s; done
python scripts/train_flow_map.py train --nrsur $N --data data/flow --out runs/motion.pt --minutes 40 --chain 0.3
python scripts/train_mode_net.py --nrsur $N --data data/flow --files 1 --motion runs/motion.pt --out runs/standalone_v2/model.pt --minutes 10 --minutes-frequency 2
python scripts/eval_dynamics.py --model runs/standalone_v2/model.pt --nrsur $N --out runs/standalone_v2/eval.npz
python scripts/check_dynamics_gradients.py --model runs/standalone_v2/model.pt --nrsur $N
python scripts/bench_dynamics_speed.py --model runs/standalone_v2/model.pt --nrsur $N   # --device cuda
python scripts/compare_representations.py --help                                     # paper Table III
python scripts/compare_dynamics_targets.py --help                                    # paper Table IV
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
recovered with three templates: the direct-mode network, the standalone network, and
NRSur7dq4 itself:

```bash
python scripts/pe_demo/run_nuts.py                          # short Pyro NUTS chain, end-to-end demo
python scripts/pe_demo/run_hmc_chains.py --data true        # direct-mode network, 48 chains
python scripts/pe_demo/check_hmc.py --data true             # independent check, best-fit log-likelihoods

python scripts/pe_demo/run_hmc_chains.py --model standalone --warmup 105 --samples 160   # no NRSur7dq4 file needed

NRSUR=path/to/NRSur7dq4_v1.0.h5                             # Zenodo record 14999310
python scripts/pe_demo/check_standalone_pe.py --nrsur $NRSUR   # exact-template posterior and checks
python scripts/pe_demo/plot_corner.py                       # → paper/pe_corner.png
```

On a 4-core CPU `run_hmc_chains.py` takes 30 to 45 minutes with the direct-mode network and about 20
with the standalone network, and `check_standalone_pe.py` about 10. `--data surrogate` injects the direct-mode network's own
waveform instead (a weaker control than the exact template). `spin_table.npz` stores the
conversion of the sampled spins to the start of the standalone network's time grid, computed with that
network; `spin_table.py` rebuilds it in about 20 minutes on one core.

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
