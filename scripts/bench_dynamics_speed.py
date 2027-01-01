"""Time per waveform for the standalone network, and for versions that use NRSur7dq4's fits.

    python scripts/bench_dynamics_speed.py --model runs/standalone_v2/model.pt --nrsur NRSur7dq4_v1.0.h5
"""
import argparse
import os
import sys
import time

import torch

sys.path.append(os.getcwd())
from scripts.eval_dynamics import test_points  # noqa: E402
from src.dynamics.standalone import NeuralSurrogate  # noqa: E402
from src.dynamics.surrogate import DynamicsSurrogate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--nrsur", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--batches", type=int, nargs="+", default=[1, 64])
ap.add_argument("--repeat", type=int, default=5)
a = ap.parse_args()
net = NeuralSurrogate.load(a.model, a.device)
sur = DynamicsSurrogate(a.nrsur, net.motion, a.device)                # the same motion networks with the fits
print("device", a.device, "| threads", torch.get_num_threads(), "| milliseconds per waveform")
for n in a.batches:
    p = torch.as_tensor(test_points(n, 0), device=a.device)

    def clock(f):
        times = []
        for _ in range(a.repeat + 1):
            if a.device != "cpu":
                torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            if a.device != "cpu":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        return 1e3 * sorted(times[1:])[a.repeat // 2] / n            # median, first call dropped

    with torch.no_grad():
        y = net.motion(p)
        row = {"motion networks": lambda: net.motion(p), "mode networks": lambda: net.mode_net(p[:, 0], y),
               "STANDALONE": lambda: net.modes(p),
               "motion networks + fits": lambda: sur.modes(p, 0),
               "same + 1 refinement": lambda: sur.modes(p, 1),
               "exact stepping + fits": lambda: sur.reference_modes(p)}
        print(f"  batch {n:5d}  " + " | ".join(f"{k} {clock(f):.3f}" for k, f in row.items()), flush=True)
