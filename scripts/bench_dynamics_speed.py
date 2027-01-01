"""Time per waveform for the stages of the dynamics surrogate, and for exact stepping.

    python scripts/bench_dynamics_speed.py --model runs/flow_map_v1/model.pt --nrsur NRSur7dq4_v1.0.h5
"""
import argparse
import os
import sys
import time

import torch

sys.path.append(os.getcwd())
from scripts.eval_dynamics import test_points  # noqa: E402
from src.dynamics.surrogate import DynamicsSurrogate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--nrsur", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--batches", type=int, nargs="+", default=[1, 64])
ap.add_argument("--repeat", type=int, default=5)
a = ap.parse_args()
sur = DynamicsSurrogate.load(a.model, a.nrsur, a.device)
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
        u = sur.predict_dynamics(p)
        y = sur.dynamics(p, 0)
        row = {"exact stepping": lambda: sur.model.dynamics(p), "network": lambda: sur.predict_dynamics(p),
               "one refinement": lambda: sur.refiner.refine(p, u, 1), "frame": lambda: sur.refiner.frame(p, u, 3),
               "modes": lambda: sur.modes_from_dynamics(p, y),
               "total exact": lambda: sur.reference_modes(p), "total network": lambda: sur.modes(p, 0),
               "total 1 refinement": lambda: sur.modes(p, 1)}
        print(f"  batch {n:5d}  " + " | ".join(f"{k} {clock(f):.3f}" for k, f in row.items()), flush=True)
