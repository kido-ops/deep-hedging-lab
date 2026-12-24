"""Solve the Heston optimum (variance observed) for the study's costs; cache to results/heston_optimum.npz."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "src")
from dhlab.optimal import solve_heston  # noqa: E402

torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
out = {}
for cost in (0.0005, 0.001, 0.003):
    t = time.time()
    sol = solve_heston(cost)
    print(f"cost {cost}: price {sol.price:.4f} in {time.time() - t:.0f}s", flush=True)
    k = f"{cost:g}"
    out |= {f"price_{k}": sol.price, f"lower_{k}": sol.lower.astype(np.float32), f"upper_{k}": sol.upper.astype(np.float32)}
    out |= {"x": sol.x, "sv": sol.sv}
    np.savez_compressed("results/heston_optimum.npz", **out)
