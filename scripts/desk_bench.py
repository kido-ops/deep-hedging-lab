"""Measure isolated processes, including the Python host in peak RSS."""

import json
import math
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from dhlab.desk.market import _native, numpy_paths, shocks


def torch_paths(z, model):
    import torch

    x, y, m, u = z.unbind(2)
    if model != "Heston":
        a = 0.024 if model == "Merton" else 0.04
        r = math.sqrt(a / 250) * x - 0.5 * a / 250
        if model == "Merton":
            r += -0.02 * m + 0.04 * m.sqrt() * u - 8 * math.expm1(-0.0192) / 250
        spot = 100 * torch.exp(torch.nn.functional.pad(r.cumsum(1), (1, 0)))
        return torch.stack([spot, torch.full_like(spot, 0.2)], dim=2).numpy()
    states = torch.empty((len(z), z.shape[1] + 1, 2), dtype=z.dtype)
    states[:, 0, 0] = 100
    states[:, 0, 1] = 0.2
    v = torch.full_like(x[:, 0], 0.04)
    for j in range(z.shape[1]):
        a = v.clamp_min(0)
        w = (a / 250).sqrt()
        states[:, j + 1, 0] = states[:, j, 0] * torch.exp(w * x[:, j] - 0.5 * a / 250)
        v += 4 * (0.04 - a) / 250 + 0.45 * w * (
            -0.7 * x[:, j] + math.sqrt(0.51) * y[:, j]
        )
        states[:, j + 1, 1] = v.clamp_min(0).sqrt()
    return states.numpy()


def run(name):
    z = shocks(50000, 911)
    if name == "torch":
        import torch

        torch.set_num_threads(1)
        tensor = torch.from_numpy(z)

        def evolve(m):
            return torch_paths(tensor, m)
    elif name == "numpy":

        def evolve(m):
            return numpy_paths(z, m)
    else:

        def evolve(m):
            return _native.evolve(z, m, int(name[-1]))

    results = {}
    for m in ("GBM", "Merton", "Heston"):
        evolve(m)
        times = []
        for _ in range(7):
            start = perf_counter()
            evolve(m)
            times.append((perf_counter() - start) * 1000)
        results[m] = round(float(np.median(times)), 3)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results["rss_mib"] = round(rss / (1048576 if sys.platform == "darwin" else 1024), 1)
    for m in ("GBM", "Merton", "Heston"):
        ref = numpy_paths(z, m)
        val = evolve(m)
        np.testing.assert_allclose(val, ref, rtol=1e-11, atol=1e-11)
        results[m + "_error"] = float(np.max(abs(val - ref)))
    return results


def benchmark():
    names = ("numpy", "torch", "cpp1", "cpp4")
    data = {
        name: json.loads(subprocess.check_output([sys.executable, __file__, name]))
        for name in names
    }
    return {
        "machine": platform.machine(),
        "paths": 50000,
        "steps": 10,
        "rss_mib": {n: data[n]["rss_mib"] for n in names},
        "median_ms": {
            m: {
                n + suffix: data[n][m + suffix]
                for n in names
                for suffix in ("", "_error")
            }
            for m in ("GBM", "Merton", "Heston")
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1])))
