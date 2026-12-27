"""Local throughput diagnostic, no inference about venue latency."""

import json
import platform
import statistics
from pathlib import Path
from time import perf_counter

import torch
from challenge import adaptive
from cvar_eval import BSDelta, Market, WhalleyWilmott, policy, rollout, targets


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    s = Market("merton").simulate(512, generator_seed=840004)
    p = json.loads(Path("results/challenge.json").read_text())["params"]
    nets = [policy(i) for i in range(100, 120)]

    def trade(h):
        return rollout(h, s, 0.2, 0.001)

    def measure(fn, n=7):
        fn()
        times = []
        for _ in range(n):
            start = perf_counter()
            fn()
            times.append(1000 * (perf_counter() - start))
        return statistics.median(times)

    t = targets(s)
    ms = {
        "delta": measure(lambda: trade(BSDelta())),
        "ww": measure(lambda: trade(WhalleyWilmott())),
        "projection_grid_and_lookup": measure(lambda: targets(s), 3),
        "adaptive_given_targets": measure(lambda: adaptive(t, p)),
    }
    for n in (1, 5, 20):
        ms[str(n)] = measure(lambda n=n: sum(trade(h) for h in nets[:n]) / n)
    return {
        "ms": ms,
        "paths": len(s),
        "steps": s.shape[1] - 1,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "arch": platform.machine(),
        "os": platform.system(),
    }


if __name__ == "__main__":
    Path("results/timing.json").write_text(json.dumps(run(), indent=2) + "\n")
