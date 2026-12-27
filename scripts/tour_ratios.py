"""Paired ratios on original paths, recalculating the denominator in every draw."""

import json
from pathlib import Path

import torch

from dhlab.study import (
    MODELS,
    SEEDS,
    Boot,
    BSDelta,
    Market,
    Run,
    WhalleyWilmott,
    load_net,
)


def relative(a, b):
    if (a <= 0).any():
        raise ValueError("nonpositive reference")
    return 1 - b / a


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    data = {}
    for i, m in enumerate(MODELS):
        s = Market(m).simulate(100000, generator_seed=1000 + 10 * i)
        nets = {f"nn{k}": load_net(m, k) for k in SEEDS}
        pl = Run(s, dict(ww=WhalleyWilmott(), delta=BSDelta(), **nets), 0.2, 0.001).pl
        boot = Boot(pl, stats=("entropic",), seed=11 + i, n_boot=2000)
        b, y = boot._get(list(nets), "entropic")
        data[m] = {}
        for name in ("ww", "delta"):
            a, x = boot._get(name, "entropic")
            data[m][name] = [
                1 - b / a,
                *torch.quantile(
                    relative(x.double(), y.double()),
                    torch.tensor([0.025, 0.975], dtype=torch.float64),
                ).tolist(),
            ]
    return data


if __name__ == "__main__":
    Path("results/tour_ratios.json").write_text(
        json.dumps(run(), indent=2, allow_nan=False) + "\n"
    )
