"""Descriptive replay of two stress samples and two matched-budget samples."""

import json
from pathlib import Path

import numpy as np
import torch
from transfer_stress import group_position

from dhlab.hedgers import WhalleyWilmott, rollout
from dhlab.markets import Market
from dhlab.metrics import cost_paid, hedge_pl

CASES = [
    ("merton", 916000, 20000),
    ("rbergomi", 916005, 20000),
    ("gbm", 840002, 50000),
    ("heston", 840003, 50000),
]


def summarize(loss, costs):
    def tail(percent):
        k = (percent * len(loss) + 99) // 100
        return float(np.partition(loss, -k)[-k:].mean())

    return {
        "cost": float(costs.mean()),
        "mean": float(loss.mean()),
        "sd": float(loss.std(ddof=0)),
        "cvar95": tail(5),
        "cvar99": tail(1),
    }


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    output = {}
    for model, seed, n in CASES:
        s = Market(model, 0.2).simulate(n, generator_seed=seed)
        scores = {}
        for key in ("ww", "wide", "special"):
            u = (
                rollout(WhalleyWilmott(), s, 0.2, 0.001)
                if key == "ww"
                else group_position(s, 0.2, key)
            )
            loss = -hedge_pl(s, u, 0.001).double().numpy()
            scores[key] = summarize(loss, cost_paid(s, u, 0.001).numpy())
        output[model] = {"seed": seed, "paths": n, "scores": scores}
    return output


if __name__ == "__main__":
    Path("results/risk_profile.json").write_text(
        json.dumps(run(), indent=2, allow_nan=False) + "\n"
    )
