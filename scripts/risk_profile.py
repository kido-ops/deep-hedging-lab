"""Descriptive replay of two stress samples and two matched-budget samples."""

import json
from pathlib import Path

import numpy as np
import torch
from challenge import adaptive
from transfer_stress import group_position

from dhlab.hedgers import WhalleyWilmott, rollout
from dhlab.jump_variance import targets
from dhlab.markets import Market
from dhlab.metrics import cost_paid, hedge_pl

CASES = [
    ("merton", 916000, 20000),
    ("rbergomi", 916005, 20000),
    ("gbm", 840002, 50000),
    ("heston", 840003, 50000),
]


def tail(loss, percent):
    k = (percent * len(loss) + 99) // 100
    return float(np.partition(loss, -k)[-k:].mean())


def paired_intervals(losses, draws=2000):
    """Resample path indices together, then take each policy's own worst 1%."""
    names = list(losses)
    n = len(losses[names[0]])
    rng = np.random.default_rng(17523)

    def stats(x):
        return x.mean(), tail(x, 1)

    sample = np.empty((draws, len(names), 2))
    for i in range(draws):
        idx = rng.integers(0, n, n)
        for j, name in enumerate(names):
            sample[i, j] = stats(losses[name][idx])
    result = {}
    for ref in ("ww", "projection"):
        if ref not in losses:
            continue
        result[ref] = {}
        for key in ("wide", "special"):
            diff = sample[:, names.index(ref)] - sample[:, names.index(key)]
            point = np.subtract(stats(losses[ref]), stats(losses[key]))
            lo, hi = np.quantile(diff, [0.025, 0.975], axis=0)
            result[ref][key] = {
                metric: [point[i], lo[i], hi[i]]
                for i, metric in enumerate(("mean", "cvar99"))
            }
    return result


def summarize(loss, costs):
    return {
        "cost": float(costs.mean()),
        "mean": float(loss.mean()),
        "sd": float(loss.std(ddof=0)),
        "cvar95": tail(loss, 5),
        "cvar99": tail(loss, 1),
    }


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    output = {}
    for model, seed, n in CASES:
        s = Market(model, 0.2).simulate(n, generator_seed=seed)
        scores, losses = {}, {}
        units = {"ww": rollout(WhalleyWilmott(), s, 0.2, 0.001)}
        if model == "merton":
            params = json.loads(Path("results/challenge.json").read_text())["params"]
            units["projection"] = adaptive(
                targets(s, Market(model, 0.2)), params
            ).float()
        for key in ("wide", "special"):
            units[key] = group_position(s, 0.2, key)
        for key, u in units.items():
            loss = -hedge_pl(s, u, 0.001).double().numpy()
            losses[key] = loss
            scores[key] = summarize(loss, cost_paid(s, u, 0.001).numpy())
        output[model] = {
            "seed": seed,
            "paths": n,
            "scores": scores,
            "intervals": paired_intervals(losses),
        }
    return output


if __name__ == "__main__":
    Path("results/risk_profile.json").write_text(
        json.dumps(run(), indent=2, allow_nan=False) + "\n"
    )
