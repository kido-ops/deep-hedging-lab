"""Exploratory transfer checks with frozen five-member policies."""

import json
from pathlib import Path

import torch
from challenge import adaptive
from cvar_eval import Market, es, hedge_pl, paired, policy, rollout
from matched import SEEDS

from dhlab.hedgers import BSDelta, WhalleyWilmott
from dhlab.jump_variance import targets

CASES = [
    ("merton", 0.20, 8),
    ("merton", 0.20, 4),
    ("merton", 0.20, 12),
    ("merton", 0.15, 8),
    ("merton", 0.30, 8),
    ("rbergomi", 0.20, None),
]


def group_position(s, vol, kind):
    units = []
    for seed in SEEDS:
        h = policy(seed, kind)
        units.append(torch.cat([rollout(h, b, vol, 0.001) for b in s.split(5000)]))
    return torch.stack(units).double().mean(0).float()


def group_loss(s, vol, kind):
    position = group_position(s, vol, kind)
    return -hedge_pl(s, position, 0.001).double().numpy()


def references(s, market, params):
    """Reuse paths. Only the projection centre knows the jump law."""
    for key, rule in (("delta", BSDelta()), ("ww", WhalleyWilmott())):
        yield key, rollout(rule, s, market.vol, 0.001)
    if market.model == "merton":
        yield "projection", adaptive(targets(s, market), params)
    elif market.model == "rbergomi":
        for key, rule in (
            ("rv_delta", BSDelta(use_rv=True)),
            ("rv_ww", WhalleyWilmott(use_rv=True)),
        ):
            yield key, rollout(rule, s, market.vol, 0.001)


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    params = json.loads(Path("results/challenge.json").read_text())["params"]
    rows = []
    for i, (model, vol, rate) in enumerate(CASES):
        seed = 916000 + i
        market = (
            Market(model, vol, jump_rate=rate)
            if rate is not None
            else Market(model, vol)
        )
        s = market.simulate(20000, generator_seed=seed)
        wide = group_loss(s, vol, "wide")
        special = group_loss(s, vol, "special")
        classical = {}
        for name, units in references(s, market, params):
            loss = -hedge_pl(s, units.float(), 0.001).double().numpy()
            classical[name] = {"score": es(loss), "saving": paired(loss, special)}
        rows.append(
            {
                "model": model,
                "vol": vol,
                "rate": rate,
                "seed": seed,
                "wide": es(wide),
                "special": es(special),
                "saving": paired(wide, special),
                "classical": classical,
            }
        )
    return {
        "projection_params": params,
        "paths_per_case": 20000,
        "fits": list(SEEDS),
        "rows": rows,
    }


if __name__ == "__main__":
    Path("results/transfer_stress.json").write_text(
        json.dumps(run(), indent=2, allow_nan=False) + "\n"
    )
