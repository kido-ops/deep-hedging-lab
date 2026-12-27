"""Exploratory transfer checks with frozen five-member policies."""

import json
from pathlib import Path

import torch
from cvar_eval import Market, es, hedge_pl, paired, policy, rollout
from matched import SEEDS

CASES = [
    ("merton", 0.20, 8),
    ("merton", 0.20, 4),
    ("merton", 0.20, 12),
    ("merton", 0.15, 8),
    ("merton", 0.30, 8),
    ("rbergomi", 0.20, None),
]


def group_loss(s, vol, kind):
    units = []
    for seed in SEEDS:
        h = policy(seed, kind)
        units.append(torch.cat([rollout(h, b, vol, 0.001) for b in s.split(5000)]))
    position = torch.stack(units).double().mean(0).float()
    return -hedge_pl(s, position, 0.001).double().numpy()


@torch.no_grad()
def run():
    torch.set_num_threads(1)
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
        rows.append(
            {
                "model": model,
                "vol": vol,
                "rate": rate,
                "seed": seed,
                "wide": es(wide),
                "special": es(special),
                "saving": paired(wide, special),
            }
        )
    return {"paths_per_case": 20000, "fits": list(SEEDS), "rows": rows}


if __name__ == "__main__":
    Path("results/transfer_stress.json").write_text(
        json.dumps(run(), indent=2, allow_nan=False) + "\n"
    )
