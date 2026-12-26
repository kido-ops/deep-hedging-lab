"""Inspect the original networks at the maximum-attribution transition."""

import json
import math
import sys
from pathlib import Path

import torch
from seed_trace import panel

from dhlab.diagnostics import Capped
from dhlab.hedgers import RV_CLIP, RV_LAMBDA, rollout
from dhlab.markets import DT
from dhlab.walkforward import fold_of, load


@torch.no_grad()
def run(folder):
    worst = json.loads(Path("results/seed_trace.json").read_text())["worst"][0]
    _, s, q, starts, dates = next(item for item in panel(folder) if item[0] == worst["code"])
    j = starts.index(worst["start"])
    s, q = s[j : j + 1], q[j : j + 1]
    k = dates.index(worst["largest_gap_day"]) - j - 1
    rv2 = q.square()
    for t in range(1, k + 1):
        rv2 = RV_LAMBDA * rv2 + (1 - RV_LAMBDA) * (s[:, t] / s[:, t - 1]).log().square() / DT
    lm = (s[:, k] / 100).log()
    tau = torch.full_like(q, (30 - k) * DT)
    args = lm, tau, q, torch.full_like(q, 0.001)
    results = []
    for i in range(3):
        net = load("limit", i, fold_of(starts[j]))
        u = rollout(Capped(net), s, q, 0.001)
        lo, hi = net.band(*args, rv=rv2.sqrt())
        prev = u[:, k - 1]
        results.append(
            {
                "lower": lo.item(),
                "upper": hi.item(),
                "prev": prev.item(),
                "held": u[:, k].item(),
                "neutral_rv": Capped(net).step(*args, prev, rv=q).item(),
                "no_inventory": Capped(net).step(*args, torch.zeros_like(prev), rv=rv2.sqrt()).item(),
            }
        )
    return {
        "decision": dates[j + k],
        "days_left": 30 - k,
        "spot": s[0, k].item(),
        "quote": q.item(),
        "rv": rv2.sqrt().item(),
        "standardized_lm": (lm / q / tau.sqrt()).item(),
        "log_ratio": math.log(rv2.sqrt().item() / q.item()),
        "clip": RV_CLIP,
        "seeds": results,
    }


if __name__ == "__main__":
    Path("results/seed_state.json").write_text(
        json.dumps(run(sys.argv[1] if len(sys.argv) > 1 else None), indent=2) + "\n"
    )
