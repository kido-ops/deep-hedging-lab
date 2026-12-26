"""Exploratory panel replay of past-US CVaR fits and frozen order execution stress."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from cvar_eval import SEEDS, es, paired, policy
from cvar_train import data
from seed_trace import panel

from dhlab.hedgers import rollout
from dhlab.markets import DT
from dhlab.metrics import hedge_pl
from dhlab.realdata import windows
from dhlab.walkforward import (
    MAIN_COST,
    VOL_WIDE,
    candidates,
    classical,
    fold_of,
    past,
    premium,
)


def financed_loss(s, u, rd, rf, half, delay):
    """PV before premium. Hold foreign units, transfer interest into domestic cash."""
    s = s.double()
    h = u[:, :-1].double()
    if delay:
        h = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
    t = torch.arange(h.size(1), dtype=s.dtype)
    disc = torch.exp(-rd * DT * t)
    trades = h.diff(prepend=torch.zeros_like(h[:, :1]))
    income = h * (s[:, 1:] * math.exp(rf * DT) - s[:, :-1] * math.exp(rd * DT))
    cost = half * s[:, :-1] * trades.abs()
    return (s[:, -1] - 100).relu() * math.exp(-rd * DT * h.size(1)) + (
        disc * (cost - income * math.exp(-rd * DT))
    ).sum(1)


def select(source):
    dates, level = source
    spot, q, st = windows(dates, level)
    choices = {}
    for f in ("1990", "2010"):
        m = past(dates, st, f)
        s, v = spot[m], q[m].clamp(*VOL_WIDE)

        def criterion(rule, s=s, v=v):
            u = rollout(classical(*rule, v), s, v, MAIN_COST)
            return es((-hedge_pl(s, u, MAIN_COST) / premium(v)).numpy())

        choices[f] = min(candidates(), key=criterion)
    return choices


@torch.no_grad()
def run(folder, source):
    torch.set_num_threads(2)
    choices = select(source)
    markets = list(panel(folder))
    st = markets[0][3]
    assert all(x[3] == st for x in markets)
    shape = len(markets), len(st)
    s = torch.cat([x[1] for x in markets])
    q = torch.cat([x[2] for x in markets])
    scale = premium(q).double()
    masks = {f: torch.tensor([fold_of(t) == f for t in st] * len(markets)) for f in choices}

    def positions(i=None):
        u = torch.empty_like(s)
        for f, m in masks.items():
            h = classical(*choices[f], q[m]) if i is None else policy(i, f)
            u[m] = rollout(h, s[m], q[m], MAIN_COST)
        return u

    ref = positions()
    total = torch.zeros_like(s, dtype=torch.float64)
    seeds = {}
    for i in SEEDS:
        u = positions(i)
        total += u
        seeds[i] = es((-hedge_pl(s, u, MAIN_COST) / scale).numpy())
    ensemble = total / len(SEEDS)
    cases = {}
    for name, params in {
        "base": (0, 0, 0.001, 0),
        "lag": (0, 0, 0.001, 1),
        "positive": (0.05, 0.02, 0.001, 0),
        "negative": (0.05, 0.08, 0.001, 0),
        "wide_lag": (0.05, 0.02, 0.002, 1),
    }.items():
        a, b = [(financed_loss(s, x, *params) / scale).numpy().reshape(shape) for x in (ref, ensemble)]
        cases[name] = {"classical": es(a), "ensemble": es(b), "saving": es(a) - es(b)}
        if name == "base":
            cases[name]["interval"] = paired(a, b, 60)
    return {
        "choices": choices,
        "seeds": seeds,
        "seed_sd": float(np.std(list(seeds.values()), ddof=1)),
        "cases": cases,
    }


if __name__ == "__main__":
    source = torch.load(sys.argv[2], weights_only=True) if len(sys.argv) > 2 else data()
    folder = sys.argv[1] if len(sys.argv) > 1 else None
    Path("results/cvar_fx.json").write_text(json.dumps(run(folder, source), indent=2, allow_nan=False) + "\n")
