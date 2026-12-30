"""Run from repository root after building native/desk.cpp."""

import json
from pathlib import Path

import numpy as np
import torch
from desk_bench import benchmark

from dhlab.desk.execution import passive_experiment, replay
from dhlab.desk.market import (
    LEGS,
    STRIKES,
    TENORS,
    bs,
    calibrate,
    diagnostics,
)
from dhlab.desk.study import MODELS, dataset, fit, frontier, grid, select


def main():
    torch.set_num_threads(1)
    params, quotes, fitted = calibrate()
    checks = diagnostics(params)
    if any(checks.values()):
        raise ValueError(checks)
    net = fit(params)
    raw = {
        "params": params.tolist(),
        "quotes": quotes.tolist(),
        "fitted": fitted.tolist(),
        "checks": checks,
        "strikes": STRIKES.tolist(),
        "tenors": TENORS.tolist(),
        "legs": LEGS[:-1].tolist(),
        "benchmark": benchmark(),
        "cases": {},
        "fills": {},
        "weights": {k: v.tolist() for k, v in net.state_dict().items()},
    }
    raw["passive"] = {}
    for depth in (10, 40, 100):
        raw["passive"][depth] = {
            lag: passive_experiment(depth, lag) for lag in (0, 3, 8)
        }
        raw["fills"][depth] = {
            size: replay(size, depth) for size in (10, 25, 50, 100, 150, 200)
        }
    for i, model in enumerate(MODELS):
        for sticky in ("moneyness", "strike"):
            valid = grid(dataset(model, 5000, 72000 + i, params, sticky), net)
            d = dataset(model, 20000, 73000 + i, params, sticky)
            test = grid(d, net)
            rows = {}
            for depth, scores in valid.items():
                rows[depth] = {
                    "validation": scores,
                    "test": test[depth],
                    "frontier": frontier(scores),
                    "choices": {
                        str(b): select(scores, b) for b in (0, 0.5, 1, 2, 4, 8, 16, 32)
                    },
                }
            raw["cases"][model + "-" + sticky] = rows
            print(model, sticky, rows["40"]["frontier"], flush=True)
    raw["greeks"] = d["book"][0, 0].tolist()
    raw["stress"] = []
    raw["legStress"] = []
    for spot in (85, 95, 100, 105, 115):
        for shift in (-0.05, 0, 0.05):
            side, k, days, qty = LEGS[:-1].T
            iv = np.array(
                [
                    np.sqrt(
                        np.interp(strike, STRIKES, fitted[list(TENORS).index(day)]) ** 2
                    )
                    for strike, day in zip(k, days)
                ]
            )
            per_leg = bs(spot, k, days / 250, iv + shift, side)
            raw["legStress"].append(per_leg.tolist())
            value = qty @ per_leg
            raw["stress"].append([spot, shift, *value.tolist()])
    dest = Path("site/data/desk.json")
    dest.write_text(json.dumps(raw, allow_nan=False, separators=(",", ":")) + "\n")
    print(raw["benchmark"], raw["greeks"])


if __name__ == "__main__":
    main()
