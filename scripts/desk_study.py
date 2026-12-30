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
from dhlab.desk.study import (
    DEPTHS,
    MODELS,
    compare,
    dataset,
    fit,
    frontier,
    predictions,
    select,
    tune,
)


def main():
    torch.set_num_threads(1)
    params, quotes, fitted = calibrate()
    checks = diagnostics(params)
    if any(checks.values()):
        raise ValueError(checks)
    seeds = [(a, b) for a in range(320, 325) for b in range(340, 344)]
    nets = [fit(params, *pair) for pair in seeds]
    print("trained", flush=True)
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
        "seeds": seeds,
        "weights": [
            {k: v.tolist() for k, v in net.state_dict().items()} for net in nets
        ],
        "transfer": {},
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
            valid = dataset(model, 5000, 82000 + i, params, sticky)
            cfg = tune(valid)
            vp = predictions(valid, nets)
            d = dataset(model, 20000, 83000 + i, params, sticky)
            tp = predictions(d, nets)
            rows = {}
            for dep in DEPTHS:
                scores, _ = compare(valid, vp, dep, cfg[dep])
                test, extra = compare(d, tp, dep, cfg[dep], 9100 + i)
                rows[str(dep)] = {
                    **extra,
                    "params": cfg[dep],
                    "validation": scores,
                    "test": test,
                    "frontier": frontier(scores),
                    "choices": {
                        str(b): select(scores, b) for b in (0, 0.5, 1, 2, 4, 8, 16, 32)
                    },
                }
            raw["cases"][model + "-" + sticky] = rows
            print(model, sticky, rows["40"]["frontier"], flush=True)
    books = {
        "Short straddle": [[1, 100, 30, -50], [-1, 100, 30, -50]],
        "Iron condor": [
            [-1, 90, 30, 50],
            [-1, 95, 30, -50],
            [1, 105, 30, -50],
            [1, 110, 30, 50],
        ],
        "Calendar": [[1, 100, 30, -60], [1, 100, 90, 60]],
        "Butterfly": [[1, 95, 60, 50], [1, 100, 60, -100], [1, 105, 60, 50]],
        "Half size": (LEGS[:-1] * [1, 1, 1, 0.5]).tolist(),
        "Double size": (LEGS[:-1] * [1, 1, 1, 2]).tolist(),
    }
    raw["books"] = books
    for i, model in enumerate(MODELS):
        raw["transfer"][model] = {}
        cfg = raw["cases"][model + "-moneyness"]["40"]["params"]
        for name, book in books.items():
            legs = np.vstack([book, LEGS[-1]])
            sample = dataset(model, 20000, 84000 + i, params, legs=legs)
            results, extra = compare(
                sample, predictions(sample, nets), 40, cfg, 9200 + i
            )
            raw["transfer"][model][name] = {"test": results, **extra}
            print(model, name, flush=True)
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
