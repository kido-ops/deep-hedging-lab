"""Replay fixed budget selections on previously audited independent shock streams."""

import json

import numpy as np
import torch

from dhlab.desk.budget import size, targets
from dhlab.desk.inference import ROOT, load_general
from dhlab.desk.market import LEGS
from dhlab.desk.study import MODELS, dataset, evaluate, linear


def replay(d, nets, choices):
    u = targets(d, nets)
    out = {}
    for level, r in choices.items():
        b = r["Band"]
        positions = {k: size(u[k], r[k]["a"]) for k in ("Delta", "General")}
        positions["Band"] = linear(d, b["a"], 0, b["width"])
        out[level] = {}
        for key, pos in positions.items():
            stats, _ = evaluate(d, pos, None, 40)
            out[level][key] = {k: stats[k] for k in ("risk", "cost")}
    return out


def main():
    torch.set_num_threads(1)
    nets = load_general()
    doc = json.loads((ROOT / "desk.json").read_text())
    choices = json.loads((ROOT / "budget.json").read_text())
    seeds = {m: 362901 + i for i, m in enumerate(MODELS)}
    results = {}
    for market, seed in seeds.items():
        results[market] = {}
        for name, book in doc["books"].items():
            results[market][name] = {}
            for label, sign in [("standard", 1), ("inverse", -1)]:
                legs = np.vstack([book, LEGS[-1]]) * [1, 1, 1, sign]
                d = dataset(market, 20000, seed, np.array(doc["params"]), legs=legs)
                results[market][name][label] = replay(
                    d, nets, choices[market][name][label]
                )
    output = {"paths": 20000, "seeds": seeds, "markets": results}
    (ROOT / "retest.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
