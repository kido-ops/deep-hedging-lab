"""Match validation budgets, freeze sizes, disclose realized test overruns."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from dhlab.desk.budget import match
from dhlab.desk.inference import ROOT, load_general
from dhlab.desk.market import LEGS
from dhlab.desk.study import MODELS, dataset


def run_market(i):
    torch.set_num_threads(1)
    m = MODELS[i]
    doc = json.loads((ROOT / "desk.json").read_text())
    p = np.array(doc["params"])
    nets = load_general()
    out = {}
    for name, book in doc["books"].items():
        print(m, name, flush=True)
        out[name] = {}
        for label, sign in [("standard", 1), ("inverse", -1)]:
            legs = np.vstack([book, LEGS[-1]]) * [1, 1, 1, sign]
            out[name][label] = match(
                dataset(m, 5000, 84000 + i, p, legs=legs),
                dataset(m, 20000, 85000 + i, p, legs=legs),
                nets,
                86000 + i,
            )
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        out = dict(zip(MODELS, pool.map(run_market, range(len(MODELS))), strict=True))
    (ROOT / "budget.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
