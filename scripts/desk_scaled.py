"""Per-book recalibration experiment. Standard and inverse use common shocks."""

import json

import numpy as np
import torch

from dhlab.desk.inference import ROOT, draws, interval, load_general
from dhlab.desk.market import LEGS
from dhlab.desk.study import MODELS, dataset, evaluate, linear, predictions


def calibrate(d):
    return min(
        (i / 20 for i in range(10, 31)),
        key=lambda a: evaluate(d, linear(d, a, 0), None, 40)[0]["risk"],
    )


def main():
    torch.set_num_threads(1)
    doc = json.loads((ROOT / "desk.json").read_text())
    p = np.array(doc["params"])
    nets = load_general()
    results = {}
    for i, m in enumerate(MODELS):
        results[m] = {}
        for name, book in doc["books"].items():
            results[m][name] = {}
            for label, sign in (("standard", 1), ("inverse", -1)):
                legs = np.vstack([book, LEGS[-1]]) * [1, 1, 1, sign]
                a = calibrate(dataset(m, 5000, 97000 + i, p, legs=legs))
                d = dataset(m, 20000, 98000 + i, p, legs=legs)
                positions = {
                    "Delta": linear(d, 1, 0),
                    "Scaled": linear(d, a, 0),
                    "General": predictions(d, nets).mean(0)[:, :, None],
                }
                stats, losses = {}, {}
                for k, u in positions.items():
                    stats[k], losses[k] = evaluate(d, u, None, 40)
                boot = draws({k: losses[k] for k in ("Scaled", "General")}, 128000 + i)
                gap = interval(
                    stats["Scaled"]["risk"] - stats["General"]["risk"],
                    boot["Scaled"] - boot["General"],
                )
                results[m][name][label] = {"a": a, "scores": stats, "gap": gap}
            print(m, name, flush=True)
    (ROOT / "scaled.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
