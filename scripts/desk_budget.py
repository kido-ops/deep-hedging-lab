"""Match validation budgets, freeze sizes, disclose realized test overruns."""

import json

import numpy as np
import torch
from desk_inference import ROOT, draws, interval, load_general

from dhlab.desk.market import LEGS
from dhlab.desk.study import LIMIT, MODELS, dataset, evaluate, linear, predictions


def targets(d, nets):
    return {
        "Delta": linear(d, 1, 0),
        "General": predictions(d, nets).mean(0)[:, :, None],
    }


def size(u, a):
    return np.clip(a * u, -LIMIT, LIMIT)


def select(grid, cap):
    return min(
        (a for a in grid if grid[a]["cost"] <= cap), key=lambda a: grid[a]["risk"]
    )


def match(train, test, nets, seed):
    grid = {
        k: {j / 20: evaluate(train, size(u, j / 20), None, 40)[0] for j in range(31)}
        for k, u in targets(train, nets).items()
    }
    fixed = targets(test, nets)
    out = {}
    for pct in (50, 75, 100):
        cap = grid["Delta"][1]["cost"] * (pct / 100)
        row = {"cap": cap}
        losses = {}
        for k, u in fixed.items():
            a = select(grid[k], cap)
            stats, losses[k] = evaluate(test, size(u, a), None, 40)
            row[k] = {
                "a": a,
                "validation": grid[k][a]["cost"],
                "cost": stats["cost"],
                "risk": stats["risk"],
            }
        boot = draws(losses, seed)
        row["gap"] = interval(
            row["Delta"]["risk"] - row["General"]["risk"],
            boot["Delta"] - boot["General"],
        )
        out[pct] = row
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = json.loads((ROOT / "desk.json").read_text())
    p = np.array(doc["params"])
    nets = load_general()
    out = {}
    for i, m in enumerate(MODELS):
        out[m] = {}
        for name, book in doc["books"].items():
            print(m, name, flush=True)
            out[m][name] = {}
            for label, sign in [("standard", 1), ("inverse", -1)]:
                legs = np.vstack([book, LEGS[-1]]) * [1, 1, 1, sign]
                out[m][name][label] = match(
                    dataset(m, 5000, 84000 + i, p, legs=legs),
                    dataset(m, 20000, 85000 + i, p, legs=legs),
                    nets,
                    86000 + i,
                )
    (ROOT / "budget.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
