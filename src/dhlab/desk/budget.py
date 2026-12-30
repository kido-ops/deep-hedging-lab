"""Choose positions under a common validation cost cap and score on paired paths."""

import numpy as np

from .inference import draws, interval
from .study import LIMIT, WIDTHS, evaluate, linear, predictions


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
    bands = {
        (a, w): evaluate(train, linear(train, a, 0, w), None, 40)[0]
        for a in grid["Delta"]
        for w in WIDTHS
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
        a, w = select(bands, cap)
        stats, losses["Band"] = evaluate(test, linear(test, a, 0, w), None, 40)
        row["Band"] = {
            "a": a,
            "width": w,
            "validation": bands[a, w]["cost"],
            "cost": stats["cost"],
            "risk": stats["risk"],
        }
        boot = draws(losses, seed)
        row["gap"] = interval(
            row["Delta"]["risk"] - row["General"]["risk"],
            boot["Delta"] - boot["General"],
        )
        row["bandGap"] = interval(
            row["Band"]["risk"] - row["General"]["risk"], boot["Band"] - boot["General"]
        )
        out[pct] = row
    return out
