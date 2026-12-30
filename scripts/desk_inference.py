"""Conditional paired contrasts for the exploratory desk studies."""

import json
from pathlib import Path

import numpy as np
import torch

from dhlab.desk.study import Joint, tail

ROOT = Path("site/data")


def load_general():
    doc = json.loads((ROOT / "transfer_books.json").read_text())
    nets = []
    for weights in doc["weights"]:
        net = Joint(general=True)
        net.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
        nets.append(net.eval())
    return nets


def draws(losses, seed, n=1000):
    """Reset seed per book to preserve dependence across books within market."""
    rng = np.random.default_rng(seed)
    size = len(next(iter(losses.values())))
    stats = {k: [] for k in losses}
    for start in range(0, n, 20):
        idx = rng.integers(size, size=(min(20, n - start), size))
        for k, y in losses.items():
            stats[k].extend(tail(y[idx]))
    return {k: np.array(v) for k, v in stats.items()}


def interval(point, boot):
    return [float(point), *np.quantile(boot, [0.025, 0.975]).tolist()]


def contrast(scores, boot, a, b):
    """Positive percentage means b reduced CVaR relative to a."""
    if scores[a] <= 0 or np.any(boot[a] <= 0):
        raise ValueError("relative contrast requires positive baseline")
    return interval(100 * (1 - scores[b] / scores[a]), 100 * (1 - boot[b] / boot[a]))
