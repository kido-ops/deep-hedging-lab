"""Executed-state policies and time-ordered rule selection."""

import numpy as np
import torch

from .study import tail


@torch.no_grad()
def feedback(signals, nets, quotes, whole=False, virtual=False, *, tradable):
    held = torch.zeros(1)
    result = []
    for t, a in enumerate(torch.tensor(signals, dtype=torch.float32)):
        if virtual or tradable(*quotes[t][1:]):
            held = torch.stack([net.step(a[None, :], held) for net in nets]).mean(0)
            if whole:
                held = held.round()
        result.append(held.item())
    return result


def band(delta, quotes, a, w, *, tradable):
    held = 0.0
    path = []
    for t, d in enumerate(delta):
        if tradable(*quotes[t][1:]):
            held = min(max(held, a * d - w), a * d + w)
        path.append(held)
    return path


def pick(rows, day, grid, window=None):
    done = [r for r in rows if r["end"] < day]
    if window is not None:
        if window < 1 or len(done) < window:
            raise ValueError("insufficient closed positions")
        done = done[-window:]
    elif len(done) < 60:
        return (1, 0)
    return min(
        grid, key=lambda key: tail(np.array([r["candidates"][key][0] for r in done]))
    )
