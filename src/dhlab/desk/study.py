"""Conditional experiments on one option book. All positions chosen before returns."""

import numpy as np
import torch
from torch import nn

from .execution import realized
from .market import LEGS, _native, mark, shocks

MODELS = ("GBM", "Merton", "Heston")
LIMIT = 200.0
WIDTHS = (0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)
DEPTHS = (10, 40, 100)


def dataset(model, n, seed, p, sticky="moneyness", legs=LEGS):
    paths = _native.evolve(shocks(n, seed), model, 4)
    marks = mark(paths, p, sticky, legs)
    book = marks[:, :, :-1] * legs[None, None, :-1, 3, None]
    totals = book.sum(2)
    return {
        "spot": paths[:, :, 0],
        "option": marks[:, :, -1],
        "book": totals,
        "leg_delta": book[:, :-1, :, 1],
        "features": np.stack(
            [
                (paths[:, :-1, 0] - 100) / 5,
                paths[:, :-1, 1] / 0.2 - 1,
                totals[:, :-1, 1] / 100,
                totals[:, :-1, 2] / 10,
                totals[:, :-1, 3] / 1500,
                np.broadcast_to(
                    np.linspace(1, 0.1, paths.shape[1] - 1), paths[:, :-1, 0].shape
                ),
            ],
            axis=2,
        ),
    }


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 24), nn.Tanh(), nn.Linear(24, 2))

    def forward(self, x):
        prev = torch.zeros_like(x[:, 0, 0])
        path = []
        for a in x.unbind(1):
            adjustment, width = self.net(torch.cat([a, prev[:, None] / 100], 1)).unbind(
                1
            )
            target = -100 * a[:, 2] + 40 * adjustment.tanh()
            w = 15 * width.sigmoid()
            prev = prev.clamp(target - w, target + w).clamp(-LIMIT, LIMIT)
            path.append(prev)
        return torch.stack(path, 1)


def fit(params, seed=314):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = [
        dataset(m, 4096, 10000 + seed * 10 + i, params) for i, m in enumerate(MODELS)
    ]
    x, s, b = [
        torch.tensor(np.concatenate([r[key] for r in data]), dtype=torch.float32)
        for key in ("features", "spot", "book")
    ]
    net = Joint()
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(300):
        idx = rng.integers(len(x), size=512)
        u = net(x[idx])
        size = nn.functional.pad(u, (1, 1)).diff().abs()
        levels = torch.floor(size / 40)
        fee = 0.01 * (size + 20 * levels * (levels - 1) + (size - 40 * levels) * levels)
        loss = b[idx, 0, 0] - b[idx, -1, 0] - (u * s[idx].diff()).sum(1) + fee.sum(1)
        opt.zero_grad()
        loss.topk(26).values.mean().backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
    return net.eval()


def positions(d, net):
    delta = -d["leg_delta"]
    yield "Separate", delta, None
    target = delta.sum(2)
    for width in WIDTHS:
        prev = np.zeros(len(delta))
        path = []
        for value in target.T:
            prev = np.clip(prev, value - width, value + width).clip(-LIMIT, LIMIT)
            path.append(prev)
        yield (
            "Net delta" if not width else f"Band {width}",
            np.stack(path, 1)[:, :, None],
            None,
        )
    call = d["option"][:, :-1]
    vega = d["book"][:, :-1, 3]
    units = np.divide(
        -vega, call[:, :, 3], out=np.zeros_like(vega), where=call[:, :, 3] > 1e-6
    ).clip(-80, 80)
    yield (
        "Delta + vega",
        (target - units * call[:, :, 1]).clip(-LIMIT, LIMIT)[:, :, None],
        units[:, :, None],
    )
    with torch.no_grad():
        u = net(torch.as_tensor(d["features"], dtype=torch.float32)).double().numpy()
    yield "Joint net", u[:, :, None], None
    yield "Unhedged", np.zeros_like(target[:, :, None]), None


def score(d, u, v, depth):
    gain, cost, turn = realized(d["spot"], u, depth)
    if v is not None:
        opt, fees, _ = realized(d["option"][:, :, 0], v, depth / 2, 0.03)
        gain += opt
        cost += fees
    book = d["book"]
    loss = book[:, 0, 0] - book[:, -1, 0] - gain + cost
    n = (len(loss) + 19) // 20
    return {
        "cost": float(cost.mean()),
        "risk": float(np.partition(loss, -n)[-n:].mean()),
        "mean": float(loss.mean()),
        "turn": float(turn.mean()),
        "sd": float(loss.std()),
    }


def grid(d, net):
    out = {str(depth): {} for depth in DEPTHS}
    for label, u, v in positions(d, net):
        for depth in DEPTHS:
            out[str(depth)][label] = score(d, u, v, depth)
    return out


def frontier(rows):
    """All nondominated points in the finite menu, sorted by cost."""
    best = float("inf")
    labels = []
    for name in sorted(rows, key=lambda k: (rows[k]["cost"], rows[k]["risk"])):
        if rows[name]["risk"] < best:
            best = rows[name]["risk"]
            labels.append(name)
    return labels


def select(rows, budget):
    feasible = [k for k, x in rows.items() if x["cost"] <= budget]
    if not feasible:
        raise ValueError("no feasible strategy")
    return min(feasible, key=lambda k: (rows[k]["risk"], rows[k]["cost"]))
