"""Conditional experiments on option books. All positions chosen before returns."""

import numpy as np
import torch
from torch import nn

from .execution import option_fills, realized
from .market import LEGS, _native, bs, mark, shocks

MODELS = ("GBM", "Merton", "Heston")
LIMIT = 200.0
RAMP = 0.1  # normalized Greek exposure at which the narrow ramp saturates
WIDTHS = (0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)
DEPTHS = (10, 40, 100)


def dataset(
    model,
    n,
    seed,
    p,
    sticky="moneyness",
    legs=LEGS,
    *,
    evolve=_native.evolve,
    workers=4,
    pricing=bs,
):
    paths = evolve(shocks(n, seed), model, workers)
    marks = mark(paths, p, sticky, legs, pricing=pricing)
    book = marks[:, :, :-1] * legs[None, None, :-1, 3, None]
    totals = book.sum(2)
    bumped = []
    for bump in (-0.01, 0.01):
        shifted = paths.copy()
        shifted[:, :, 0] += bump
        bumped.append(
            mark(shifted, p, sticky, legs, pricing=pricing)[:, :, :-1, 0] @ legs[:-1, 3]
        )
    return {
        "smile": (bumped[1] - bumped[0])[:, :-1] / 0.02,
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
    def __init__(self, general=False):
        super().__init__()
        self.general = general
        self.net = nn.Sequential(nn.Linear(7, 24), nn.Tanh(), nn.Linear(24, 2))

    def step(self, a, prev):
        adjustment, width = self.net(torch.cat([a, prev[:, None] / 100], 1)).unbind(1)
        exposure = a[:, 2:5].abs().sum(1)
        scale = (exposure / (1.0 if self.general else RAMP)).clamp(max=1.0)
        target = -100 * a[:, 2] + 40 * scale * adjustment.tanh()
        w = 15 * scale * width.sigmoid()
        prev = prev.clamp(target - w, target + w).clamp(-LIMIT, LIMIT)
        return prev

    def forward(self, x):
        prev = torch.zeros_like(x[:, 0, 0])
        path = []
        for a in x.unbind(1):
            prev = self.step(a, prev)
            path.append(prev)
        return torch.stack(path, 1)


def fit(params, seed=314, sample=314, books=None, *, broad=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(sample)
    data = (
        [
            dataset(m, 4096, 10000 + sample * 10 + i, params)
            for i, m in enumerate(MODELS)
        ]
        if books is None
        else [
            dataset(m, 512, 200000 + sample * 1000 + i * 100 + j, params, legs=legs)
            for i, m in enumerate(MODELS)
            for j, legs in enumerate(books)
        ]
    )
    x, s, b = [
        torch.tensor(np.concatenate([r[key] for r in data]), dtype=torch.float32)
        for key in ("features", "spot", "book")
    ]
    net = Joint(general=(books is not None) if broad is None else broad)
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(300):
        # Each batch estimates one book's tail, so large books cannot occupy every tail.
        idx = (
            rng.integers(len(x), size=512)
            if books is None
            else rng.integers(len(data)) * 512 + rng.integers(512, size=512)
        )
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
    yield "Smile delta", -d["smile"].clip(-LIMIT, LIMIT)[:, :, None], None
    yield "Joint net", net[:, :, None], None
    yield "Unhedged", np.zeros_like(target[:, :, None]), None


def evaluate(d, u, v, depth):
    stats = {}
    if v is not None:
        mid = d["option"][:, :, 0]
        held, fees, partial, residual = option_fills(mid, v[:, :, 0], depth / 2)
        u = (-d["book"][:, :-1, 1] - held * d["option"][:, :-1, 1]).clip(-LIMIT, LIMIT)[
            :, :, None
        ]
        stats = {
            "partial": int(partial.sum()),
            "residual": int((abs(residual) > 1e-8).sum()),
        }
    gain, cost, turn = realized(d["spot"], u, depth)
    if v is not None:
        gain += (held * np.diff(mid, axis=1)).sum(1)
        cost += fees
    loss = d["book"][:, 0, 0] - d["book"][:, -1, 0] - gain + cost
    return {
        **stats,
        "cost": float(cost.mean()),
        "risk": tail(loss),
        "mean": float(loss.mean()),
        "turn": float(turn.mean()),
        "sd": float(loss.std()),
    }, loss


def tail(loss):
    n = (loss.shape[-1] + 19) // 20
    return np.partition(loss, -n, axis=-1)[..., -n:].mean(-1)


def linear(d, a, b, w=0):
    greeks = d["book"][:, :-1, 1:]
    exposure = np.abs(greeks / [100.0, 10.0, 1500.0]).sum(axis=2)
    active = np.minimum(1.0, exposure / RAMP)
    x = -a * d["book"][:, :-1, 1] + b * active
    if w:
        prev = np.zeros(len(x))
        for col, live in zip(x.T, active.T):
            prev = prev.clip(col - w * live, col + w * live).clip(-LIMIT, LIMIT)
            col[:] = prev
    return x.clip(-LIMIT, LIMIT)[:, :, None]


def tune(d):
    # Select the affine centre first, then its width, on validation only.
    def best(params):
        pools = {depth: [] for depth in DEPTHS}
        for z in params:
            u = linear(d, *z)
            for dep, entries in pools.items():
                stats, _ = evaluate(d, u, None, dep)
                entries.append((stats["risk"], stats["cost"], z))
        return {k: min(v)[2] for k, v in pools.items()}

    centers = best((i / 20, b, 0) for i in range(12, 29) for b in range(-16, 17, 2))
    return {
        dep: {
            "Linear": z,
            "Linear band": min(
                [(*z[:2], w) for w in WIDTHS[1:]],
                key=lambda p: evaluate(d, linear(d, *p), None, dep)[0]["risk"],
            ),
        }
        for dep, z in centers.items()
    }


def predictions(d, nets):
    with torch.no_grad():
        x = torch.as_tensor(d["features"], dtype=torch.float32)
        return np.stack([net(x).double().numpy() for net in nets])


def paired(losses, seed, draws=1000):
    rng = np.random.default_rng(seed)
    keys = list(losses)
    values = np.stack(list(losses.values()))
    # Pair path indices, then recompute each strategy's own worst 5%.
    sims = []
    for start in range(0, draws, 20):
        idx = rng.integers(
            values.shape[1], size=(min(20, draws - start), values.shape[1])
        )
        sims.append(np.stack([tail(row[idx]) for row in values]))
    sims = np.concatenate(sims, axis=1)
    base = keys.index("Joint net")
    return {
        k: [
            float(tail(values[i]) - tail(values[base])),
            *np.quantile(sims[i] - sims[base], [0.025, 0.975]).tolist(),
        ]
        for i, k in enumerate(keys)
        if i != base
    }


def compare(d, preds, dep, params, seed=None):
    menu = list(positions(d, preds.mean(0)))
    menu.extend((name, linear(d, *z), None) for name, z in params.items())
    results = {name: evaluate(d, u, v, dep) for name, u, v in menu}
    rows = {k: v[0] for k, v in results.items()}
    extras = {}
    if seed is not None:
        extras["fits"] = [
            evaluate(d, u[:, :, None], None, dep)[0]["risk"] for u in preds
        ]
        # Crossed training design. Resample initialization and data seeds separately.
        scores = np.asarray(extras["fits"]).reshape(5, 4)
        rng = np.random.default_rng(seed + 100)
        samples = scores[
            rng.integers(5, size=(5000, 5, 1)), rng.integers(4, size=(5000, 1, 4))
        ]
        extras["training"] = {
            "mean": float(scores.mean()),
            "median": float(np.median(scores)),
            "sd": float(scores.std(ddof=1)),
            "initMeans": scores.mean(1).tolist(),
            "dataMeans": scores.mean(0).tolist(),
            "meanInterval": np.quantile(samples.mean((1, 2)), [0.025, 0.975]).tolist(),
        }
        extras["ci"] = paired(
            {
                k: results[k][1]
                for k in (
                    "Joint net",
                    "Linear",
                    "Linear band",
                    "Smile delta",
                    "Net delta",
                    "Delta + vega",
                )
            },
            seed,
        )
    return rows, extras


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
