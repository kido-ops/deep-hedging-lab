"""Snapshot execution. Each side has D units per level at h + j*tick from mid."""

import numpy as np

from ._native import Book


def sweep(size, depth, half=0.01, tick=0.01):
    """Exact cost versus mid for an aggressive order on the uniform ladder."""
    if depth <= 0 or tick <= 0 or np.any(half < 0):
        raise ValueError("invalid ladder")
    q = np.abs(size)
    n = np.floor(q / depth)
    return q * half + tick * (depth * n * (n - 1) / 2 + (q - depth * n) * n)


def replay(quantity, depth, half_ticks=1):
    """Match against two resting orders per level in price-time order."""
    if (
        depth <= 0
        or half_ticks < 1
        or abs(quantity) > 10000
        or not np.isfinite(quantity)
    ):
        raise ValueError("invalid replay")
    mid = 10000
    book = Book()
    for j in range(int(abs(quantity) / depth) + 1):
        for buy in (True, False):
            price = mid + (-1 if buy else 1) * (half_ticks + j)
            for share in (0.4, 0.6):
                book.submit(buy, depth * share, price, False)
    if quantity == 0:
        return []
    _, left, fills = book.submit(quantity > 0, abs(quantity))
    if left > 1e-9:
        raise RuntimeError("unfilled sweep")
    return [{"id": i, "offset": price - mid, "size": size} for i, price, size in fills]


def trade(positions):
    """From flat through close, along axis 1."""
    zero = np.zeros_like(positions[:, :1])
    return np.diff(positions, axis=1, prepend=zero, append=zero)


def realized(marks, positions, depth, half=0.01):
    """Independent legs consume the same side together before each refill."""
    orders = trade(positions)
    cost = sweep(orders.clip(min=0).sum(2), depth, half) + sweep(
        (-orders).clip(min=0).sum(2), depth, half
    )
    gain = (positions.sum(2) * np.diff(marks, axis=1)).sum(1)
    return gain, cost.sum(1), abs(orders).sum((1, 2))


def passive_experiment(depth, latency, n=2000, seed=654):
    """A buyer joins the bid or crosses immediately. Complete any remainder at step 20."""
    if depth <= 0 or latency not in (0, 3, 8):
        raise ValueError("invalid experiment")
    rng = np.random.default_rng(seed)
    events = rng.uniform(size=(n, 20))
    sizes = rng.integers(1, 13, size=events.shape)
    # Same event tape across delays and queue depths. Prices in cents.
    paid, filled, waits = [], [], []
    for tape, quantities in zip(events, sizes):
        book = Book()
        ahead = book.submit(True, depth, 9999, False)[0]
        book.submit(True, 1000, 9998, False)
        book.submit(False, 1000, 10001, False)
        mine = None
        cash = 0.0
        done = 0.0
        for j, (u, qty) in enumerate(zip(tape, quantities)):
            if j == latency:
                mine = book.submit(True, 25, 9999, False)[0]
            if u < 0.44:
                trades = book.submit(False, float(qty))[2]
                for maker, price, size in trades:
                    if maker == mine:
                        cash += price * size
                        done += size
                        waits.extend([j + 1] * int(size))
            elif u < 0.51:
                book.cancel(ahead)
            elif u < 0.8:
                book.submit(True, float(qty), 9999, False)
            else:
                book.submit(True, float(qty))
        if done < 25:
            book.cancel(mine)
            cash += sum(px * size for _, px, size in book.submit(True, 25 - done)[2])
        paid.append((cash - 25 * 10000) / 100)
        filled.append(done)
    filled = np.array(filled)
    return {
        "fill_fraction": float(filled.mean() / 25),
        "complete": float(np.mean(filled == 25)),
        "zero": float(np.mean(filled == 0)),
        "mean_cost": float(np.mean(paid)),
        "mean_fill_event": float(np.mean(waits)) if waits else None,
    }


def option_fills(mid, target, depth):
    """Round quotes out to cents. Carry unfilled sells and mark terminal inventory."""
    if depth <= 0 or np.any(mid < 0) or not np.isfinite(mid).all():
        raise ValueError("invalid option ladder")
    bid = np.floor(100 * mid + 1e-10) - 3
    ask = np.ceil(100 * mid - 1e-10) + 3
    pos = np.zeros(len(mid))
    fee = np.zeros_like(pos)
    partial = np.zeros(len(pos), bool)
    path = []
    for t in range(mid.shape[1]):
        wanted = target[:, t] if t < target.shape[1] else 0.0
        order = wanted - pos
        filled = np.maximum(order, -depth * np.maximum(bid[:, t], 0))
        partial |= filled > order + 1e-10
        half = np.where(
            filled > 0, ask[:, t] / 100 - mid[:, t], mid[:, t] - bid[:, t] / 100
        )
        fee += sweep(filled, depth, half)
        pos = pos + filled
        path.append(pos)
    return np.stack(path[:-1], 1), fee, partial, pos
