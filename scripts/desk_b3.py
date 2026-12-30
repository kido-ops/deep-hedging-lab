"""Cross-sectional BOVA11 smile check. Publish only fitted aggregates."""

import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
from b3_options import read, valid

from dhlab.desk.market import svi


def call(s, k, t, r, v):
    disc = k * math.exp(-r * t)
    w = v * math.sqrt(t)
    d = math.log(s / disc) / w + w / 2
    return 0.5 * (
        s * math.erfc(-d / math.sqrt(2)) - disc * math.erfc((w - d) / math.sqrt(2))
    )


def implied(price, s, k, t, r):
    lo, hi = 0.01, 2.0
    if not call(s, k, t, r, lo) < price < call(s, k, t, r, hi):
        return None
    for _ in range(52):
        mid = (lo + hi) / 2
        if call(s, k, t, r, mid) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def fit_slice(x, y):
    # Profile a,b for fixed rho, centre and width.
    m, w, rho = [
        v.ravel()
        for v in np.meshgrid(
            np.linspace(-0.2, 0.2, 41),
            np.linspace(0.01, 0.4, 40),
            np.linspace(-0.95, 0.95, 39),
        )
    ]
    d = x[:, None] - m
    z = rho * d + np.hypot(d, w)
    centered = z - z.mean(0)
    b = ((y - y.mean())[:, None] * centered).sum(0) / (centered**2).sum(0)
    a = y.mean() - b * z.mean(0)
    ok = (b >= 0) & (b * (1 + abs(rho)) < 2) & (a + b * w * np.sqrt(1 - rho**2) > 0)
    err = ((a + b * z - y[:, None]) ** 2).mean(0)
    if not ok.any():
        raise ValueError("no admissible SVI fit")
    j = np.argmin(np.where(ok, err, np.inf))
    return [v[j] for v in [a, b, rho, m, w]]


def snapshot(spot, calls, rates, day):
    dates = sorted(spot)
    _, bid, ask = spot[day]
    if not valid(bid, ask):
        raise ValueError("missing ETF spread")
    s = (bid + ask) / 2
    r = 252 * math.log1p(rates[day])
    by = {}
    for (_, exp, k), (b, a, trades) in calls[day].items():
        if exp not in spot or not valid(b, a) or (a - b) > 0.3 * (a + b) / 2:
            continue
        days = dates.index(exp) - dates.index(day)
        if not 10 <= days <= 126:
            continue
        t = days / 252
        x = math.log(k / s) - r * t
        if abs(x) > 0.2:
            continue
        v = implied((a + b) / 2, s, k, t, r)
        if v is not None and (0.03 < v < 1):
            by.setdefault(days, {}).setdefault(x, []).append(v)
    slices = []
    for days, quotes in sorted(by.items()):
        if len(quotes) < 12:
            continue
        x = np.array(sorted(quotes))
        v = np.array([np.median(quotes[k]) for k in x])
        train = np.arange(len(x)) % 4 != 2
        t = days / 252
        p = fit_slice(x[train], v[train] ** 2 * t)
        pred = np.sqrt(svi(x, p) / t)

        def rmse(y, obs=v[~train]):
            return float(np.sqrt(np.mean((y - obs) ** 2)) * 100)

        slices.append(
            {
                "days": days,
                "fit": int(train.sum()),
                "hold": int((~train).sum()),
                "params": p,
                "lo": x.min(),
                "hi": x.max(),
                "rmse": rmse(pred[~train]),
                "flat": rmse(v[train].mean()),
            }
        )
    return {"date": str(day), "rate": r, "slices": slices}


if __name__ == "__main__":
    spot, calls, rates, hashes = read(Path(sys.argv[1]))
    snapshots = [
        snapshot(spot, calls, rates, dt.date(2025, m, d))
        for m, d in [(3, 31), (6, 30), (9, 30)]
    ]
    print([(s["date"], len(s["slices"])) for s in snapshots])
    Path("site/data/b3_svi.json").write_text(
        json.dumps(
            {"hashes": hashes, "snapshots": snapshots}, allow_nan=False, indent=2
        )
        + "\n"
    )
