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


def isotonic(values, weights, floor):
    """Weighted least squares for ordered intercepts, one column per SVI shape.

    Use the min-max formula over contiguous weighted means. Few expiries per
    date make this convenient for vectorizing over thousands of candidates.
    A common lower bound clips the projection after pooling.
    """
    y = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(y) != len(w) or not len(y) or np.any(w <= 0):
        raise ValueError("positive weight per expiry required")
    w = w.reshape((-1,) + (1,) * (y.ndim - 1))
    result = []
    for j in range(len(y)):
        starts = []
        for i in range(j + 1):
            means = np.cumsum((w * y)[i:], axis=0) / np.cumsum(w[i:], axis=0)
            starts.append(means[j - i :].min(axis=0))
        result.append(np.maximum(floor, np.max(starts, axis=0)))
    return np.stack(result)


def joint_fit(samples):
    """One shape per date. Increasing offsets enforce calendar ordering."""
    if not samples:
        return []
    m, w, rho = [
        a.ravel()
        for a in np.meshgrid(
            np.linspace(-0.12, 0.12, 13),
            [0.01, 0.02, 0.04, 0.08, 0.16, 0.32],
            np.linspace(-0.95, 0.95, 21),
        )
    ]
    means = []
    xy = xx = 0
    for x, y in samples:
        dx = x[:, None] - m
        z = rho * dx + np.hypot(dx, w)
        means.append((z.mean(0), y.mean(), len(y)))
        centered = z - z.mean(0)
        xy = xy + ((y - y.mean())[:, None] * centered).sum(0)
        xx = xx + (centered**2).sum(0)
    best = np.inf
    for factor in np.linspace(0, 1, 21):
        b = np.maximum(0, xy / np.maximum(xx, 1e-18)) * factor
        B = b * (1 + abs(rho))
        # Sufficient conditions for positive density at all log strikes.
        floor = np.maximum(abs(m) * B, B**2 / np.maximum(1 - B**2 / 4, 1e-10)) + 1e-10
        offsets = isotonic(
            [y - b * z for z, y, _ in means], [n for _, _, n in means], floor
        )
        err = b * b * xx - 2 * b * xy
        for a, (z, y, n) in zip(offsets, means):
            err += n * (a + b * z - y) ** 2
        err[B >= 2] = np.inf
        i = err.argmin()
        if err[i] < best:
            best = err[i]
            params = [[a[i], b[i], rho[i], m[i], w[i]] for a in offsets]
    return params


def diagnostics(params):
    x = np.linspace(-0.2, 0.2, 2001)
    butterfly = calendar = 0
    previous = None
    for p in params:
        _, b, r, m, w = p
        v = svi(x, p)
        h = np.hypot(x - m, w)
        dv = b * (r + (x - m) / h)
        g = (
            (1 - x * dv / (2 * v)) ** 2
            - dv**2 * (1 / v + 0.25) / 4
            + b * w * w / (2 * h**3)
        )
        butterfly += int(g.min() < -1e-10)
        if previous is not None:
            calendar += int(np.any(v < previous - 1e-10))
        previous = v
    return {"butterfly": butterfly, "calendar": calendar}


def components(p, x):
    _, b, r, m, w = p
    h = np.hypot(x - m, w)
    return np.stack([svi(x, p), b * (r + (x - m) / h), b * w * w / h**3])


def flexible(samples, restricted, raw):
    """Mix total variances using a common daily weight selected on training data."""
    if not samples:
        return 0.0, {}
    x = np.linspace(-0.20, 0.20, 4001)
    base = np.stack([components(p, x) for p in restricted])
    other = np.stack([components(p, x) for p in raw])
    best = np.inf
    selected = None
    for j in range(51):
        a = j / 50
        v, dv, dd = np.moveaxis((1 - a) * base + a * other, 1, 0)
        if np.any(v <= 0) or np.any(np.diff(v, axis=0) < -1e-10):
            continue
        g = (1 - x * dv / (2 * v)) ** 2 - dv**2 * (1 / v + 0.25) / 4 + dd / 2
        if np.min(g) < -1e-10:
            continue
        err = sum(
            np.sum(((1 - a) * svi(z, r) + a * svi(z, u) - y) ** 2)
            for (z, y), r, u in zip(samples, restricted, raw)
        )
        if err < best:
            best = err
            selected = (
                a,
                {
                    "minDensityFactor": float(g.min()),
                    "minCalendarGap": float(np.diff(v, axis=0).min())
                    if len(v) > 1
                    else None,
                },
            )
    if selected is None:
        raise ValueError("no grid-admissible shape")
    return selected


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
    groups = []
    for days, quotes in sorted(by.items()):
        if len(quotes) < 12:
            continue
        x = np.array(sorted(quotes))
        v = np.array([np.median(quotes[k]) for k in x])
        train = np.arange(len(x)) % 4 != 2
        t = days / 252
        if not train[-1]:
            train[-1], train[-2] = True, False
        groups.append((days, x, v, train))
    samples = [(x[mask], v[mask] ** 2 * days / 252) for days, x, v, mask in groups]
    restricted = joint_fit(samples)
    raw = [fit_slice(x, y) for x, y in samples]
    alpha, check = flexible(samples, restricted, raw)
    for (days, x, v, train), p, old in zip(groups, restricted, raw):
        t = days / 252
        pred = np.sqrt(svi(x, p) / t)

        def rmse(y, obs=v[~train]):
            return float(np.sqrt(np.mean((y - obs) ** 2)) * 100)

        slices.append(
            {
                "days": days,
                "fit": int(train.sum()),
                "hold": int((~train).sum()),
                "params": p,
                "rawParams": old,
                "flex": rmse(
                    np.sqrt(
                        ((1 - alpha) * svi(x[~train], p) + alpha * svi(x[~train], old))
                        / t
                    )
                ),
                "raw": rmse(np.sqrt(svi(x[~train], old) / t)),
                "linear": rmse(np.interp(x[~train], x[train], v[train])),
                "lo": x.min(),
                "hi": x.max(),
                "rmse": rmse(pred[~train]),
                "flat": rmse(v[train].mean()),
            }
        )
    after = diagnostics(restricted)
    if any(after.values()):
        raise ValueError("shape failure")
    return {
        "date": str(day),
        "alpha": alpha,
        "grid": check,
        "rate": r,
        "slices": slices,
        "before": diagnostics(raw),
        "after": after,
    }


if __name__ == "__main__":
    spot, calls, rates, hashes = read(Path(sys.argv[1]))
    weekly = {}
    for day in sorted(spot):
        weekly.setdefault(day.isocalendar()[:2], day)
    dates = set(weekly.values())
    dates.update(dt.date(2025, m, d) for m, d in [(3, 31), (6, 30), (9, 30)])
    snapshots = []
    for day in sorted(dates):
        if day not in rates or not valid(*spot[day][1:]) or day not in calls:
            row = {"date": str(day), "slices": [], "reason": "missing input"}
        else:
            row = snapshot(spot, calls, rates, day)
        row["weekly"] = day in weekly.values()
        snapshots.append(row)
    print(len(snapshots), sum(bool(s["slices"]) for s in snapshots))
    Path("site/data/b3_svi.json").write_text(
        json.dumps(
            {"hashes": hashes, "snapshots": snapshots}, allow_nan=False, indent=2
        )
        + "\n"
    )
