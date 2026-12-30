"""Frozen policy transfer to overlapping, prior-selected BOVA11 call spreads."""

import itertools
import json
import math
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from b3_options import read, valid
from desk_b3 import implied

from dhlab.desk import calibration
from dhlab.desk.calibration import pick
from dhlab.desk.inference import ROOT, interval, load_general, tail_conventions
from dhlab.desk.market import bs
from dhlab.desk.study import predictions, tail


def choose(chain, ref, idx, j):
    """Sell near ATM and buy a higher strike of the same expiry."""
    eligible = {}
    for key, (b, a, n) in chain.items():
        _, expiry, _k = key
        if not (
            10 <= idx.get(expiry, -100) - j <= 24
            and valid(b, a)
            and n >= 5
            and (a - b) <= 0.3 * (a + b) / 2
        ):
            continue
        eligible.setdefault(expiry, []).append(key)
    pairs = []
    for expiry, keys in eligible.items():
        for low in keys:
            if abs(low[2] / ref - 1) > 0.02:
                continue
            for high in keys:
                width = (high[2] - low[2]) / ref
                if 0.01 <= width <= 0.05:
                    pairs.append(
                        (
                            abs(idx[expiry] - j - 15),
                            abs(low[2] / ref - 1),
                            abs(width - 0.03),
                            low,
                            high,
                        )
                    )
    return min(pairs)[-2:] if pairs else None


def cash_loss(u, quotes, carry, credit, debit):
    """Trade shares at displayed sides, accrue daily on signed cash, close at t=10."""
    cash = credit
    held = fees = 0.0
    for t, growth in enumerate(carry):
        if t <= 10:
            bid, ask = quotes[t][1:]
            target = float(u[t]) if t < 10 else 0.0
            if not valid(bid, ask):
                if t < 10:
                    target = held
                bid, ask = quotes[t][0] * 0.99, quotes[t][0] * 1.01
            q = target - held
            cash -= q * (ask if q > 0 else bid)
            fees += abs(q) * (ask - bid) / 2
            held = target
        cash *= growth
    return debit - cash, fees


feedback = partial(calibration.feedback, tradable=valid)
band = partial(calibration.band, tradable=valid)
WINDOWS = (60, 100, 150, 200)


def diagnostics(rows):
    def gap(rs, name="General", base="Delta"):
        return float(
            tail(np.array([r[base][0] for r in rs]))
            - tail(np.array([r[name][0] for r in rs]))
        )

    def worst(name):
        return sorted(rows, key=lambda r: -r[name][0])[: (len(rows) + 19) // 20]

    tails = {k: worst(k) for k in ("Delta", "General")}
    ontime = [r for r in rows if r["timely"]]
    return {
        "legacy": gap(rows, "Legacy"),
        "virtual": gap(rows, "Virtual"),
        "whole": gap(rows, "Whole", "Rounded"),
        "timely": gap(ontime),
        "timelyN": len(ontime),
        "joint": len(
            {r["index"] for r in tails["Delta"]}
            & {r["index"] for r in tails["General"]}
        ),
        "changed": sum(r["Virtual"][0] != r["General"][0] for r in rows),
        "expiries": {
            e: dict(
                gap=gap([r for r in rows if r["expiry"] != e]),
                **{k: sum(r["expiry"] == e for r in v) for k, v in tails.items()},
            )
            for e in sorted({r["expiry"] for r in rows})
        },
    }


def describe(entries, n, block, keys=("None", "Delta", "General")):
    dates = np.array([r["index"] for r in entries])
    losses = {k: np.array([r[k][0] for r in entries]) for k in keys}
    rng = np.random.default_rng(281000 + block)
    boot = {k: [] for k in losses}
    for _ in range(2000):
        start = rng.integers(n - block + 1, size=math.ceil(n / block))
        days = (start[:, None] + np.arange(block)).ravel()[:n]
        ix = np.repeat(np.arange(len(entries)), np.bincount(days, minlength=n)[dates])
        if not len(ix):
            raise ValueError("empty draw")
        for k, x in losses.items():
            boot[k].append(tail(x[ix]))
    return {
        k: {
            "risk": tail(x),
            "mean": float(x.mean()),
            "etfCost": float(np.mean([r[k][1] for r in entries])),
            "gap": interval(
                tail(x) - tail(losses["General"]), np.subtract(boot[k], boot["General"])
            ),
        }
        for k, x in losses.items()
    }


def run(folder):
    torch.set_num_threads(1)
    nets = load_general()
    spot, calls, rates, hashes = read(folder)
    dates = sorted(spot)
    idx = {day: j for j, day in enumerate(dates)}
    mid = np.array(
        [(v[1] + v[2]) / 2 if valid(*v[1:]) else v[0] for v in map(spot.get, dates)]
    )
    growth = [
        math.prod(1 + rates[t] for t in rates if d <= t < e)
        for d, e in itertools.pairwise(dates)
    ]
    start, stop = 22, len(dates) - 24
    selected = missing = delayed = settled = fallback = eta = 0
    entries = []
    for j in range(start, stop):
        ref = mid[j - 1]
        keys = choose(calls.get(dates[j - 1], {}), ref, idx, j)
        if keys is None:
            continue
        selected += 1

        def pair(t, keys=keys):
            chain = calls.get(dates[t], {})
            q = [chain.get(key, (0, 0, 0)) for key in keys]
            return q if all(valid(b, a) for b, a, _ in q) else None

        opening = pair(j)
        if opening is None:
            missing += 1
            continue
        credit = 100 * (opening[0][0] - opening[1][1])
        expiry = idx[keys[0][1]]
        exit_day = next((t for t in range(j + 10, expiry) if pair(t)), expiry)
        delayed += int(exit_day > j + 10)
        settled += int(exit_day == expiry)
        if exit_day == expiry:
            debit = 100 * sum(
                sign * max(0, spot[dates[expiry]][0] - key[2])
                for sign, key in zip((1, -1), keys)
            )
        else:
            closing = pair(exit_day)
            debit = 100 * (closing[0][1] - closing[1][0])
        signals = []
        delta = []
        iv = [None, None]
        for t in range(j - 1, j + 9):
            vol = np.std(np.diff(np.log(mid[t - 21 : t + 1])), ddof=1) * math.sqrt(252)
            vol = np.clip(vol, 0.05, 0.60)
            tau = (expiry - t) / 252
            r = 252 * math.log1p(rates[dates[t]])
            x = 100 * mid[t] / ref
            greeks = np.zeros(4)
            for l, key in enumerate(keys):
                b, a, _ = calls.get(dates[t], {}).get(key, (0, 0, 0))
                quote = (
                    implied((a + b) / 2, mid[t], key[2], tau, r)
                    if valid(b, a)
                    else None
                )
                if quote is None:
                    fallback += 1
                    if iv[l] is None:
                        iv[l] = vol
                else:
                    iv[l] = quote
                greeks += (-100 if l == 0 else 100) * bs(
                    x, 100 * key[2] * math.exp(-r * tau) / ref, tau, iv[l], 1
                )
            _, d, g, v = greeks
            delta.append(-d)
            signals.append(
                [
                    (x - 100) / 5,
                    vol / 0.2 - 1,
                    d / 100,
                    g / 10,
                    v / 1500,
                    (j + 9 - t) / 10,
                ]
            )
        general = predictions({"features": np.array([signals])}, nets).mean(0)[0]
        etf = [spot[d] for d in dates[j : j + 11]]
        eta += sum(not valid(*row[1:]) for row in etf)
        row = {
            "index": j - start,
            "year": dates[j].year,
            "expiry": dates[expiry].isoformat(),
            "end": exit_day,
            "timely": exit_day == j + 10,
        }

        def score(
            u, etf=etf, carry=growth[j:exit_day] + [1.0], credit=credit, debit=debit
        ):
            return cash_loss(u, etf, carry, credit, debit)

        row.update(
            General=score(feedback(signals, nets, etf)),
            Legacy=score(general),
            Virtual=score(feedback(signals, nets, etf, virtual=True)),
            Whole=score(feedback(signals, nets, etf, whole=True)),
            Rounded=score(np.round(delta)),
            Delta=score(delta),
        )
        row["None"] = score(np.zeros(10))
        grid = [
            (a, w)
            for a in (1.0, 0.9, 1.1, 0.8, 1.2, 0.7, 1.3, 0.6, 1.4, 0.5, 1.5)
            for w in (0, 1, 2, 4, 8)
        ]
        row["candidates"] = {key: score(band(delta, etf, *key)) for key in grid}
        row["closed"] = sum(r["end"] < j for r in entries)
        for name, choices in [
            ("Scaled", [k for k in grid if k[1] == 0]),
            ("Band", [k for k in grid if k[0] == 1]),
            ("Combined", grid),
        ]:
            row[name] = row["candidates"][pick(entries, j, choices)]
            if row["closed"] >= max(WINDOWS):
                for length in WINDOWS:
                    row[f"{name}{length}"] = row["candidates"][
                        pick(entries, j, choices, length)
                    ]
        entries.append(row)
    n = stop - start

    def panel(minimum, window=None):
        ready = [r for r in entries if r["closed"] >= minimum]
        offset = ready[0]["index"]
        test = []
        for r in ready:
            row = dict(r, index=r["index"] - offset)
            if window is not None:
                for key in ("Scaled", "Band", "Combined"):
                    row[key] = r[f"{key}{window}"]
            test.append(row)
        return {
            "n": len(test),
            "first": dates[start + offset].isoformat(),
            "blocks": {
                str(b): describe(
                    test,
                    n - offset,
                    b,
                    ("Delta", "Scaled", "Band", "Combined", "General"),
                )
                for b in (10, 20, 40, 60)
            },
        }

    expanding = {str(k): panel(k) for k in WINDOWS}
    return {
        "hashes": hashes,
        "diagnostics": diagnostics(entries),
        "rounding": {
            k: tail_conventions([r[k][0] for r in entries])
            for k in ("Delta", "General")
        },
        "walk": expanding.pop("60"),
        "minimum": expanding,
        "rolling": {str(k): panel(max(WINDOWS), k) for k in WINDOWS},
        "eligibleDays": n,
        "selected": selected,
        "missing": missing,
        "entries": len(entries),
        "expiries": len({x["expiry"] for x in entries}),
        "tailCount": math.ceil(0.05 * len(entries)),
        "delayed": delayed,
        "expiryExit": settled,
        "ivFallback": fallback,
        "etfMissing": eta,
        "blocks": {str(b): describe(entries, n, b) for b in (10, 20, 40, 60)},
        "annual": {
            str(year): {
                k: tail(np.array([r[k][0] for r in entries if r["year"] == year]))
                for k in ("Delta", "General", "None")
            }
            for year in (2024, 2025)
        },
    }


if __name__ == "__main__":
    (ROOT / "desk_history.json").write_text(
        json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2) + "\n"
    )
