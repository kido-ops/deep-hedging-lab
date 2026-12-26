"""B3 BOVA11 five-session mark-to-market replay. Only aggregates are published."""

import datetime as dt
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from cvar_eval import SEEDS, es, policy

from dhlab.hedgers import RV_LAMBDA, BSDelta, WhalleyWilmott
from dhlab.markets import DT


def read(folder):
    spot, calls, hashes = {}, {}, {}
    for file in ["b32024.zip", "b32025.zip", "selic.json"]:
        path = folder / file
        hashes[file] = hashlib.sha256(path.read_bytes()).hexdigest()
        if file.endswith("json"):
            rates = {
                dt.datetime.strptime(x["data"], "%d/%m/%Y").date(): float(x["valor"]) / 100
                for x in json.loads(path.read_text())
            }
            continue
        with zipfile.ZipFile(path) as z:
            for row in z.open(z.namelist()[0]):
                if row[:2] != b"01" or row[12:16] != b"BOVA" or row[230:242] != b"BRBOVACTF003":
                    continue
                day = dt.datetime.strptime(row[2:10].decode(), "%Y%m%d").date()
                key = row[12:24].strip()
                if int(row[210:217]) != 1:
                    continue
                last, bid, ask = [int(row[k : k + 13]) / 100 for k in (108, 121, 134)]
                if row[24:27] == b"010" and key == b"BOVA11":
                    spot[day] = last, bid, ask
                elif row[24:27] == b"070" and int(row[147:152]) > 0:
                    strike = int(row[188:201]) / 100
                    expiry = dt.datetime.strptime(row[202:210].decode(), "%Y%m%d").date()
                    calls.setdefault(day, {})[(key, expiry, strike)] = bid, ask, int(row[147:152])
    return spot, calls, rates, hashes


def valid(bid, ask):
    return 0 < bid <= ask


def entries(spot, calls, rates):
    days = sorted(spot)
    chosen, filled = 0, 0
    rows = []
    for j in range(22, len(days) - 5):
        signal, entry, exit_day = days[j - 1], days[j], days[j + 5]
        past = np.array([spot[d][0] for d in days[j - 22 : j]])
        vol = np.clip(np.diff(np.log(past)).std(ddof=1) * math.sqrt(250), 0.05, 0.6)
        for k, (bid, ask, n) in calls.get(signal, {}).items():
            _, exp, strike = k
            if not (
                25 <= (exp - entry).days <= 42
                and abs(strike / past[-1] - 1) <= 0.04
                and n >= 10
                and valid(bid, ask)
            ):
                continue
            chosen += 1
            b, a, _ = calls.get(entry, {}).get(k, (0, 0, 0))
            if not valid(b, a):
                continue
            filled += 1
            b2, a2, _ = calls.get(exit_day, {}).get(k, (0, 0, 0))
            quotes = [spot[d] for d in days[j - 1 : j + 6]]
            if not valid(b2, a2) or not all(valid(x[1], x[2]) for x in quotes):
                continue
            carry = [
                math.prod(1 + rates[d] for d in rates if start <= d < end) - 1
                for start, end in zip(days[j : j + 5], days[j + 1 : j + 6])
            ]
            rows.append(
                (
                    entry,
                    quotes,
                    strike,
                    vol,
                    (exp - entry).days,
                    rates[signal],
                    carry,
                    b,
                    a2,
                    (b + a) / 2,
                    (b2 + a2) / 2,
                    (ask - bid) / ((ask + bid) / 2),
                )
            )
    return rows, chosen, filled


def positions(h, mid, strike, vol, days, rate, lag):
    prev = torch.zeros_like(vol)
    rv = vol**2
    out = []
    for i in range(5):
        t = i + 1 - lag
        if t:
            rv = RV_LAMBDA * rv + (1 - RV_LAMBDA) * (mid[:, t] / mid[:, t - 1]).log() ** 2 / DT
        tau = (days + lag) / 365 - i * DT
        lm = (mid[:, t] / strike).log() + tau * rate
        prev = h.step(lm, tau, vol, torch.full_like(vol, 0.001), prev, rv=rv.sqrt())
        out.append(prev)
    return torch.stack(out, 1).double().numpy()


def pnl(u, quotes, carry, sell, buy, use_spread):
    mid = quotes[:, :, 1:].mean(2)
    half = (quotes[:, :, 2] - quotes[:, :, 1]) / 2 if use_spread else np.zeros_like(mid)
    cash = sell.copy()
    old = 0.0
    for i in range(6):
        target = u[:, i] if i < 5 else 0.0
        trade = target - old
        cash -= trade * mid[:, i + 1] + abs(trade) * half[:, i + 1]
        if i < 5:
            cash *= 1 + carry[:, i]
        old = target
    return cash - buy


def date_intervals(dates, losses, block=20):
    """Keep all strikes from an entry date together. Recompute the tails in each draw."""
    _, codes = np.unique(dates, return_inverse=True)
    n = int(codes.max()) + 1
    groups = [np.flatnonzero(codes == i) for i in range(n)]
    rng = np.random.default_rng(820030)
    contrasts = {name: [] for name in ("delta", "ww")}
    for _ in range(2000):
        starts = rng.integers(n - block + 1, size=math.ceil(n / block))
        draw = (starts[:, None] + np.arange(block)).ravel()[:n]
        idx = np.concatenate([groups[i] for i in draw])
        score = es(losses["ensemble"][idx])
        for name, samples in contrasts.items():
            samples.append(es(losses[name][idx]) - score)
    return {
        name: [es(losses[name]) - es(losses["ensemble"]), *np.quantile(v, [0.025, 0.975]).tolist()]
        for name, v in contrasts.items()
    }


@torch.no_grad()
def run(folder):
    torch.set_num_threads(1)
    spot, calls, rates, hashes = read(folder)
    rows, selected, filled = entries(spot, calls, rates)
    dates, quotes, k, v, d, r, c, sell, buy, ms, mb, relative = map(np.asarray, zip(*rows))
    out = {
        "hashes": hashes,
        "selected": selected,
        "entry_available": filled,
        "complete": len(rows),
        "dates": len(set(dates)),
        "first": str(min(dates)),
        "last": str(max(dates)),
    }
    liquid = relative <= 0.10
    out.update(
        tight_count=int(liquid.sum()),
        median_option_roundtrip=float(np.median(ms - sell + buy - mb)),
        median_underlying_spread=float(np.median(quotes[:, 1:, 2] - quotes[:, 1:, 1])),
    )
    args = [torch.tensor(x, dtype=torch.float32) for x in (quotes[:, :, 1:].mean(2), k, v, d, 250 * np.log1p(r))]
    for lag in (0, 1):

        def hold(h, lag=lag):
            return positions(h, *args, lag)

        units = {
            "delta": hold(BSDelta()),
            "ww": hold(WhalleyWilmott()),
            "ensemble": sum(hold(policy(i)) for i in SEEDS) / len(SEEDS),
        }
        for spread in (True, False):
            scores, losses = {}, {}
            for name, u in units.items():
                p = pnl(u, quotes, c, sell if spread else ms, buy if spread else mb, spread)
                if not np.isfinite(p).all():
                    raise ValueError((name, lag, dates[~np.isfinite(p)][:8]))
                losses[name] = -p
                scores[name] = {
                    "mean": float(p.mean()),
                    "es": es(-p),
                    "sd": float(p.std()),
                    "tight_es": es(-p[liquid]),
                    "annual": {str(y): es(-p[[x.year == y for x in dates]]) for y in (2024, 2025)},
                }
            if lag and spread:
                out["paired_vs_ensemble"] = date_intervals(dates, losses)
            out["lag" + str(lag) + ("_spread" if spread else "_mid")] = scores
    return out


if __name__ == "__main__":
    Path("results/traded.json").write_text(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False) + "\n")
