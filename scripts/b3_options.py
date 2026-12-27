"""B3 BOVA11 transfer replay with delayed exits and expiry. Only aggregates are published."""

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


def read(folder):
    spot, calls, hashes = {}, {}, {}
    for file in ["b32024.zip", "b32025.zip", "selic.json"]:
        path = folder / file
        hashes[file] = hashlib.sha256(path.read_bytes()).hexdigest()
        if file.endswith("json"):
            rates = {
                dt.datetime.strptime(x["data"], "%d/%m/%Y").date(): float(x["valor"])
                / 100
                for x in json.loads(path.read_text())
            }
            continue
        with zipfile.ZipFile(path) as z:
            for row in z.open(z.namelist()[0]):
                if (
                    row[:2] != b"01"
                    or row[12:16] != b"BOVA"
                    or row[230:242] != b"BRBOVACTF003"
                ):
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
                    expiry = dt.datetime.strptime(
                        row[202:210].decode(), "%Y%m%d"
                    ).date()
                    calls.setdefault(day, {})[(key, expiry, strike)] = (
                        bid,
                        ask,
                        int(row[147:152]),
                    )
    return spot, calls, rates, hashes


def valid(bid, ask):
    return 0 < bid <= ask


def date_draws(dates, losses, block, draws, rng):
    """Keep all strikes from an entry date together. Recompute the tails in each draw."""
    _, codes = np.unique(dates, return_inverse=True)
    n = int(codes.max()) + 1
    groups = [np.flatnonzero(codes == i) for i in range(n)]
    contrasts = {name: [] for name in tuple(k for k in losses if k != "ensemble")}
    for _ in range(draws):
        starts = rng.integers(n - block + 1, size=math.ceil(n / block))
        draw = (starts[:, None] + np.arange(block)).ravel()[:n]
        idx = np.concatenate([groups[i] for i in draw])
        score = es(losses["ensemble"][idx])
        for name, samples in contrasts.items():
            samples.append(es(losses[name][idx]) - score)
    return contrasts


def date_intervals(dates, losses, block=20):
    contrasts = date_draws(dates, losses, block, 2000, np.random.default_rng(820030))
    return {
        name: [
            es(losses[name]) - es(losses["ensemble"]),
            *np.quantile(v, [0.025, 0.975]).tolist(),
        ]
        for name, v in contrasts.items()
    }


def midpoint_check(dates, losses):
    """Repeat the IV delta review stream, then extend every block to 40k."""
    rng = np.random.default_rng(820030)
    pair = {key: losses[key] for key in ("iv", "ensemble")}

    def sample(block, draws):
        return date_draws(dates, pair, block, draws, rng)["iv"]

    def interval(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    reference = sample(20, 40000)
    batches = np.asarray(reference).reshape(20, 2000)
    others = {k: sample(k, 5000) for k in (5, 10, 40, 60)}
    return {
        "batches": [interval(batch) for batch in batches],
        "review": {str(k): interval(v) for k, v in others.items()},
        "extended": {
            "20": interval(reference),
            **{str(k): interval(v + sample(k, 35000)) for k, v in others.items()},
        },
    }


def block_grid(dates, losses):
    return {str(k): date_intervals(dates, losses, k) for k in (5, 10, 20, 40, 60)}


def buyback_grid(dates, losses, exit_half, baseline):
    """Shift only the terminal buyback from ask toward mid. No later carry."""
    result = {"ask": {"scores": baseline["scores"], "intervals": baseline["intervals"]}}
    for name, improvement in (("half", 0.5), ("mid", 1.0)):
        shifted = {k: x - improvement * exit_half for k, x in losses.items()}
        result[name] = {
            "scores": {k: es(x) for k, x in shifted.items()},
            "intervals": date_intervals(dates, shifted),
        }
    return result


def expiry_diagnostics(expiries, strikes, losses):
    """Group by contractual maturity even when the actual exit was earlier."""
    count = math.ceil(0.05 * len(expiries))
    tails = {k: expiries[np.argsort(-x)[:count]] for k, x in losses.items()}
    rows = {}
    for date in np.unique(expiries):
        keep = expiries != date
        remaining = int(keep.sum())
        scores = {k: es(x[keep]) for k, x in losses.items()}
        rows[str(date)] = {
            "removed": len(expiries) - remaining,
            "tail_counts": {k: int((dates == date).sum()) for k, dates in tails.items()},
            "retained_tail": math.ceil(0.05 * remaining),
            "scores": scores,
        }
    return {"strike_expiry_pairs": len(set(zip(expiries, strikes))), "rows": rows}


def liquidity_panel(prior, dates, losses, full, components, exit_half=None, *, contracts=None):
    """Filter only by previous-close option quotes, keeping realized exits intact."""
    bid, ask = np.asarray(prior).T
    panel = {}
    for cap in (None, 30, 20, 10):
        # Integer cents make inclusive cutoffs exact.
        b, a = np.rint(bid * 100).astype(int), np.rint(ask * 100).astype(int)
        mask = np.ones(len(b), dtype=bool) if cap is None else 200 * (a - b) <= cap * (a + b)
        subset = {k: v[mask] for k, v in losses.items()}
        blocks = full if cap is None else block_grid(dates[mask], subset)
        count = math.ceil(0.05 * mask.sum())
        tails = {}
        for key, values in subset.items():
            idx = np.flatnonzero(mask)[np.argsort(-values)[:count]]
            tails[key] = {
                "dates": len(np.unique(dates[idx])),
                "parts": {k: float(v[idx].mean()) for k, v in components[key].items()},
            }
        panel[str(cap or "all")] = {
            "entries": int(mask.sum()),
            "dates": len(np.unique(dates[mask])),
            "tail": count,
            "tails": tails,
            "blocks": blocks,
            "scores": {k: es(v) for k, v in subset.items()},
            "intervals": blocks["20"],
        }
        if contracts is not None:
            expiries, strikes = contracts
            panel[str(cap or "all")]["expiry_check"] = expiry_diagnostics(
                expiries[mask], strikes[mask], subset
            )
        if exit_half is not None and cap == 10:
            group = panel["10"]
            group["buyback"] = buyback_grid(dates[mask], subset, exit_half[mask], group)
            group["midpoint_iv"] = midpoint_check(
                dates[mask], {k: v - exit_half[mask] for k, v in subset.items()}
            )
    return panel


def remaining(ordinals, expiry, signal):
    return (ordinals[expiry] - ordinals[signal]) / 365


def suspend(u, available):
    """Keep actual holdings on a missing ETF quote. Targets remain virtual."""
    actual = u.copy()
    for i in range(u.shape[1]):
        actual[:, i] = np.where(
            available[:, i], u[:, i], actual[:, i - 1] if i else 0.0
        )
    return actual


def sample(spot, calls, rates):
    days = sorted(spot)
    index = {day: i for i, day in enumerate(days)}
    rows = []
    counts = {
        "selected": 0,
        "entry_available": 0,
        "cutoff": 0,
        "missing_five": 0,
        "missing_etf": 0,
    }
    for j in range(22, len(days) - 5):
        prior = days[j - 1]
        past = np.array([spot[d][0] for d in days[j - 22 : j]])
        vol = np.clip(np.diff(np.log(past)).std(ddof=1) * math.sqrt(252), 0.05, 0.6)
        for key, (bid, ask, n) in calls.get(prior, {}).items():
            _, expiry, k = key
            if not (
                25 <= (expiry - days[j]).days <= 42
                and abs(k / past[-1] - 1) <= 0.04
                and n >= 10
                and valid(bid, ask)
            ):
                continue
            counts["selected"] += 1
            b, a, _ = calls.get(days[j], {}).get(key, (0, 0, 0))
            if not valid(b, a):
                continue
            counts["entry_available"] += 1
            if expiry > days[-1]:
                counts["cutoff"] += 1
                continue
            end = index[expiry]
            quotes = [
                calls.get(d, {}).get(key, (0, 0, 0))[:2] for d in days[j - 1 : end + 1]
            ]
            exit5 = next(
                (i for i in range(5, end - j) if valid(*quotes[i + 1])), end - j
            )
            counts["missing_five"] += int(exit5 > 5)
            counts["missing_etf"] += int(
                any(not valid(*spot[d][1:]) for d in days[j - 1 : end + 1])
            )
            rows.append((j, end - j, k, vol, quotes, exit5))
    return days, rows, counts


def implied(s, k, t, r, price, fallback):
    """Invert a European call midpoint, rolling forward the last valid estimate."""
    discounted = k * torch.exp(-r * t)

    def value(v):
        z = v * t.sqrt()
        d = (torch.log(s / discounted) + z.square() / 2) / z
        return s * torch.special.ndtr(d) - discounted * torch.special.ndtr(d - z)

    lo, hi = torch.full_like(s, 0.01), torch.full_like(s, 3.0)
    ok = (price > value(lo)) & (price < value(hi))
    for _ in range(24):
        mid = (lo + hi) / 2
        below = value(mid) < price
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return torch.where(ok, (lo + hi) / 2, fallback), ok


def signals(h, features, use_iv=False):
    prev = torch.zeros_like(features[0][0])
    out = []
    for lm, t, v, rv, iv in features:
        prev = h.step(
            lm, t, iv if use_iv else v, torch.full_like(v, 0.001), prev, rv=rv
        )
        out.append(prev)
    return torch.stack(out, 1).double().numpy()


def ledger(u, mid, half, carry, entry, exit_mid, option_cost, horizon):
    # Columns include liquidation. Separate financing on the actual cash account.
    live = np.arange(mid.shape[1])[None, :] < horizon[:, None]
    units = np.where(live, np.pad(u, ((0, 0), (0, 1))), 0)
    trades = np.diff(units, prepend=0, axis=1)
    flows = trades * mid
    fees = abs(trades) * half
    cash = entry.copy()
    interest = np.zeros_like(cash)
    for i in range(mid.shape[1]):
        cash -= flows[:, i] + fees[:, i]
        earned = cash * carry[:, i] * live[:, i]
        interest += earned
        cash += earned
    parts = {
        "mark": exit_mid - entry + flows.sum(1),
        "option": option_cost,
        "etf": fees.sum(1),
        "funding": -interest,
    }
    return parts


@torch.no_grad()
def run(folder):
    torch.set_num_threads(1)
    spot, calls, rates, hashes = read(folder)
    days, rows, out = sample(spot, calls, rates)
    j, end, k, v, quotes, five = zip(*rows)
    j, end, k, v, five = map(np.asarray, (j, end, k, v, five))
    dates = np.array(days)[j]
    n = len(rows)
    col = np.arange(end.max() + 1)
    ix = j[:, None] + np.minimum(col, end[:, None])
    etf = np.array([spot[d] for d in days])
    good = (etf[:, 1] > 0) & (etf[:, 2] >= etf[:, 1])
    mids = np.where(good, etf[:, 1:].mean(1), etf[:, 0])
    halves = np.where(good, (etf[:, 2] - etf[:, 1]) / 2, 0.01 * mids)
    daily = np.array(
        [
            math.prod(1 + rates[d] for d in rates if a <= d < b) - 1
            for a, b in zip(days, days[1:] + days[-1:])
        ]
    )
    ordinals = np.array([d.toordinal() for d in days])
    option = np.array([q + [q[-1]] * (len(col) + 1 - len(q)) for q in quotes])
    bid, ask = option[:, 1, 0], option[:, 1, 1]
    out.update(
        hashes=hashes, complete=n, dates=len(set(dates)), max_delay=int(max(five - 5))
    )
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)
    strike, vol = tensor(k), tensor(v)
    for lag in (1, 0):
        features = []
        rv = vol.square()
        iv = vol
        misses = 0
        for i in range(end.max()):
            idx = j + np.minimum(i, end - 1) - lag
            s = tensor(mids[idx])
            t = tensor(remaining(ordinals, j + end, idx))
            r = tensor([252 * math.log1p(rates[days[x]]) for x in idx])
            if i or not lag:
                rv = (
                    RV_LAMBDA * rv
                    + (1 - RV_LAMBDA)
                    * 252
                    * torch.log(s / tensor(mids[idx - 1])).square()
                )
            a, b = option[:, i + 1 - lag, :].T
            iv, ok = implied(
                s,
                strike,
                t,
                r,
                tensor(np.where((a > 0) & (b >= a), (a + b) / 2, 0)),
                iv,
            )
            misses += int((~ok.numpy() & (i < end)).sum())
            features.append((torch.log(s / strike) + r * t, t, vol, rv.sqrt(), iv))
        if lag:
            out.update(iv_fallback=misses, decisions=int(end.sum()))
        units = {
            "delta": signals(BSDelta(), features),
            "iv": signals(BSDelta(), features, True),
            "ww": signals(WhalleyWilmott(), features),
            "ensemble": sum(signals(policy(i), features) for i in SEEDS) / len(SEEDS),
        }
        for name, h in [("five", five), ("expiry", end)]:
            a, b = option[np.arange(n), h + 1, :].T
            close = np.where(h == end, np.maximum(etf[j + end, 0] - k, 0), (a + b) / 2)
            exit_half = np.where(h == end, 0, (b - a) / 2)
            for spread, pause in [(True, True), (False, True), (True, False)]:
                entry = bid if spread else (bid + ask) / 2
                fee = ((ask - bid) / 2 + exit_half) * spread
                results, losses, components = {}, {}, {}
                for key, u in units.items():
                    actual = suspend(u, good[ix]) if pause else u
                    parts = ledger(
                        actual,
                        mids[ix],
                        halves[ix] * spread,
                        daily[ix],
                        entry,
                        close,
                        fee,
                        h,
                    )
                    # Rebase the mark to the option midpoint, keeping actual interest.
                    parts["mark"] -= ((ask - bid) / 2) * spread
                    loss = sum(parts.values())
                    tail = np.argsort(-loss)[: math.ceil(0.05 * n)]
                    losses[key] = loss
                    components[key] = parts
                    results[key] = {
                        "es": es(loss),
                        "mean": -loss.mean(),
                        "tail_dates": len(set(dates[tail])),
                        "tail": {p: x[tail].mean() for p, x in parts.items()},
                        "annual": {
                            str(y): es(loss[[d.year == y for d in dates]])
                            for y in (2024, 2025)
                        },
                    }
                    if lag and spread and pause:
                        # Only forced unwinds use the fallback in this policy.
                        notional = (
                            abs(actual[np.arange(n), h - 1])
                            * mids[j + h]
                            * (~good[j + h])
                        )
                        results[key]["unwind_bp"] = {
                            str(bp): es(loss + (bp - 100) * 0.0001 * notional)
                            for bp in (25, 50, 100, 200)
                        }
                prefix = ("" if name == "five" else "expiry_") + (
                    "" if pause else "proxy_"
                )
                out[prefix + f"lag{lag}_" + ("spread" if spread else "mid")] = results
                if lag and spread and pause:
                    out[prefix + "missing_unwind"] = int((~good[j + h]).sum())
                    blocks = block_grid(dates, losses)
                    out[prefix + "liquidity"] = liquidity_panel(
                        option[:, 0, :], dates, losses, blocks, components,
                        exit_half if name == "five" else None,
                        contracts=(np.asarray(days)[j + end], k),
                    )
                    out[prefix + "blocks"] = blocks
                    out[prefix + "paired_vs_ensemble"] = blocks["20"]
    return out


if __name__ == "__main__":
    Path("results/traded.json").write_text(
        json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False) + "\n"
    )
