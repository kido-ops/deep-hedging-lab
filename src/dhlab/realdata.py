"""Out-of-sample test on real index paths: every hedger on historical S&P 500 windows.

Data: daily S&P 500 closes (FRED series SP500) and the VIX (FRED series VIXCLS),
fetched through the official FRED API at run time and kept in memory only. The
S&P 500 series may not be reproduced without S&P's permission, so nothing derived
path-by-path is written to disk or published: the output holds aggregate hedging
statistics only. Set FRED_API_KEY (free at https://fred.stlouisfed.org/docs/api/api_key.html).

Each window is 30 trading days of closes, rescaled so the stock starts at 100, with
an at-the-money call sold on day 0. Windows start every trading day, so they overlap;
intervals use a moving-block bootstrap over window starts (blocks of 30 windows).

Two vol quotes, both known on day 0:
  vix   - the VIX close (an implied, risk-neutral 30-day vol; usually above realised)
  hist  - the trailing 21-day realised vol (backward-looking)
Quotes are clipped to the networks' training range [15%, 35%] for every hedger alike.

Writes results/realdata.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.parse
import urllib.request

import torch

from .distill import load_rules
from .hedgers import BSDelta, Leland, WhalleyWilmott, rollout
from .markets import MODELS, N_STEPS, VOL_RANGE
from .metrics import Boot, cost_paid, cvar, entropic, hedge_pl, holm, turnover
from .study import SEEDS, r, rl, seeds_of, test, tuned_ww_scale
from .train import MIXTURE, ROOT, load_net

API = "https://api.stlouisfed.org/fred/series/observations"
COSTS = [0.0005, 0.001, 0.002]
BLOCK = 30
HIST_DAYS = 21


def fred(series: str, key: str, start: str) -> dict[str, float]:
    q = urllib.parse.urlencode({"series_id": series, "api_key": key, "file_type": "json", "observation_start": start})
    with urllib.request.urlopen(f"{API}?{q}", timeout=60) as resp:
        obs = json.load(resp)["observations"]
    return {o["date"]: float(o["value"]) for o in obs if o["value"] not in (".", "")}


def windows(start: str):
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise SystemExit("set FRED_API_KEY (free FRED API key) to run the real-data test")
    spx, vix = fred("SP500", key, start), fred("VIXCLS", key, start)
    dates = sorted(d for d in spx if d in vix)
    close = torch.tensor([spx[d] for d in dates], dtype=torch.float64)
    vixv = torch.tensor([vix[d] for d in dates], dtype=torch.float64) / 100
    logret = close.log().diff()
    starts = range(HIST_DAYS, len(dates) - N_STEPS)
    spot = torch.stack([100 * close[i:i + N_STEPS + 1] / close[i] for i in starts]).float()
    q_vix = torch.stack([vixv[i] for i in starts]).float()
    q_hist = torch.stack([logret[i - HIST_DAYS:i].std() * math.sqrt(252) for i in starts]).float()
    meta = {"first_window": dates[starts[0]], "last_window": dates[starts[-1]], "n_windows": len(starts), "n_days": len(dates)}
    return spot, {"vix": q_vix, "hist": q_hist}, meta


def run(n_boot: int, start: str) -> dict:
    spot, quotes, meta = windows(start)
    lo, hi = VOL_RANGE
    rules = load_rules("refined")
    nets = {(m, s): load_net(m, s) for m in (*MODELS, MIXTURE) for s in SEEDS}
    rvnets = {(m, s): load_net(m, s, "rv") for m in ("gbm", "heston", MIXTURE) for s in SEEDS}
    out = {"meta": meta, "costs": COSTS, "block": BLOCK, "rows": [],
           "note": "aggregate statistics only; S&P 500 data (c) S&P Dow Jones Indices LLC via FRED, not redistributed; VIX (c) Cboe via FRED"}
    fam: list = []
    for qname, q in quotes.items():
        quote = q.clamp(lo, hi)
        for cost in COSTS:
            hedgers = {"delta": BSDelta(), "leland": Leland(), "ww": WhalleyWilmott(),
                       "ww_tuned": WhalleyWilmott(scale=tuned_ww_scale("gbm", cost)),
                       "ww_rv": WhalleyWilmott(use_rv=True), "distilled_common": rules[MIXTURE]}
            for (m, s), net in nets.items():
                hedgers[f"nn_{m}_s{s}"] = net
            for (m, s), net in rvnets.items():
                hedgers[f"rv_{m}_s{s}"] = net
            pl, units, cp = {}, {}, {}
            with torch.no_grad():
                for k, h in hedgers.items():
                    units[k] = rollout(h, spot, quote, cost)
                    pl[k] = hedge_pl(spot, units[k], cost)
                    cp[k] = cost_paid(spot, units[k], cost)
            boot = Boot(pl, stats=("entropic", "cvar95", "std"), n_boot=n_boot, seed=91, block=BLOCK)
            groups = {f"nn_{m}": seeds_of(f"nn_{m}", hedgers) for m in (*MODELS, MIXTURE)}
            groups |= {f"rv_{m}": seeds_of(f"rv_{m}", hedgers) for m in ("gbm", "heston", MIXTURE)}
            names = ["delta", "leland", "ww", "ww_tuned", "ww_rv", "distilled_common", *groups]
            row = {"quote": qname, "cost": cost, "clipped_share": r((q != quote).float().mean().item(), 3), "hedgers": {}}
            for k in names:
                ks = groups.get(k, [k])
                agg = lambda f: sum(f(n) for n in ks) / len(ks)  # noqa: E731
                row["hedgers"][k] = {
                    "price": r(boot.value(groups.get(k, k))), "price_ci": rl(boot.ci(groups.get(k, k))),
                    "cvar95": r(agg(lambda n: cvar(pl[n]).item())), "std": r(agg(lambda n: pl[n].std().item())),
                    "mean": r(agg(lambda n: pl[n].mean().item())), "cost_paid": r(agg(lambda n: cp[n].mean().item())),
                    "turnover": r(agg(lambda n: turnover(units[n]).mean().item())),
                }
            row["tests"] = {
                f"{k}_vs_{b}": test(boot, groups.get(k, k), b, family=fam)
                for k in ("nn_gbm", "nn_heston", "nn_mixture", "rv_mixture", "distilled_common") for b in ("ww", "ww_tuned")
            }
            row["tests"]["nn_mixture_vs_delta"] = test(boot, groups["nn_mixture"], "delta", family=fam)
            out["rows"].append(row)
            h = row["hedgers"]
            print(f"real {qname} c={cost}: delta {h['delta']['price']:.3f} ww {h['ww']['price']:.3f} tuned {h['ww_tuned']['price']:.3f} "
                  f"nn_gbm {h['nn_gbm']['price']:.3f} nn_heston {h['nn_heston']['price']:.3f} nn_mix {h['nn_mixture']['price']:.3f} "
                  f"rule {h['distilled_common']['price']:.3f}", flush=True)
    holm(fam)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--start", default="2010-01-01", help="first date requested (FRED serves the last ~10 years of SP500)")
    args = p.parse_args()
    t0 = time.time()
    res = run(args.boot, args.start)
    res["meta"]["runtime_s"] = round(time.time() - t0)
    (ROOT / "results" / "realdata.json").write_text(json.dumps(res, indent=1))
    print(f"wrote results/realdata.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
