"""Out-of-sample test on real stock-market paths: every hedger on historical windows.

Default data: the daily excess return of the US stock market (all NYSE, AMEX and NASDAQ firms,
value-weighted) since July 1926, "Mkt-RF" in the Kenneth R. French Data Library. The library may
be used for academic work but not redistributed, so the file is read into memory, never written to
disk, and the output holds aggregate hedging statistics only. The excess return is the return net
of the T-bill rate: the return of a forward, which is what the study's zero-rate setting assumes.

Your own data: ``--csv prices.csv`` runs the same test on any daily series you have the right to
use, for example S&P 500 closes (columns: a date and a close, or two columns in that order). The
result goes to results/realdata_local.json, which git ignores and the site export does not read.

Each window is 30 trading days rescaled so the stock starts at 100, with an at-the-money call sold
on day 0. The vol quote is the trailing 21-day realised vol, known on day 0. Windows start every
trading day, so they overlap; intervals use a moving-block bootstrap (blocks of 60 windows).

Fixed before the first run on real data:
* primary sample   - windows whose quote lies in the networks' training range, 15% to 35%;
* primary test     - mixture network against WW with a tuned width, at 10 bp;
* secondary        - all windows, with the quote clipped to that range for every hedger alike;
                     three eras of the primary sample; CVaR 95 next to the entropic price, because
                     exp(-P&L) lets a handful of crash windows decide the price (``top_share``).

Writes results/realdata.json.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import io
import json
import math
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import torch

from .distill import load_rules
from .hedgers import BSDelta, Leland, WhalleyWilmott, rollout
from .markets import DT, MODELS, N_STEPS, VOL_RANGE
from .metrics import Boot, cost_paid, hedge_pl, holm, turnover
from .study import SEEDS, r, rl, seeds_of, test, tuned_ww_scale
from .train import MIXTURE, ROOT, load_net

FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
COSTS = [0.0005, 0.001, 0.002]
MAIN_COST = 0.001
BLOCK = 60
HIST_DAYS = 21
ERAS = {"1926-1949": ("1926", "1950"), "1950-1999": ("1950", "2000"), "2000 on": ("2000", "9999")}
TOP = 30  # windows counted in top_share


def parse_french(text: str) -> tuple[list[str], torch.Tensor]:
    """(dates, index level) from the daily factor file: rows 'YYYYMMDD, Mkt-RF, SMB, HML, RF' in percent."""
    dates, ret = [], []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) >= 2 and len(cells[0]) == 8 and cells[0].isdigit() and float(cells[1]) > -99:
            dates.append(f"{cells[0][:4]}-{cells[0][4:6]}-{cells[0][6:]}")
            ret.append(float(cells[1]) / 100)
    return dates, (1 + torch.tensor(ret, dtype=torch.float64)).cumprod(0)


def french() -> tuple[list[str], torch.Tensor]:
    req = urllib.request.Request(FRENCH, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        z = zipfile.ZipFile(io.BytesIO(resp.read()))
    return parse_french(z.read(z.namelist()[0]).decode("latin1"))


def parse_dates(cells: list[str]) -> list[str | None]:
    """ISO dates from YYYY-MM-DD, YYYY/MM/DD, YYYYMMDD, or day/month/year in either order: the order is
    read off the whole column (a first number above 12 means day first; otherwise month first)."""
    parts = [re.match(r"(\d{4})[-/.]?(\d{2})[-/.]?(\d{2})(?!\d)", c) for c in cells]
    loose = [None if m else re.match(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})(?!\d)", c) for m, c in zip(parts, cells)]
    day_first = any(m and int(m[1]) > 12 for m in loose)
    out = []
    for iso, m in zip(parts, loose):
        y, mo, d = (iso[1], iso[2], iso[3]) if iso else (m[3], m[2], m[1]) if m and day_first else (m[3], m[1], m[2]) if m else (0, 0, 0)
        try:
            out.append(datetime.date(int(y), int(mo), int(d)).isoformat())
        except ValueError:
            out.append(None)
    return out


def parse_number(c: str, decimal_comma: bool) -> float:
    c = c.strip().replace(" ", "")
    c = c.replace(".", "").replace(",", ".") if decimal_comma else c.replace(",", "")
    try:
        return float(c)
    except ValueError:
        return math.nan


def read_csv(path: str) -> tuple[list[str], torch.Tensor]:
    """(dates, closes) from a user's file (mirrored in site/js/owndata.js): comma, semicolon or tab separated,
    column names optional, bad rows skipped. In a semicolon file whose prices end in ",dd" the comma is the decimal mark."""
    lines = [x for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    sep = max(";\t,", key=lambda d: (lines[0].count(d) > 0) * (3 - ";\t,".index(d))) if lines else ","
    rows = [x for x in csv.reader(lines, delimiter=sep) if len(x) >= 2]
    head = [c.strip().lower() for c in rows[0]] if rows else []
    i_date = next((i for i, c in enumerate(head) if "date" in c or c == "data"), 0)
    i_close = next((i for name in ("adj close", "close", "price", "sp500", "fechamento", "último", "ultimo") for i, c in enumerate(head) if c.startswith(name)), 1)
    prices = [x[i_close] if len(x) > i_close else "" for x in rows]
    comma = sep != "," and any(re.search(r",\d{1,2}$|,\d{4,}$", c.strip()) for c in prices)
    px = {d: v for d, c in zip(parse_dates([x[i_date].strip() if len(x) > i_date else "" for x in rows]), prices)
          if d and 0 < (v := parse_number(c, comma)) < math.inf}
    if len(px) < HIST_DAYS + N_STEPS + BLOCK:
        raise SystemExit(f"{path}: {len(px)} usable rows (a date and a close per row); at least {HIST_DAYS + N_STEPS + BLOCK} are needed")
    dates = sorted(px)
    return dates, torch.tensor([px[d] for d in dates], dtype=torch.float64)

def windows(dates: list[str], close: torch.Tensor):
    """Rescaled windows (n, 31), the trailing-vol quote of each, and the day each one starts."""
    logret = close.log().diff()
    spot = close[HIST_DAYS:].unfold(0, N_STEPS + 1, 1)
    quote = logret.unfold(0, HIST_DAYS, 1).std(1)[: spot.size(0)] / math.sqrt(DT)
    return (100 * spot / spot[:, :1]).float(), quote.float(), dates[HIST_DAYS:HIST_DAYS + spot.size(0)]


def top_share(pl: torch.Tensor) -> float:
    """Share of E[exp(-P&L)] that comes from the TOP worst windows."""
    w = torch.softmax(-pl.double(), 0)
    return w.topk(min(TOP, w.numel())).values.sum().item()


@torch.no_grad()
def run(dates: list[str], close: torch.Tensor, n_boot: int, note: str) -> dict:
    spot, quote, starts = windows(dates, close)
    lo, hi = VOL_RANGE
    inside = (quote >= lo) & (quote <= hi)
    year = [d[:4] for d in starts]
    samples = {"in_range": inside, "all": torch.ones_like(inside)}
    for name, (a, b) in ERAS.items():
        samples[name] = inside & torch.tensor([a <= y < b for y in year])
    rules = load_rules("refined")
    hedgers = {"delta": BSDelta(), "leland": Leland(), "ww": WhalleyWilmott(), "ww_rv": WhalleyWilmott(use_rv=True), "distilled_common": rules[MIXTURE]}
    hedgers |= {f"nn_{m}_s{s}": load_net(m, s) for m in (*MODELS, MIXTURE) for s in SEEDS}
    hedgers |= {f"rv_{m}_s{s}": load_net(m, s, "rv") for m in ("gbm", "heston", MIXTURE) for s in SEEDS}
    out = {"meta": {"first_window": starts[0], "last_window": starts[-1], "n_windows": len(starts), "n_days": len(dates),
                    "share_below": r((quote < lo).float().mean().item(), 3), "share_above": r((quote > hi).float().mean().item(), 3)},
           "costs": COSTS, "main_cost": MAIN_COST, "block": BLOCK, "top": TOP, "ww_scales": {}, "rows": [], "note": note}
    fam: dict = {"entropic": [], "cvar95": []}
    for cost in COSTS:
        scale = out["ww_scales"][str(cost)] = tuned_ww_scale("gbm", cost)
        hedgers["ww_tuned"] = WhalleyWilmott(scale=scale)
        q = quote.clamp(lo, hi)
        units = {k: rollout(h, spot, q, cost) for k, h in hedgers.items()}
        pl = {k: hedge_pl(spot, u, cost) for k, u in units.items()}
        cp = {k: cost_paid(spot, u, cost) for k, u in units.items()}
        for sname, mask in samples.items():
            n = int(mask.sum())
            if n < 5 * BLOCK or (sname in ERAS and cost != MAIN_COST):
                continue
            sub = {k: x[mask] for k, x in pl.items()}
            boot = Boot(sub, stats=("entropic", "cvar95"), n_boot=n_boot, seed=91, block=BLOCK)
            worst = sub["ww_tuned"].topk(min(TOP, n), largest=False).indices.tolist()
            days = [s for s, m in zip(starts, mask) if m]
            groups = {k: [k] for k in ("delta", "leland", "ww", "ww_tuned", "ww_rv", "distilled_common")}
            groups |= {f"nn_{m}": seeds_of(f"nn_{m}", hedgers) for m in (*MODELS, MIXTURE)}
            groups |= {f"rv_{m}": seeds_of(f"rv_{m}", hedgers) for m in ("gbm", "heston", MIXTURE)}
            row = {"sample": sname, "cost": cost, "n": n, "first": days[0], "last": days[-1],
                   "worst_years": sorted({days[i][:4] for i in worst}), "hedgers": {}}
            for k, ks in groups.items():
                agg = lambda f: sum(f(x) for x in ks) / len(ks)  # noqa: E731
                row["hedgers"][k] = {
                    "price": r(boot.value(ks)), "price_ci": rl(boot.ci(ks)), "cvar95": r(boot.value(ks, "cvar95")), "cvar95_ci": rl(boot.ci(ks, "cvar95")),
                    "std": r(agg(lambda x: sub[x].std().item())), "mean": r(agg(lambda x: sub[x].mean().item())),
                    "cost_paid": r(agg(lambda x: cp[x][mask].mean().item())), "turnover": r(agg(lambda x: turnover(units[x][mask]).mean().item())),
                    "top_share": r(agg(lambda x: top_share(sub[x])), 3),
                }
            for stat, key in (("entropic", "tests"), ("cvar95", "tests_cvar95")):
                row[key] = {f"{k}_vs_{b}": test(boot, groups[k], groups[b], stat, fam[stat])
                            for k in ("nn_mixture", "rv_mixture", "distilled_common") for b in ("ww", "ww_tuned")}
                row[key]["nn_mixture_vs_delta"] = test(boot, groups["nn_mixture"], ["delta"], stat, fam[stat])
            out["rows"].append(row)
            h = row["hedgers"]
            print(f"real {sname} c={cost} n={n}: " + " ".join(f"{k} {h[k]['price']:.3f}/{h[k]['cvar95']:.3f}" for k in ("delta", "ww", "ww_tuned", "nn_mixture", "rv_mixture", "distilled_common"))
                  + f" top{TOP} {h['ww_tuned']['top_share']:.2f}", flush=True)
    for f in fam.values():
        holm(f)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--csv", help="your own daily prices instead of the French library")
    args = p.parse_args()
    t0 = time.time()
    if args.csv:
        res = run(*read_csv(args.csv), args.boot, "computed locally from a user-supplied price file")
    else:
        res = run(*french(), args.boot, "Data: Kenneth R. French Data Library, copyright Eugene F. Fama and Kenneth R. French. "
                  "Only aggregate statistics are published; the returns are not redistributed")
    path = ROOT / "results" / ("realdata_local.json" if args.csv else "realdata.json")
    path.write_text(json.dumps(res, indent=1, allow_nan=False))
    print(f"wrote {path.relative_to(ROOT)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
