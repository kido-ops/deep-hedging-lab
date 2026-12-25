"""The network that never bets: trained with its position held between 0 and 1 share, tested on currencies no one looked at.

dhlab.diagnostics found, after the fact, that the network fine-tuned on real US returns (``hist``) sometimes holds more than one
share per call sold, and that cutting the excess helped on the two markets already studied. Here the limit is part of the network
from the start of the fine-tuning, and it is judged on data that played no part in finding the problem.

PLAN, committed before any result of this module was computed
--------------------------------------------------------------
Network: ``limit`` - the same start (``wide``), past US windows, 500 steps, learning rate, seeds and folds as ``hist``; the only
  change is that every position is clamped to [0, 1], in training and in testing.
Fresh markets: the 12 floating currencies of the Federal Reserve's H.10 release listed in CURRENCIES, 2000 on, each quoted as published.
  Left out in advance: pegged or tightly managed currencies, the Danish krone (tied to the euro), and the Brazilian real (already used).
Rules, score and costs as in dhlab.walkforward: each window uses the networks and the classical hedger of its date's fold, all chosen
  on past US data; P&L as a fraction of the premium; entropic risk with aversion 1; 10 bp. Every window of every currency weighs the same.
Primary tests (Holm over the two):
  T1  ``limit`` against ``hist``: does the limit help on markets that did not suggest it?
  T2  ``limit`` against the best classical hedger chosen on the past: is there an edge on real markets once the bet is gone?
Intervals: moving-block bootstrap over calendar dates, blocks of 60, drawing all currencies of a date together, because they
  share the dollar and move together. 2,000 draws.
Described, not tested: each currency; costs of 5 and 20 bp; CVaR 95; ``wide`` and delta; T1 and T2 leaving out one currency at a time
  (the Swiss franc of January 2015 alone may rule the entropic price); the share of days above one share; the smallest saving T2 could
  detect; and the two markets already seen, US stocks and dollar/real, which are not fresh.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from .diagnostics import Capped
from .hedgers import BSDelta, rollout
from .metrics import cvar, hedge_pl, holm
from .realdata import french, windows
from .study import r, rl
from .train import ROOT
from .walkforward import BLOCK, COSTS, FOLDS, MAIN_COST, SEEDS, VOL_WIDE, choose, classical, fold_of, h10, load, net_path, past, premium, train_net

CURRENCIES = {"eu": "Euro", "ja": "Japanese yen", "uk": "British pound", "ca": "Canadian dollar", "sz": "Swiss franc", "al": "Australian dollar",
              "nz": "New Zealand dollar", "sd": "Swedish krona", "no": "Norwegian krone", "mx": "Mexican peso", "sf": "South African rand", "ko": "Korean won"}
GROUPS = ["delta", "classical", "wide", "hist", "limit"]
NETS = ("wide", "hist", "limit")
KEYS = {g: [f"{g}_s{s}" for s in SEEDS] if g in NETS else [g] for g in GROUPS}


def policies(fold: str, choice, quote) -> dict:
    hs = {"delta": BSDelta(), "classical": classical(*choice, quote)}
    for s in SEEDS:
        hs |= {f"wide_s{s}": load("wide", s), f"hist_s{s}": load("hist", s, fold), f"limit_s{s}": Capped(load("limit", s, fold))}
    return hs


def score(market, choice, cost) -> tuple[dict, dict]:
    """P&L (fraction of the premium) of every hedger on every window, and the share of days each holds more than one share."""
    spot, quote, starts = market
    folds = [fold_of(d) for d in starts]
    pl = {k: torch.zeros(len(starts), dtype=torch.float64) for ks in KEYS.values() for k in ks}
    over = dict.fromkeys(pl, 0.0)
    for f in sorted(set(folds)):
        m = torch.tensor([x == f for x in folds])
        for k, h in policies(f, choice[f], quote[m]).items():
            u = rollout(h, spot[m], quote[m], cost)
            pl[k][m] = (hedge_pl(spot[m], u, cost) / premium(quote[m])).double()
            over[k] += (u[:, :-1] > 1.01).double().mean(1).sum().item() / len(starts)
    return pl, over


class Panel:
    """Windows of several markets lined up by starting date, so that a date is drawn with all its markets."""

    def __init__(self, scored: dict[str, dict], starts: dict[str, list[str]], n_boot: int, seed: int = 91) -> None:
        self.markets = list(scored)
        dates = sorted(set().union(*(starts[m] for m in self.markets)))
        at = {d: i for i, d in enumerate(dates)}
        self.n = len(dates)
        self.pos = {m: torch.tensor([at[d] for d in starts[m]]) for m in self.markets}
        self.pl = scored
        gen = torch.Generator().manual_seed(seed)
        first = torch.randint(0, self.n - BLOCK + 1, (n_boot, -(-self.n // BLOCK)), generator=gen)
        self.idx = (first.unsqueeze(-1) + torch.arange(BLOCK)).reshape(n_boot, -1)[:, : self.n]

    def by_date(self, k: str, markets) -> tuple[torch.Tensor, torch.Tensor]:
        num, cnt = torch.zeros(self.n, dtype=torch.float64), torch.zeros(self.n, dtype=torch.float64)
        for m in markets:
            num.index_add_(0, self.pos[m], torch.exp(-self.pl[m][k]))
            cnt.index_add_(0, self.pos[m], torch.ones_like(self.pl[m][k]))
        return num, cnt

    def price(self, keys, markets=None) -> tuple[float, torch.Tensor]:
        """Entropic price of all windows pooled, seed mean, with its bootstrap draws."""
        point, draws = 0.0, 0.0
        for k in keys:
            num, cnt = self.by_date(k, markets or self.markets)
            point += (num.sum() / cnt.sum()).log().item() / len(keys)
            draws = draws + (num[self.idx].sum(1) / cnt[self.idx].sum(1)).log() / len(keys)
        return point, draws

    def diff(self, a, b, markets=None) -> dict:
        (pa, da), (pb, db) = self.price(a, markets), self.price(b, markets)
        d = da - db
        lo, hi = torch.quantile(d, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        se = d.std().item()
        return {"d": [pa - pb, lo, hi], "se": se, "p": math.erfc(abs(pa - pb) / se / math.sqrt(2)) if se > 0 else 1.0}


@torch.no_grad()
def evaluate(n_boot: int) -> dict:
    dates, level = french()
    spot, quote, starts = windows(dates, level)
    quote = quote.clamp(*VOL_WIDE)
    choice = {c: {f: choose(spot[m], quote[m], c) for f in FOLDS for m in [past(dates, starts, f)]} for c in COSTS}
    keep = torch.tensor([d >= "1950" for d in starts])
    markets = {"us": (spot[keep], quote[keep], [d for d in starts if d >= "1950"])}
    for code in ("bz", *CURRENCIES):
        s, q, st = windows(*h10(code))
        markets[code] = (s, q.clamp(*VOL_WIDE), st)
    fresh = list(CURRENCIES)
    out: dict = {"cost": MAIN_COST, "costs": COSTS, "block": BLOCK, "names": CURRENCIES, "pooled": [], "markets": [], "leave_one_out": []}
    clean = lambda t: t | {"d": rl(t["d"])}  # noqa: E731
    for cost in COSTS:
        main = cost == MAIN_COST
        scored = {m: score(markets[m], choice[cost], cost) for m in (markets if main else fresh)}
        panel = Panel({m: scored[m][0] for m in fresh}, {m: markets[m][2] for m in fresh}, n_boot)
        pooled = {k: torch.cat([scored[m][0][k] for m in fresh]) for k in scored["eu"][0]}
        row = {"cost": cost, "n": len(pooled["delta"]), "first": min(markets[m][2][0] for m in fresh), "last": max(markets[m][2][-1] for m in fresh),
               "price": {g: r(panel.price(ks)[0]) for g, ks in KEYS.items()}, "cvar95": {g: r(sum(cvar(pooled[k]).item() for k in ks) / len(ks)) for g, ks in KEYS.items()},
               "tests": {"limit_vs_hist": clean(panel.diff(KEYS["limit"], KEYS["hist"])), "limit_vs_classical": clean(panel.diff(KEYS["limit"], KEYS["classical"])),
                         "hist_vs_classical": clean(panel.diff(KEYS["hist"], KEYS["classical"])), "wide_vs_classical": clean(panel.diff(KEYS["wide"], KEYS["classical"]))}}
        if main:
            holm([row["tests"]["limit_vs_hist"], row["tests"]["limit_vs_classical"]])
            row["mde80"] = r((1.96 + 0.8416) * row["tests"]["limit_vs_classical"]["se"])
            w = torch.softmax(-pooled["classical"], 0)
            size = [len(markets[m][2]) for m in fresh]
            row["weight"] = {m: r(x.sum().item(), 3) for m, x in zip(fresh, w.split(size))}
            row["over"] = {g: r(sum(scored[m][1][k] * n for m, n in zip(fresh, size) for k in KEYS[g]) / sum(size) / len(KEYS[g]), 4) for g in NETS}
            for m in markets:
                one = Panel({m: scored[m][0]}, {m: markets[m][2]}, n_boot)
                out["markets"].append({"market": m, "fresh": m in fresh, "n": len(markets[m][2]), "price": {g: r(one.price(ks)[0]) for g, ks in KEYS.items()},
                                       **{t: rl(one.diff(KEYS["limit"], KEYS[b])["d"]) for t, b in (("vs_hist", "hist"), ("vs_classical", "classical"))}})
            for m in fresh:
                rest = [x for x in fresh if x != m]
                out["leave_one_out"].append({"without": m, "vs_hist": rl(panel.diff(KEYS["limit"], KEYS["hist"], rest)["d"]), "vs_classical": rl(panel.diff(KEYS["limit"], KEYS["classical"], rest)["d"])})
        out["pooled"].append(row)
        print(json.dumps(row), flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["train", "eval"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", choices=list(FOLDS))
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    if a.stage == "eval":
        (ROOT / "results" / "limits.json").write_text(json.dumps(evaluate(a.boot), indent=1, allow_nan=False))
        print(f"wrote results/limits.json in {time.time() - t0:.0f}s")
        return
    dates, level = french()
    spot, quote, starts = windows(dates, level)
    m = past(dates, starts, a.fold)
    sp, qu = spot[m], quote[m].clamp(*VOL_WIDE)

    def batch(n, gen):
        i = torch.randint(0, len(sp), (n,), generator=gen)
        return sp[i], qu[i]

    net = load("wide", a.seed).train()
    train_net(Capped(net), batch, 500, 5e-4, a.seed)
    torch.save(net.state_dict(), net_path("limit", a.seed, a.fold))
    print(f"saved {net_path('limit', a.seed, a.fold).name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
