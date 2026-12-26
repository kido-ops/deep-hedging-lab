"""Walk-forward test on real markets: a network that has trained for them, against the best
classical hedger chosen the same way. Follow-up to dhlab.realdata.

Why a second test. In the first, the networks had only seen simulated paths with vol between 15%
and 35%, while 70% of the real windows are calmer, and exp(-P&L) in dollars let 30 crash windows
decide the price. The US results of the first test were known when this one was designed, so it is
a second look at the same history, not a fresh one. The dollar/real part is fresh.

PLAN, committed before any result of this module was computed
--------------------------------------------------------------
Networks (+RV band network, 3 seeds, scores averaged over seeds):
  wide - simulated GBM / Merton / Heston mixture, vol 5% to 60%, noisy quote, 2,000 steps
  hist - ``wide`` fine-tuned for 500 steps on real US windows that end before the fold's cutoff
Folds (train before -> test): 1950 -> 1950-1969, 1970 -> 1970-1989, 1990 -> 1990-2009, 2010 -> 2010 on.
Classical: per fold and cost, the best on the training windows of {BS delta, Whalley-Wilmott} x
  {trailing quote, running realised vol} x a grid of band widths.
Score: P&L as a fraction of the option's Black-Scholes premium at the quote, so calm and wild months
  count alike; its entropic risk with aversion 1 (``price``: what the dealer must charge, in premiums).
  Networks are trained and band widths tuned on this same score.
Primary test:   US, all folds pooled, 10 bp, ``hist`` against the classical choice.
Second primary: dollar/real since 2000, 10 bp, the same networks and classical choices with no
  training or tuning on it (each window uses the fold of its date).
Secondary: costs of 5 and 20 bp, each fold, CVaR 95 of the same normalised P&L, ``wide``, named crises,
  and dollar/real with a 6% a year interest differential taken out.
Quotes are clipped to 5%-60% for everyone. Intervals: moving-block bootstrap, blocks of 60 windows;
Holm correction over the two primary tests, and separately over all secondary ones.

Added after the results were known, as a check of the method and not as evidence: ``control`` runs the
same scoring and the same classical choice on simulated markets, where the network should win.

Data: US market factor, Kenneth R. French Data Library (in memory, aggregates only); dollar/real noon
buying rates, Federal Reserve Board H.10 release (public domain).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import time
import urllib.request

import torch

from .hedgers import COST_SCALE, BandNet, BSDelta, WhalleyWilmott, rollout
from .markets import DT, JUMP_MEAN, JUMP_RATE, JUMP_STD, MATURITY, MODELS, Market
from .metrics import Boot, cvar, entropic, hedge_pl, holm, turnover
from .realdata import french, windows
from .study import r, rl, test
from .train import MODEL_DIR, ROOT, noisy_quote

H10 = "https://www.federalreserve.gov/releases/h10/hist/dat00_{}.htm"
VOL_WIDE = (0.05, 0.60)
FOLDS = {"1950": ("1950", "1970"), "1970": ("1970", "1990"), "1990": ("1990", "2010"), "2010": ("2010", "9999")}
COSTS = [0.0005, 0.001, 0.002]
MAIN_COST = 0.001
SCALES = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
SEEDS = [0, 1, 2]
BLOCK = 60
CRISES = {"Kennedy slide": "1962-05-28", "Oil shock": "1974-08-08", "Black Monday": "1987-10-19", "Russia and LTCM": "1998-08-31",
          "Lehman": "2008-09-29", "US downgrade": "2011-08-08", "Covid": "2020-03-12", "Tariffs": "2025-04-03"}


def premium(quote: torch.Tensor) -> torch.Tensor:
    """Black-Scholes price of the at-the-money call at the quoted vol (zero rate)."""
    return 100 * torch.erf(quote * math.sqrt(MATURITY) / (2 * math.sqrt(2)))


def net_path(kind: str, seed: int, fold: str | None = None):
    return MODEL_DIR / f"bandnet_{kind}{'-' + fold if fold else ''}_seed{seed}.pt"


def make_net() -> BandNet:
    return BandNet(use_rv=True, shift=True)


def load(kind: str, seed: int, fold: str | None = None) -> BandNet:
    net = make_net()
    net.load_state_dict(torch.load(net_path(kind, seed, fold), weights_only=True))
    return net.eval()


def sample_cost(gen) -> float:
    u = torch.rand(2, generator=gen).tolist()
    return 0.0 if u[0] < 0.15 else u[1] * COST_SCALE


def sim_batch(n: int, gen):
    """One simulated condition: a market model and a log-uniform vol level, with a noisy quote per path."""
    u = torch.rand(2, generator=gen).tolist()
    vol = VOL_WIDE[0] * (VOL_WIDE[1] / VOL_WIDE[0]) ** u[0]
    m = MODELS[int(u[1] * len(MODELS)) % len(MODELS)]
    rate = min(JUMP_RATE, 0.5 * vol**2 / (JUMP_MEAN**2 + JUMP_STD**2))  # jumps at most half the variance
    return Market(m, vol, jump_rate=rate).simulate(n), noisy_quote(vol, n, gen).clamp(*VOL_WIDE)


def train_net(net: BandNet, batch, steps: int, lr: float, seed: int, n: int = 1024, conditions: int = 8) -> BandNet:
    """``batch(n, gen)`` -> (spot, quote). Loss: mean over sampled costs of the normalised entropic risk."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for step in range(steps):
        data = [batch(n, gen) for _ in range(conditions)]
        costs = [sample_cost(gen) for _ in range(conditions)]
        spot, quote = torch.cat([d[0] for d in data]), torch.cat([d[1] for d in data])
        unit = rollout(net, spot, quote, torch.tensor(costs).repeat_interleave(n))
        loss = torch.stack([entropic(hedge_pl(spot[i * n:(i + 1) * n], unit[i * n:(i + 1) * n], c) / premium(quote[i * n:(i + 1) * n]))
                            for i, c in enumerate(costs)]).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"seed {seed} step {step} loss {loss.item():.4f}", flush=True)
    return net


def past(dates: list[str], starts: list[str], cutoff: str) -> torch.Tensor:
    """Windows whose last day (30 trading days after the start) lies before the cutoff year."""
    first = dates.index(starts[0])
    return torch.tensor([dates[first + i + 30] < cutoff for i in range(len(starts))])


def h10(code: str = "bz") -> tuple[list[str], torch.Tensor]:
    """(dates, rates since 2000) from the Federal Reserve's H.10 history page of one currency; the default is reais per dollar."""
    req = urllib.request.Request(H10.format(code), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return parse_h10(resp.read().decode("latin1"))


def parse_h10(html: str) -> tuple[list[str], torch.Tensor]:
    text = re.sub(r"<[^>]+>", " ", html)
    rows = [(datetime.datetime.strptime(d.title(), "%d-%b-%y").date().isoformat(), float(v)) for d, v in re.findall(r"(\d{1,2}-[A-Za-z]{3}-\d{2})\s+(\d+\.\d+)", text)]
    rows.sort()
    return [d for d, _ in rows], torch.tensor([v for _, v in rows], dtype=torch.float64)


def classical(name: str, scale: float, quote: torch.Tensor):
    """WW at the dealer's actual risk aversion, 1 / premium: the textbook width grows with premium^(1/3)."""
    rv = name.endswith("_rv")
    return BSDelta(use_rv=rv) if name.startswith("delta") else WhalleyWilmott(scale=scale * premium(quote) ** (1 / 3), use_rv=rv)


def candidates():
    return [("delta", 0.0), ("delta_rv", 0.0), *((k, s) for k in ("ww", "ww_rv") for s in SCALES)]


@torch.no_grad()
def score_pl(h, spot, quote, cost):
    u = rollout(h, spot, quote, cost)
    return hedge_pl(spot, u, cost) / premium(quote), turnover(u)


def choose(spot, quote, cost) -> tuple[str, float]:
    risk = {c: entropic(score_pl(classical(*c, quote), spot, quote, cost)[0]).item() for c in candidates()}
    return min(risk, key=risk.get)


@torch.no_grad()
def control(n_boot: int, n: int = 6000) -> list[dict]:
    """The same comparison on simulated markets: ``wide`` against the classical choice made on separate paths."""
    torch.manual_seed(4242)
    gen = torch.Generator().manual_seed(1)

    def pool(k):
        out = []
        for vol in (0.08, 0.12, 0.2, 0.3, 0.45):
            for m in MODELS:
                rate = min(JUMP_RATE, 0.5 * vol**2 / (JUMP_MEAN**2 + JUMP_STD**2))
                out.append((Market(m, vol, jump_rate=rate).simulate(k), noisy_quote(vol, k, gen).clamp(*VOL_WIDE)))
        return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])

    tune, ev, rows = pool(n // 3), pool(n), []
    for cost in COSTS:
        c = choose(*tune, cost)
        pl = {"classical": score_pl(classical(*c, ev[1]), *ev, cost)[0]} | {f"wide_s{s}": score_pl(load("wide", s), *ev, cost)[0] for s in SEEDS}
        boot, ks = Boot(pl, stats=("entropic", "cvar95"), n_boot=n_boot, seed=5), [f"wide_s{s}" for s in SEEDS]
        rows.append({"cost": cost, "n": len(ev[1]), "choice": list(c), "classical": r(boot.value("classical")), "wide": r(boot.value(ks)),
                     "test": test(boot, ks, ["classical"]), "test_cvar95": test(boot, ks, ["classical"], "cvar95")})
    return rows


def fold_of(day: str) -> str:
    return next(f for f, (a, b) in FOLDS.items() if a <= day[:4] < b)


def evaluate(n_boot: int) -> dict:
    dates, level = french()
    spot, quote, starts = windows(dates, level)
    quote = quote.clamp(*VOL_WIDE)
    choice = {c: {f: choose(spot[m], quote[m], c) for f in FOLDS for m in [past(dates, starts, f)]} for c in COSTS}
    print("classical choice", choice, flush=True)
    bd, bl = h10()
    carry = bl * torch.exp(-0.06 * DT * torch.arange(len(bl), dtype=torch.float64))
    markets = {"us": (spot, quote, starts)}
    for k, lv in (("brl", bl), ("brl_carry", carry)):
        s, q, st = windows(bd, lv)
        markets[k] = (s, q.clamp(*VOL_WIDE), st)
    out = {"costs": COSTS, "main_cost": MAIN_COST, "block": BLOCK, "folds": FOLDS, "vol_range": VOL_WIDE, "rows": [], "crises": [],
           "choice": {str(c): {f: list(v) for f, v in d.items()} for c, d in choice.items()}, "meta": {}}
    primary, secondary = [], []
    for mk, (sp, qu, st) in markets.items():
        test_i = torch.tensor([d >= "1950" for d in st])
        sp, qu, st = sp[test_i], qu[test_i], [d for d in st if d >= "1950"]
        folds = [fold_of(d) for d in st]
        out["meta"][mk] = {"n": len(st), "first": st[0], "last": st[-1], "median_quote": r(qu.median().item())}
        for cost in COSTS:
            if mk == "brl_carry" and cost != MAIN_COST:
                continue
            names = ["classical", "delta", *(f"{k}_s{s}" for k in ("wide", "hist") for s in SEEDS)]
            pl = {k: torch.zeros(len(st)) for k in names}
            tv = {k: torch.zeros(len(st)) for k in names}
            for f in FOLDS:
                m = torch.tensor([x == f for x in folds])
                if not m.any():
                    continue
                hs = {"classical": classical(*choice[cost][f], qu[m]), "delta": BSDelta()}
                hs |= {f"wide_s{s}": load("wide", s) for s in SEEDS} | {f"hist_s{s}": load("hist", s, f) for s in SEEDS}
                for k, h in hs.items():
                    pl[k][m], tv[k][m] = score_pl(h, sp[m], qu[m], cost)
            groups = {"delta": ["delta"], "classical": ["classical"], "wide": [f"wide_s{s}" for s in SEEDS], "hist": [f"hist_s{s}" for s in SEEDS]}
            subsets = {"all": torch.ones(len(st), dtype=torch.bool)}
            if cost == MAIN_COST and mk != "brl_carry":
                subsets |= {f: torch.tensor([x == f for x in folds]) for f in FOLDS if f in folds}
            for sub, m in subsets.items():
                boot = Boot({k: x[m] for k, x in pl.items()}, stats=("entropic", "cvar95"), n_boot=n_boot, seed=77, block=BLOCK)
                row = {"market": mk, "sample": sub, "cost": cost, "n": int(m.sum()), "hedgers": {}, "tests": {}, "tests_cvar95": {}}
                for g, ks in groups.items():
                    w = [torch.softmax(-pl[k][m].double(), 0).topk(30).values.sum().item() for k in ks]
                    row["hedgers"][g] = {"price": r(boot.value(ks)), "price_ci": rl(boot.ci(ks)), "cvar95": r(boot.value(ks, "cvar95")),
                                         "std": r(sum(pl[k][m].std().item() for k in ks) / len(ks)), "mean": r(sum(pl[k][m].mean().item() for k in ks) / len(ks)),
                                         "turnover": r(sum(tv[k][m].mean().item() for k in ks) / len(ks)), "top_share": r(sum(w) / len(w), 3),
                                         "seeds": rl([boot.value([k]) for k in ks])}
                for g in ("hist", "wide"):
                    first = g == "hist" and sub == "all" and cost == MAIN_COST and mk != "brl_carry"
                    row["tests"][f"{g}_vs_classical"] = test(boot, groups[g], ["classical"], family=primary if first else secondary)
                    row["tests_cvar95"][f"{g}_vs_classical"] = test(boot, groups[g], ["classical"], "cvar95", family=secondary)
                out["rows"].append(row)
                print(mk, sub, cost, row["n"], {g: (h["price"], h["cvar95"]) for g, h in row["hedgers"].items()}, row["tests"]["hist_vs_classical"]["d"], flush=True)
            if mk == "us" and cost == MAIN_COST:
                for name, day in CRISES.items():
                    i = next(j for j, d in enumerate(st) if d >= day)
                    hit = list(range(i - 30, i))  # every window that was open on that day
                    out["crises"].append({"name": name, "day": day, "n": len(hit),
                                          **{g: r(sum(-pl[k][hit].mean().item() for k in ks) / len(ks)) for g, ks in groups.items()}})
    out["control"] = control(min(n_boot, 500))
    print("control", [(c["cost"], c["classical"], c["wide"], c["test"]["d"]) for c in out["control"]], flush=True)
    holm(primary)
    holm(secondary)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["wide", "hist", "eval"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", choices=list(FOLDS))
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--steps", type=int, help="override, for a smoke test")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    if a.stage == "eval":
        res = evaluate(a.boot)
        (ROOT / "results" / "walkforward.json").write_text(json.dumps(res, indent=1, allow_nan=False))
        print(f"wrote results/walkforward.json in {time.time() - t0:.0f}s")
        return
    torch.manual_seed(a.seed)
    if a.stage == "wide":
        net = train_net(make_net(), sim_batch, a.steps or 2000, 2e-3, a.seed)
        path = net_path("wide", a.seed)
    else:
        dates, level = french()
        spot, quote, starts = windows(dates, level)
        m = past(dates, starts, a.fold)
        sp, qu = spot[m], quote[m].clamp(*VOL_WIDE)
        print(f"fold {a.fold}: {len(sp)} training windows")

        def batch(n, gen):
            i = torch.randint(0, len(sp), (n,), generator=gen)
            return sp[i], qu[i]

        net = train_net(load("wide", a.seed).train(), batch, a.steps or 500, 5e-4, a.seed)
        path = net_path("hist", a.seed, a.fold)
    if a.steps:
        print("smoke test: not saved")
        return
    torch.save(net.state_dict(), path)
    print(f"saved {path.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
