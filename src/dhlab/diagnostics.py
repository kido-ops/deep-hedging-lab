"""Why is there no reliable edge on real markets? Follow-up to dhlab.walkforward.

PLAN, committed before any result of this module was computed
--------------------------------------------------------------
Everything here is exploratory: the walk-forward results on US stocks and dollar/real were known.
Same windows, folds, score (P&L as a fraction of the premium, entropic risk, 10 bp) and bootstrap as there.

Three confirmatory-style tests, Holm-corrected together:
  T1, T2  US and dollar/real: the network (``hist``) against the best classical hedger when that hedger may also
          hold a fixed fraction h of the Black-Scholes delta (``tilt``: h in TILTS, any band width, chosen on the
          past only). If a fixed haircut is what a network learns on real data (Chen et al. 2026; Ruf and Wang
          2022), this rival should close whatever gap is left.
  T3      US: a network fine-tuned on past windows with the average return of the training period removed
          (``flat``) against ``hist``. If chasing the equity premium is what hurts ``hist`` (Buehler et al. 2021),
          ``flat`` should be cheaper. Removing the mean is a simple stand-in for their change of measure.
Descriptive, no significance claimed:
  power   - the smallest saving this test would detect 80% of the time, and its chance of detecting the saving seen
            on simulated markets; the interval for block lengths of 1 to 500 windows.
  regimes - saving by market direction during the window (known only afterwards) and by the quote against the
            median quote of the past.
  gap     - what the network does differently: average position minus delta by moneyness and days left, on the
            windows it was tested on.
  mcs     - model confidence set (Hansen, Lunde and Nason 2011) at 90%: the hedgers that cannot be told apart from
            the best one. Loss: exp(-normalised P&L), whose mean orders hedgers as the entropic price does.
  traces  - three dollar/real episodes, day by day (public-domain data, so the path itself can be shown).

Added after the results above were seen (post hoc, so a lead and not evidence): ``gap`` showed the network holding more than one
share per option sold when the price is far above the strike, which no hedge of a call needs. ``capped`` replays the same networks
with the position limited to between 0 and 1 share, and ``over`` counts how often the limit binds.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from .hedgers import CALL, Hedger, BSDelta, clamp, product_delta, product_gamma, rollout, ww_width
from .markets import DT, N_STEPS, STRIKE
from .metrics import Boot, entropic, holm
from .realdata import french, windows
from .study import r, rl, test
from .train import ROOT
from .walkforward import (BLOCK, FOLDS, MAIN_COST, SCALES, SEEDS, VOL_WIDE, choose, classical, fold_of, h10, load, net_path, past, premium,
                          score_pl, train_net)

TILTS = [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1]
BLOCKS = [1, 20, 60, 125, 250, 500]
EPISODES = {"Brazil's 2002 election": "2002-10-10", "Lehman": "2008-09-29", "Covid": "2020-03-12"}
Z_EDGES = [-math.inf, -2, -1, -0.33, 0.33, 1, 2, math.inf]  # log(S/K) / (quote * sqrt(time left))
DAY_EDGES = [30, 24, 18, 12, 6, 0]  # days left
GROUPS = ["delta", "classical", "tilt", "wide", "hist", "flat"]


class Tilted(Hedger):
    """A Whalley-Wilmott band around h times the Black-Scholes delta, at the dealer's risk aversion (1 / premium)."""

    name = "tilted"

    def __init__(self, h: float, scale: float, quote: torch.Tensor) -> None:
        super().__init__()
        self.h, self.w = h, scale * premium(quote) ** (1 / 3)

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        d = self.h * product_delta(CALL, log_moneyness, tau, vol)
        w = self.w * ww_width(product_gamma(CALL, log_moneyness, tau, vol), STRIKE * log_moneyness.exp(), cost, a=1.0)
        return clamp(prev, d - w, d + w)


class Capped(Hedger):
    """Any hedger, never holding less than 0 or more than 1 share per call sold."""

    name = "capped"

    def __init__(self, inner: Hedger) -> None:
        super().__init__()
        self.inner = inner

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        return self.inner.step(log_moneyness, tau, vol, cost, prev, rv=rv).clamp(0.0, 1.0)


def choose_tilt(spot, quote, cost) -> tuple[float, float]:
    risk = {(h, s): entropic(score_pl(Tilted(h, s, quote), spot, quote, cost)[0]).item() for h in TILTS for s in (0.0, *SCALES)}
    return min(risk, key=risk.get)


def flatten(spot: torch.Tensor) -> torch.Tensor:
    """The same windows with the average daily log growth of exp(return) taken out, so the stock earns nothing on average."""
    ret = (spot[:, 1:] / spot[:, :-1]).log()
    mu = ret.exp().mean().log()
    return torch.cat([spot[:, :1], spot[:, :1] * torch.exp(torch.cumsum(ret - mu, 1))], 1)


def power(effect: float, se: float) -> float:
    """Two-sided 5% test, normal approximation."""
    cdf = lambda x: 0.5 * math.erfc(-x / math.sqrt(2))  # noqa: E731
    return cdf(effect / se - 1.96) + cdf(-effect / se - 1.96)


def confidence_set(loss: dict[str, torch.Tensor], n_boot: int, block: int, level: float = 0.10, seed: int = 11) -> dict:
    """Hansen-Lunde-Nason with the T_max statistic and a moving-block bootstrap: MCS p-value of each hedger."""
    names = list(loss)
    x = torch.stack([loss[k].double() for k in names])
    n, gen = x.size(1), torch.Generator().manual_seed(seed)
    csum = torch.cat([torch.zeros(len(names), 1, dtype=torch.float64), x.cumsum(1)], 1)
    starts = torch.randint(0, n - block + 1, (n_boot, n // block), generator=gen)
    boot = (csum[:, starts + block] - csum[:, starts]).sum(-1) / (block * (n // block))  # (hedgers, draws)
    mean, alive, pvals, running = x.mean(1), list(range(len(names))), {}, 0.0
    while len(alive) > 1:
        m, b = mean[alive], boot[alive]
        d, db = m - m.mean(), b - b.mean(0)
        se = (db - d[:, None]).square().mean(1).sqrt()
        t, tb = d / se, ((db - d[:, None]) / se[:, None]).max(0).values
        worst = int(t.argmax())
        running = max(running, (tb >= t[worst]).double().mean().item())
        pvals[names[alive[worst]]] = running
        alive.pop(worst)
    pvals[names[alive[0]]] = 1.0
    return {k: {"p": r(p, 3), "in": p >= level} for k, p in pvals.items()}


@torch.no_grad()
def evaluate(n_boot: int) -> dict:
    dates, level = french()
    spot, quote, starts = windows(dates, level)
    quote, c = quote.clamp(*VOL_WIDE), MAIN_COST
    mask = {f: past(dates, starts, f) for f in FOLDS}
    choice = {f: choose(spot[m], quote[m], c) for f, m in mask.items()}
    tilt = {f: choose_tilt(spot[m], quote[m], c) for f, m in mask.items()}
    median = {f: quote[m].median().item() for f, m in mask.items()}
    print("tilt", tilt, flush=True)
    bd, bl = h10()
    out = {"cost": c, "block": BLOCK, "folds": FOLDS, "tilt": {f: list(v) for f, v in tilt.items()}, "choice": {f: list(v) for f, v in choice.items()}, "markets": {}, "traces": []}
    family: list = []
    sim = -next(x for x in json.loads((ROOT / "results" / "walkforward.json").read_text())["control"] if x["cost"] == c)["test"]["d"][0]
    for mk, (sp, qu, st) in {"us": (spot, quote, starts), "brl": windows(bd, bl)}.items():
        keep = torch.tensor([d >= "1950" for d in st])
        sp, qu, st = sp[keep], qu[keep].clamp(*VOL_WIDE), [d for d in st if d >= "1950"]
        folds = [fold_of(d) for d in st]
        seeds = {k: [f"{k}_s{s}" for s in SEEDS] for k in ("wide", "hist", "flat")}
        names = {g: seeds.get(g, [g]) for g in GROUPS}
        caps = {f"{g}_cap": [f"{g}_cap_s{s}" for s in SEEDS] for g in ("wide", "hist")}
        pl = {k: torch.zeros(len(st)) for ks in (*names.values(), *caps.values()) for k in ks}
        unit = {k: torch.zeros(len(st), N_STEPS + 1) for k in pl}
        for f in sorted(set(folds)):
            m = torch.tensor([x == f for x in folds])
            hs = {"delta": BSDelta(), "classical": classical(*choice[f], qu[m]), "tilt": Tilted(*tilt[f], qu[m])}
            hs |= {f"{k}_s{s}": load(k, s, None if k == "wide" else f) for k in seeds for s in SEEDS}
            hs |= {f"{k}_cap_s{s}": Capped(hs[f"{k}_s{s}"]) for k in ("wide", "hist") for s in SEEDS}
            for k, h in hs.items():
                pl[k][m] = score_pl(h, sp[m], qu[m], c)[0]
                unit[k][m] = rollout(h, sp[m], qu[m], c)
        boot = Boot(pl, stats=("entropic",), n_boot=n_boot, seed=77, block=BLOCK)
        M = {"n": len(st), "first": st[0], "last": st[-1], "price": {g: r(boot.value(ks)) for g, ks in names.items()}, "tests": {}}
        for a, b in (("hist", "classical"), ("hist", "tilt"), ("tilt", "classical"), ("flat", "hist"), ("flat", "classical")):
            listed = (a, b) == ("hist", "tilt") or (mk == "us" and (a, b) == ("flat", "hist"))
            M["tests"][f"{a}_vs_{b}"] = test(boot, names[a], names[b], family=family if listed else None)
        held = torch.stack([unit[k][:, :-1] for k in names["hist"]])
        M["capped"] = {"price": {g: r(boot.value(ks)) for g, ks in caps.items()}, "over": r((held > 1.01).float().mean().item(), 4), "under": r((held < -0.01).float().mean().item(), 4),
                       "max": r(held.max().item(), 3), "tests": {f"{g}_vs_{b}": test(boot, caps[g], names[b]) for g, b in (("hist_cap", "hist"), ("hist_cap", "classical"), ("wide_cap", "wide"), ("wide_cap", "classical"))}}
        print(mk, "capped", M["capped"], flush=True)
        # power
        se = M["tests"]["hist_vs_classical"]["se"]
        M["power"] = {"se": r(se), "mde80": r((1.96 + 0.8416) * se), "sim_effect": r(sim), "at_sim": r(power(sim, se), 3),
                      "curve": [[r(e, 3), r(power(e, se), 3)] for e in [i * 0.01 for i in range(0, 41)]]}
        M["blocks"] = []
        for b in BLOCKS:
            bb = Boot({k: pl[k] for k in (*names["hist"], "classical")}, stats=("entropic",), n_boot=n_boot, seed=78, block=b)
            M["blocks"].append({"block": b, "d": rl(bb.diff(names["hist"], ["classical"])["d"])})
        # regimes
        up, wild = sp[:, -1] > sp[:, 0], qu > torch.tensor([median[f] for f in folds])
        M["regimes"] = []
        for name, m in {"up_calm": up & ~wild, "up_wild": up & wild, "down_calm": ~up & ~wild, "down_wild": ~up & wild}.items():
            # resample blocks of the full history, then score only the windows of this regime
            M["regimes"].append({"name": name, "n": int(m.sum()), "d": rl(masked_diff(pl, names["hist"], ["classical"], m, n_boot))})
        # what the network does differently
        lm = (sp[:, :-1] / 100).log()
        left = torch.arange(N_STEPS, 0, -1)
        z = lm / (qu[:, None] * torch.sqrt(left * DT))
        gap = sum(unit[k] for k in names["hist"])[:, :-1] / len(SEEDS) - unit["delta"][:, :-1]
        cells = []
        for hi_d, lo_d in zip(DAY_EDGES, DAY_EDGES[1:]):
            col = (left <= hi_d) & (left > lo_d)
            cells.append([[r(gap[:, col][q].mean().item()) if q.sum() >= 200 else None, int(q.sum())]
                          for zl, zh in zip(Z_EDGES, Z_EDGES[1:]) for q in [(z[:, col] > zl) & (z[:, col] <= zh)]])
        M["gap"] = {"days": DAY_EDGES, "z": [None if math.isinf(v) else v for v in Z_EDGES], "cells": cells, "mean": r(gap.mean().item())}
        M["mcs"] = confidence_set({g: sum(torch.exp(-pl[k].double()) for k in ks) / len(ks) for g, ks in names.items()}, n_boot, BLOCK)
        out["markets"][mk] = M
        print(mk, M["price"], {k: t["d"] for k, t in M["tests"].items()}, M["power"]["mde80"], M["power"]["at_sim"], M["mcs"], flush=True)
        if mk == "brl":
            for name, day in EPISODES.items():
                i = next(j for j, d in enumerate(st) if d >= day) - 15  # the event falls halfway through the window
                scale = 1 / premium(qu[i:i + 1]).item()
                tr = {"name": name, "day": day, "start": st[i], "quote": r(qu[i].item()), "event": 15, "spot": rl(sp[i].tolist()), "units": {}, "pl": {}}
                for g in ("delta", "classical", "hist"):
                    u = sum(unit[k][i] for k in names[g]) / len(names[g])
                    trade = torch.cat([u[:1], u[:-1].diff()]).abs()
                    gains = torch.cat([torch.zeros(1), torch.cumsum(u[:-1] * sp[i].diff() - c * trade * sp[i][:-1], 0)])
                    tr["units"][g], tr["pl"][g] = rl(u[:-1].tolist()), rl(((gains - option_value(sp[i], qu[i])) * scale).tolist())
                out["traces"].append(tr)
    holm(family)
    return out


def option_value(path: torch.Tensor, quote: torch.Tensor) -> torch.Tensor:
    """Black-Scholes value of the call along the path at the quoted vol, so the P&L can be marked every day."""
    tau = (torch.arange(N_STEPS, -1, -1) * DT).clamp(min=1e-12)
    sd = quote * tau.sqrt()
    d1 = (path / 100).log() / sd + sd / 2
    cdf = torch.special.ndtr
    return torch.where(tau > 1e-9, path * cdf(d1) - 100 * cdf(d1 - sd), (path - 100).clamp(min=0))


def masked_diff(pl, a, b, mask, n_boot, seed=79, chunk=50) -> list[float]:
    """Entropic price of ``a`` minus ``b`` on the masked windows: point and 95% interval, blocks drawn from the whole history."""
    n, gen, w = len(mask), torch.Generator().manual_seed(seed), mask.double()
    num = {k: torch.exp(-pl[k].double()) * w for k in (*a, *b)}
    price = lambda ks, idx: sum((num[k][idx].sum(-1) / w[idx].sum(-1)).log() for k in ks) / len(ks)  # noqa: E731
    draws = []
    for _ in range(0, n_boot, chunk):
        s = torch.randint(0, n - BLOCK + 1, (chunk, -(-n // BLOCK)), generator=gen)
        idx = (s.unsqueeze(-1) + torch.arange(BLOCK)).reshape(chunk, -1)[:, :n]
        draws.append(price(a, idx) - price(b, idx))
    d, every = torch.cat(draws), torch.arange(n)
    return [(price(a, every) - price(b, every)).item(), *torch.quantile(d, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["flat", "eval"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fold", choices=list(FOLDS))
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.time()
    if a.stage == "eval":
        res = evaluate(a.boot)
        (ROOT / "results" / "diagnostics.json").write_text(json.dumps(res, indent=1, allow_nan=False))
        print(f"wrote results/diagnostics.json in {time.time() - t0:.0f}s")
        return
    dates, level = french()
    spot, quote, starts = windows(dates, level)
    m = past(dates, starts, a.fold)
    sp, qu = flatten(spot[m]), quote[m].clamp(*VOL_WIDE)

    def batch(n, gen):
        i = torch.randint(0, len(sp), (n,), generator=gen)
        return sp[i], qu[i]

    torch.manual_seed(a.seed)
    net = train_net(load("wide", a.seed).train(), batch, 500, 5e-4, a.seed)  # same steps, rate and draws as ``hist``
    path = net_path("flat", a.seed, a.fold)
    torch.save(net.state_dict(), path)
    print(f"saved {path.name} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
