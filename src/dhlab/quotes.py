"""Both sides of the market: what the dealer must charge to sell the call, and what they can pay to buy it.

PLAN, committed before any result of this module was computed
--------------------------------------------------------------
Until now the dealer only sold the call. Here a second set of band networks (3 seeds per market model, same size, budget
and training ranges as the study's) learns to hedge a call the dealer *owns*. With exponential utility (aversion 1):
    ask = entropic risk of the hedged short call;   bid = minus the entropic risk of the hedged long call.
Ask minus bid is the narrowest quote at which the dealer is no worse off on either side: it is made only of trading cost and
of the risk no hedge removes. The idea of pricing both sides with deep hedging follows Carbonneau and Godin (2021), who look
for the price that makes the two risks equal; here each side keeps its own price.

Same paths for every hedger and both sides; markets GBM, Merton, Heston at 20% vol; costs 5, 10, 20, 30 bp.
Rivals: BS delta, textbook Whalley-Wilmott, and Whalley-Wilmott with its width tuned separately for each side.
Tests (one Holm family of 24): the network's ask-bid spread against textbook and against tuned Whalley-Wilmott in each of the 12 cells.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from .hedgers import BSDelta, WhalleyWilmott, rollout
from .markets import CALL, LONG, MODELS, Market
from .metrics import Boot, entropic, hedge_pl, holm
from .study import BELIEVED_VOL, SEEDS, TUNE_PATHS, WW_SCALES, r, rl
from .train import ROOT, load_net

COSTS = [0.0005, 0.001, 0.002, 0.003]
SIDES = {"ask": CALL, "bid": LONG}
RIVALS = ["delta", "ww", "ww_tuned"]


def tuned(model: str, cost: float, product) -> float:
    spot = Market(model, BELIEVED_VOL).simulate(TUNE_PATHS, generator_seed=5000 + MODELS.index(model))
    risk = {k: entropic(hedge_pl(spot, rollout(WhalleyWilmott(scale=k, product=product), spot, BELIEVED_VOL, cost), cost, product)).item() for k in WW_SCALES}
    return min(risk, key=risk.get)


@torch.no_grad()
def run(n_paths: int, n_boot: int) -> dict:
    out: dict = {"n_paths": n_paths, "vol": BELIEVED_VOL, "rows": []}
    family = []
    for mi, model in enumerate(MODELS):
        spot = Market(model, BELIEVED_VOL).simulate(n_paths, generator_seed=8100 + mi)
        for cost in COSTS:
            pl, scale = {}, {}
            for side, prod in SIDES.items():
                scale[side] = tuned(model, cost, prod)
                hs = {"delta": BSDelta(prod), "ww": WhalleyWilmott(product=prod), "ww_tuned": WhalleyWilmott(scale=scale[side], product=prod)}
                hs |= {f"nn_s{s}": load_net(model, s, product=prod.name) for s in SEEDS}
                for k, h in hs.items():
                    pl[f"{side}_{k}"] = hedge_pl(spot, rollout(h, spot, BELIEVED_VOL, cost), cost, prod)
            boot = Boot(pl, stats=("entropic",), n_boot=n_boot, seed=81 + mi)
            names = lambda side, h: [f"{side}_nn_s{s}" for s in SEEDS] if h == "nn" else [f"{side}_{h}"]  # noqa: E731
            row = {"model": model, "cost": cost, "ww_scale": scale, "hedgers": {}, "tests": {}}
            draws = {}
            for h in (*RIVALS, "nn"):
                (a, da), (b, db) = (boot._get(names(side, h), "entropic") for side in SIDES)
                draws[h] = (a + b, (da + db).double())
                lo, hi = torch.quantile(draws[h][1], torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
                row["hedgers"][h] = {"ask": r(a), "bid": r(-b), "spread": r(a + b), "spread_ci": rl([lo, hi])}
            for rival in ("ww", "ww_tuned"):
                row["tests"][f"nn_vs_{rival}"] = t = spread_test(draws["nn"], draws[rival])
                family.append(t)
            out["rows"].append(row)
            print(model, cost, {h: (v["bid"], v["ask"], v["spread"]) for h, v in row["hedgers"].items()}, {k: t["d"] for k, t in row["tests"].items()}, flush=True)
    holm(family)
    return out


def spread_test(a, b) -> dict:
    """Paired difference of two spreads from shared bootstrap draws: same recipe as Boot.diff."""
    point, d = a[0] - b[0], a[1] - b[1]
    lo, hi = torch.quantile(d, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    se = d.std().item()
    return {"d": rl([point, lo, hi]), "p": math.erfc(abs(point) / se / math.sqrt(2)) if se else 1.0, "se": se}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paths", type=int, default=100_000)
    p.add_argument("--boot", type=int, default=2000)
    a = p.parse_args()
    t0 = time.time()
    res = run(a.paths, a.boot)
    (ROOT / "results" / "quotes.json").write_text(json.dumps(res, indent=1, allow_nan=False))
    print(f"wrote results/quotes.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
