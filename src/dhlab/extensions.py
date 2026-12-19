"""Second study: what information buys, and a payoff the formulas were not built for.

Writes results/extensions.json. Same conventions as study.py: fresh paths, every
hedger on the same paths, network results averaged over three training seeds,
paired bootstrap intervals, Holm-adjusted tests per table.

1. information - three networks per market model, identical training budget:
     nn      the base band network, trained with the true vol as its quote;
     robust  trained with a noisy quote (sd 25% in log) and a movable band centre;
     rv      as robust, plus the path's own EWMA realised vol as an input.
   and the classical hedgers given the *same* realised vol (delta_rv, ww_rv and a
   tuned-width ww_rv), so the rv network's edge splits into
     information = ww_rv_tuned vs ww_tuned   (what the extra input is worth to a formula)
     learning    = rv vs ww_rv_tuned         (what the network adds with equal information)
   Evaluated (a) with the true vol quoted, (b) with the quote stuck at 20% while
   the true vol moves, (c) with a random quote error like the one seen in training,
   and (d) across market models.
2. spread - the 100/105 call spread, whose gamma changes sign: delta, textbook
   and tuned Whalley-Wilmott, and a band network trained on the spread.
"""
from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache

import torch

from .hedgers import BSDelta, NoHedge, WhalleyWilmott, rollout
from .markets import MODELS, SPREAD, Market
from .metrics import Boot, cost_paid, cvar, decompose, entropic, hedge_pl, holm, turnover
from .study import COSTS, CROSS_COST, SEEDS, TRUE_VOLS, TUNE_PATHS, WW_SCALES, Run, r, rl, seeds_of, test, tuned_ww_scale
from .train import MIXTURE, QUOTE_CLIP, QUOTE_NOISE, ROOT, load_net

RESULTS = ROOT / "results"
BELIEVED_VOL = 0.2
INFO_COSTS = [0.001, 0.003]
VARIANT_NAMES = {"base": "nn", "robust": "robust", "rv": "rv"}
CLASSICAL = ["delta", "delta_rv", "ww", "ww_tuned", "ww_rv", "ww_rv_tuned"]
NETS = ["nn", "robust", "rv"]
INFO_PAIRS = [
    ("rv", "robust"),        # value of realised vol to a network
    ("rv", "ww_rv_tuned"),   # learning, with equal information
    ("ww_rv_tuned", "ww_tuned"),  # value of realised vol to the formula
    ("rv", "nn"),
    ("robust", "nn"),        # price of training for a wrong quote
]


@lru_cache(maxsize=None)
@torch.no_grad()
def tuned_spread_scale(model: str, cost: float, vol: float = BELIEVED_VOL) -> float:
    if cost == 0:
        return 1.0
    spot = Market(model, vol).simulate(TUNE_PATHS, generator_seed=6000 + MODELS.index(model))
    risks = {
        k: entropic(hedge_pl(spot, rollout(WhalleyWilmott(scale=k, product=SPREAD), spot, vol, cost), cost, SPREAD)).item()
        for k in WW_SCALES
    }
    return min(risks, key=risks.get)


def classical(model: str, cost: float) -> dict:
    return {
        "delta": BSDelta(), "delta_rv": BSDelta(use_rv=True), "ww": WhalleyWilmott(),
        "ww_tuned": WhalleyWilmott(scale=tuned_ww_scale(model, cost)),
        "ww_rv": WhalleyWilmott(use_rv=True),
        "ww_rv_tuned": WhalleyWilmott(scale=tuned_ww_scale(model, cost, use_rv=True), use_rv=True),
    }


def information(n_paths: int, n_boot: int) -> dict:
    nets = {(v, m, s): load_net(m, s, v) for v in VARIANT_NAMES for m in MODELS for s in SEEDS}
    rv_mix = {s: load_net(MIXTURE, s, "rv") for s in SEEDS}
    out: dict = {"in_model": [], "wrong_vol": [], "noisy_quote": [], "cross": []}

    def family(model: str) -> dict:
        return {f"{short}_s{s}": nets[(v, model, s)] for v, short in VARIANT_NAMES.items() for s in SEEDS}

    def evaluate(model, spot, quote, cost, seed, fam, extra_runs=None):
        hedgers = dict(classical(model, cost), **family(model))
        run_ = Run(spot, hedgers, quote, cost)
        groups = {k: seeds_of(k, hedgers) for k in NETS}
        boot = Boot(run_.pl, n_boot=n_boot, seed=seed)
        g = lambda k: groups.get(k, k)  # noqa: E731
        row = {"hedgers": {k: run_.summary(g(k)) for k in CLASSICAL + NETS}}
        for k in CLASSICAL + NETS:
            row["hedgers"][k]["price_ci"] = rl(boot.ci(g(k)))
        row["seeds"] = {k: [r(run_.one(n)["price"]) for n in groups[k]] for k in NETS}
        row["tests"] = {f"{a}_vs_{b}": test(boot, g(a), g(b), family=fam[f"{a}_vs_{b}"]) for a, b in INFO_PAIRS}
        return row, run_

    def families():
        return {f"{a}_vs_{b}": [] for a, b in INFO_PAIRS}

    # (a) true vol quoted
    fam = families()
    for mi, model in enumerate(MODELS):
        spot = Market(model, 0.2).simulate(n_paths, generator_seed=1000 + 10 * mi)  # same paths as study.py
        for cost in INFO_COSTS:
            row, _ = evaluate(model, spot, 0.2, cost, 51 + mi, fam)
            out["in_model"].append({"model": model, "cost": cost, **row})
            print(f"info in_model {model} c={cost}: " + " ".join(f"{k} {v['price']:.3f}" for k, v in row["hedgers"].items()), flush=True)
    for f in fam.values():
        holm(f)

    # (b) quote stuck at 20%, true vol moves
    fam = families()
    for mi, model in enumerate(MODELS):
        for vi, true_vol in enumerate(TRUE_VOLS):
            spot = Market(model, true_vol).simulate(n_paths, generator_seed=3000 + 10 * mi + vi)  # same paths as study.py
            row, _ = evaluate(model, spot, BELIEVED_VOL, CROSS_COST, 61 + 10 * mi + vi, fam)
            informed = Run(spot, {f"inf_s{s}": nets[("base", model, s)] for s in SEEDS}, true_vol, CROSS_COST)
            row["hedgers"]["informed"] = informed.summary(list(informed.pl))
            h = row["hedgers"]
            gap = h["nn"]["price"] - h["informed"]["price"]
            row["gap_closed"] = r((h["nn"]["price"] - h["rv"]["price"]) / gap, 3) if abs(gap) > 0.01 else None
            row["gap_closed_ww_rv"] = r((h["ww_tuned"]["price"] - h["ww_rv_tuned"]["price"]) / gap, 3) if abs(gap) > 0.01 else None
            out["wrong_vol"].append({"model": model, "true_vol": true_vol, **row})
            print(f"info wrong_vol {model} true={true_vol}: " + " ".join(f"{kk} {v['price']:.3f}" for kk, v in h.items()), flush=True)
    for f in fam.values():
        holm(f)

    # (c) random quote error per path, as in training
    fam = families()
    for mi, model in enumerate(MODELS):
        spot = Market(model, 0.2).simulate(n_paths, generator_seed=4500 + mi)
        gen = torch.Generator().manual_seed(4600 + mi)
        quote = (0.2 * (QUOTE_NOISE * torch.randn(n_paths, generator=gen)).exp()).clamp(*QUOTE_CLIP)
        row, _ = evaluate(model, spot, quote, CROSS_COST, 71 + mi, fam)
        out["noisy_quote"].append({"model": model, **row})
        print(f"info noisy_quote {model}: " + " ".join(f"{kk} {v['price']:.3f}" for kk, v in row["hedgers"].items()), flush=True)
    for f in fam.values():
        holm(f)

    # (d) rv networks across market models (true vol quoted), regret vs the in-model base network
    fam = {"vs_oracle": [], "vs_base": []}
    for ei, eval_model in enumerate(MODELS):
        hedgers = {"ww": WhalleyWilmott()}
        for t in MODELS:
            for s in SEEDS:
                hedgers[f"rv_{t}_s{s}"] = nets[("rv", t, s)]
                hedgers[f"nn_{t}_s{s}"] = nets[("base", t, s)]
        for s in SEEDS:
            hedgers[f"rv_{MIXTURE}_s{s}"] = rv_mix[s]
        spot = Market(eval_model, 0.2).simulate(n_paths, generator_seed=2000 + ei)  # same paths as study.py
        run_ = Run(spot, hedgers, 0.2, CROSS_COST)
        boot = Boot(run_.pl, n_boot=n_boot, seed=81 + ei)
        oracle = seeds_of(f"nn_{eval_model}", hedgers)
        for t in (*MODELS, MIXTURE):
            g = seeds_of(f"rv_{t}", hedgers)
            row = {
                "train": t, "eval": eval_model, "price": run_.summary(g)["price"],
                "oracle_price": run_.summary(oracle)["price"], "ww_price": r(run_.one("ww")["price"]),
                "tests": {"vs_oracle": test(boot, g, oracle, family=fam["vs_oracle"])},
            }
            if t in MODELS:
                row["base_price"] = run_.summary(seeds_of(f"nn_{t}", hedgers))["price"]
                row["tests"]["vs_base"] = test(boot, g, seeds_of(f"nn_{t}", hedgers), family=fam["vs_base"])
            out["cross"].append(row)
            print(f"info cross rv {t}->{eval_model}: {row['price']:.3f} oracle {row['oracle_price']:.3f}", flush=True)
    for f in fam.values():
        holm(f)
    return out


def spread(n_paths: int, n_boot: int) -> dict:
    out, fam = [], {"vs_ww": [], "vs_ww_tuned": [], "vs_delta": [], "vs_ww_cvar": []}
    for mi, model in enumerate(MODELS):
        nets = {s: load_net(model, s, "base", "spread") for s in SEEDS}
        spot = Market(model, 0.2).simulate(n_paths, generator_seed=7000 + 10 * mi)
        for cost in COSTS:
            k = tuned_spread_scale(model, cost)
            hedgers = {
                "naked": NoHedge(product=SPREAD), "delta": BSDelta(product=SPREAD),
                "ww": WhalleyWilmott(product=SPREAD), "ww_tuned": WhalleyWilmott(scale=k, product=SPREAD),
                **{f"nn_s{s}": nets[s] for s in SEEDS},
            }
            pl, units, cp = {}, {}, {}
            with torch.no_grad():
                for name, h in hedgers.items():
                    units[name] = rollout(h, spot, 0.2, cost)
                    pl[name] = hedge_pl(spot, units[name], cost, SPREAD)
                    cp[name] = cost_paid(spot, units[name], cost)
            boot = Boot(pl, n_boot=n_boot, seed=91 + 10 * mi)
            nn = seeds_of("nn", hedgers)

            def summ(names):
                names = [names] if isinstance(names, str) else names
                vals = [{"price": entropic(pl[n]).item(), "std": pl[n].std().item(), "cvar95": cvar(pl[n]).item(),
                         "turnover": turnover(units[n]).mean().item(), "cost_paid": cp[n].mean().item(),
                         **{f"d_{kk}": v for kk, v in decompose(pl[n], cp[n]).items()}} for n in names]
                return {kk: r(sum(v[kk] for v in vals) / len(vals)) for kk in vals[0]}

            row = {"model": model, "cost": cost, "ww_scale": k, "hedgers": {}}
            for name in ["naked", "delta", "ww", "ww_tuned", "nn"]:
                h = nn if name == "nn" else name
                row["hedgers"][name] = summ(h)
                row["hedgers"][name]["price_ci"] = rl(boot.ci(h))
            row["nn_seed_prices"] = [r(entropic(pl[n]).item()) for n in nn]
            row["tests"] = {
                "nn_vs_ww": test(boot, nn, "ww", family=fam["vs_ww"]),
                "nn_vs_ww_tuned": test(boot, nn, "ww_tuned", family=fam["vs_ww_tuned"]),
                "nn_vs_delta": test(boot, nn, "delta", family=fam["vs_delta"]),
                "nn_vs_ww_cvar": test(boot, nn, "ww", "cvar95", family=fam["vs_ww_cvar"]),
            }
            out.append(row)
            h = row["hedgers"]
            print(f"spread {model} c={cost}: delta {h['delta']['price']:.3f} ww {h['ww']['price']:.3f} "
                  f"tuned(x{k}) {h['ww_tuned']['price']:.3f} nn {h['nn']['price']:.3f}", flush=True)
    for f in fam.values():
        holm(f)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--paths", type=int, default=100_000)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--out", default="extensions.json")
    args = p.parse_args()
    t0 = time.time()
    res = {
        "config": {
            "n_paths": args.paths, "n_boot": args.boot, "info_costs": INFO_COSTS, "cross_cost": CROSS_COST,
            "costs": COSTS, "true_vols": TRUE_VOLS, "believed_vol": BELIEVED_VOL, "quote_noise": QUOTE_NOISE, "seeds": SEEDS,
        },
        "information": information(args.paths, args.boot),
        "spread": spread(args.paths, args.boot),
    }
    res["config"]["runtime_s"] = round(time.time() - t0)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote results/{args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
