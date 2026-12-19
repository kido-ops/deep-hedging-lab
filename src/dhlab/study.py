"""Run the main evaluation study and write results/results.json.

Every scenario uses fresh evaluation paths (seeds disjoint from training and tuning)
and every hedger runs on the *same* paths, so all differences are paired.

Headline numbers for a trained network are the mean over its three training seeds;
their 95% intervals come from a paired percentile bootstrap of that seed mean
(dhlab.metrics.Boot). Each table is one family of hypothesis tests, and its
p-values are Holm-adjusted (Holm 1979) before anything is called significant.

Sections:

1. in_model   - each model x cost: naked, BS delta, Leland, Whalley-Wilmott, WW with a
                tuned width, the band network, the mixture-trained network, the plain
                deep hedger (no band) and the distilled closed-form rule. Includes the
                exact decomposition of each price into cost / hedging / variance / tail.
2. frontier   - cost paid vs hedging-error risk for the whole WW width family, at
                10 and 30 bp: does the network sit below the classical frontier?
3. cross      - network trained on model A (or the mixture), evaluated on model B (10 bp).
4. wrong_vol  - every hedger believes vol = 20% while the true vol moves.
5. objectives - networks trained for risk aversion 0.5 / 1 / 2 / 5 and for CVaR 95,
                each evaluated under every one of those criteria (GBM and jumps, 10 bp).
6. grid       - the network's saving against WW over a (cost, vol) grid, per model.
7. horizons   - 30 days daily, 60 days daily, 30 days twice a day (GBM and Heston, 10 bp),
                each with networks trained for that horizon.

Under Heston the in-model rows also include the Kallsen-Muhle-Karbe band, which
observes the variance: the strongest classical benchmark in the study.
"""
from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache

import torch

from .distill import load_rules
from .hedgers import BSDelta, KMKBand, Leland, NoHedge, WhalleyWilmott, rollout
from .markets import HESTON_KAPPA, HESTON_RHO, HESTON_XI, HORIZONS, MODELS, Market
from .metrics import Boot, cost_paid, cvar, decompose, entropic, hedge_pl, hedging_error, holm, turnover
from .train import MIXTURE, ROOT, TRAIN_MODELS, load_net

RESULTS = ROOT / "results"
COSTS = [0.0, 0.0005, 0.001, 0.002, 0.003]
CROSS_COST = 0.001
FRONTIER_COSTS = [0.001, 0.003]
FRONTIER_K = [0.0, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 4.5]  # 0 = delta hedging
TRUE_VOLS = [0.15, 0.2, 0.25, 0.3, 0.35]
BELIEVED_VOL = 0.2
SEEDS = [0, 1, 2]
WW_SCALES = [0.25, 0.35, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0]
TUNE_PATHS = 30_000
OBJ_MODELS = ["gbm", "merton"]
OBJ_VARIANTS = {"a0.5": "ent0.5", "base": "entropic", "a2": "ent2", "a5": "ent5", "cvar": "cvar95"}
OBJ_STATS = list(OBJ_VARIANTS.values())
GRID_COSTS = [0.0005, 0.001, 0.002, 0.003]
GRID_VOLS = [0.15, 0.2, 0.25, 0.3, 0.35]
GRID_PATHS = 30_000
HORIZON_MODELS = ["gbm", "heston"]


def r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def rl(xs, n: int = 4) -> list[float]:
    return [r(x, n) for x in xs]


@lru_cache(maxsize=None)
@torch.no_grad()
def tuned_ww_scale(model: str, cost: float, vol: float = BELIEVED_VOL, use_rv: bool = False, horizon: str = "30d") -> float:
    """Band-width multiplier minimising entropic risk on dedicated tuning paths."""
    if cost == 0:
        return 1.0
    n_steps, dt = HORIZONS[horizon]
    spot = Market(model, vol, n_steps, dt).simulate(TUNE_PATHS, generator_seed=5000 + MODELS.index(model))
    risks = {
        k: entropic(hedge_pl(spot, rollout(WhalleyWilmott(scale=k, use_rv=use_rv), spot, vol, cost, dt=dt), cost)).item()
        for k in WW_SCALES
    }
    return min(risks, key=risks.get)


class Run:
    """Every hedger on one set of paths: P&L, positions and per-hedger summaries."""

    @torch.no_grad()
    def __init__(self, spot, hedgers: dict, quote, cost: float, var=None, dt: float | None = None):
        self.spot, self.cost = spot, cost
        self.pl, self.cpaid, self.he, self.unit = {}, {}, {}, {}
        kw = {"var": var} | ({"dt": dt} if dt else {})
        for name, h in hedgers.items():
            u = rollout(h, spot, quote, cost, **kw)
            self.unit[name] = u
            self.pl[name] = hedge_pl(spot, u, cost)
            self.cpaid[name] = cost_paid(spot, u, cost)
            self.he[name] = hedging_error(spot, u)

    def one(self, k: str) -> dict:
        x = self.pl[k]
        out = {
            "mean": x.mean().item(),
            "std": x.std().item(),
            "cvar95": cvar(x).item(),
            "price": entropic(x).item(),
            "turnover": turnover(self.unit[k]).mean().item(),
            "cost_paid": self.cpaid[k].mean().item(),
            "he_std": self.he[k].std().item(),
        }
        out["decomp"] = decompose(x, self.cpaid[k])
        return out

    def summary(self, h) -> dict:
        """Seed-mean of every summary number when ``h`` is a list of names."""
        names = [h] if isinstance(h, str) else h
        parts = [self.one(k) for k in names]
        avg = {k: sum(p[k] for p in parts) / len(parts) for k in parts[0] if k != "decomp"}
        avg["decomp"] = {k: sum(p["decomp"][k] for p in parts) / len(parts) for k in parts[0]["decomp"]}
        out = {k: r(v) for k, v in avg.items() if k != "decomp"}
        out["decomp"] = {k: r(v) for k, v in avg["decomp"].items()}
        return out


def seeds_of(prefix: str, available) -> list[str]:
    return [f"{prefix}_s{s}" for s in SEEDS if f"{prefix}_s{s}" in available]


def test(boot: Boot, a, b, stat: str = "entropic", family: list | None = None) -> dict:
    t = boot.diff(a, b, stat)
    t["d"] = rl(t["d"])
    if family is not None:
        family.append(t)
    return t


def run(n_paths: int, n_boot: int) -> dict:
    nets = {(m, s): load_net(m, s) for m in TRAIN_MODELS for s in SEEDS}
    dh = {(m, s): load_net(m, s, "dh") for m in MODELS for s in SEEDS}
    rules = {"distilled": load_rules("refined"), "distilled_reg": load_rules("regression")}
    base = {"naked": NoHedge(), "delta": BSDelta(), "leland": Leland(), "ww": WhalleyWilmott()}
    res: dict = {
        "config": {
            "n_paths": n_paths, "n_boot": n_boot, "costs": COSTS, "cross_cost": CROSS_COST,
            "frontier_costs": FRONTIER_COSTS, "frontier_k": FRONTIER_K, "true_vols": TRUE_VOLS,
            "believed_vol": BELIEVED_VOL, "seeds": SEEDS, "ww_scales": WW_SCALES, "tune_paths": TUNE_PATHS,
            "headline": "mean over training seeds; CIs: paired percentile bootstrap of that mean; tests Holm-adjusted per table",
        },
        "distilled": json.loads((RESULTS / "distilled.json").read_text()),
        "in_model": [], "frontier": [], "cross": [], "wrong_vol": [], "objectives": [], "grid": {}, "horizons": [],
    }

    # 1 + 2. in-model study and frontier (same paths at every cost level within a model)
    fam_in: list = []
    for mi, model in enumerate(MODELS):
        spot, var = Market(model, 0.2).simulate_with_var(n_paths, generator_seed=1000 + 10 * mi)
        for cost in COSTS:
            k = tuned_ww_scale(model, cost)
            hedgers = dict(base, ww_tuned=WhalleyWilmott(scale=k), distilled=rules["distilled"][model],
                           distilled_reg=rules["distilled_reg"][model], distilled_common=rules["distilled"][MIXTURE])
            if model == "heston":
                hedgers["kmk"] = KMKBand(0.04, HESTON_KAPPA, HESTON_XI, HESTON_RHO)
            for s in SEEDS:
                hedgers[f"nn_s{s}"] = nets[(model, s)]
                hedgers[f"mix_s{s}"] = nets[(MIXTURE, s)]
                hedgers[f"dh_s{s}"] = dh[(model, s)]
            if cost in FRONTIER_COSTS:
                for kk in FRONTIER_K:
                    hedgers[f"wwk_{kk}"] = WhalleyWilmott(scale=kk)
            run_ = Run(spot, hedgers, 0.2, cost, var=var)
            groups = {"nn": seeds_of("nn", hedgers), "nn_mix": seeds_of("mix", hedgers), "dh": seeds_of("dh", hedgers)}
            extra = [k_ for k_ in ("kmk",) if k_ in hedgers]
            boot_keys = ["naked", "delta", "leland", "ww", "ww_tuned", "distilled", "distilled_reg", "distilled_common", *extra, *[k for g in groups.values() for k in g]]
            boot = Boot({k: run_.pl[k] for k in boot_keys}, n_boot=n_boot, seed=11 + mi)
            row = {"model": model, "cost": cost, "ww_scale": k, "hedgers": {}}
            for name in ["naked", "delta", "leland", "ww", "ww_tuned", "nn", "nn_mix", "dh", "distilled", "distilled_reg", "distilled_common", *extra]:
                h = groups.get(name, name)
                row["hedgers"][name] = run_.summary(h)
                row["hedgers"][name]["price_ci"] = rl(boot.ci(h, "entropic"))
                row["hedgers"][name]["cvar95_ci"] = rl(boot.ci(h, "cvar95"))
            row["nn_seed_prices"] = [r(run_.one(n)["price"]) for n in groups["nn"]]
            row["dh_seed_prices"] = [r(run_.one(n)["price"]) for n in groups["dh"]]
            nn, mix, dhg = groups["nn"], groups["nn_mix"], groups["dh"]
            row["tests"] = {
                **{f"nn_vs_{b}": test(boot, nn, b, family=fam_in) for b in ["ww", "delta", "leland", "ww_tuned"]},
                "nn_vs_ww_cvar": test(boot, nn, "ww", "cvar95", family=fam_in),
                "nn_vs_dh": test(boot, nn, dhg, family=fam_in),
                "dh_vs_ww": test(boot, dhg, "ww", family=fam_in),
                "mix_vs_ww": test(boot, mix, "ww", family=fam_in),
                "mix_vs_nn": test(boot, mix, nn, family=fam_in),
                "distilled_vs_ww": test(boot, "distilled", "ww", family=fam_in),
                "distilled_vs_nn": test(boot, "distilled", nn, family=fam_in),
                "distilled_reg_vs_ww": test(boot, "distilled_reg", "ww", family=fam_in),
                "distilled_common_vs_ww": test(boot, "distilled_common", "ww", family=fam_in),
            }
            if "kmk" in hedgers:
                row["tests"]["nn_vs_kmk"] = test(boot, nn, "kmk", family=fam_in)
                row["tests"]["kmk_vs_ww"] = test(boot, "kmk", "ww", family=fam_in)
            if cost in FRONTIER_COSTS:
                pts = [{"name": "ww", "k": kk, **{q: run_.one(f"wwk_{kk}")[q] for q in ("cost_paid", "he_std", "price")}} for kk in FRONTIER_K]
                for name in ["leland", "ww_tuned", "nn", "nn_mix", "dh", "distilled", *extra]:
                    s_ = run_.summary(groups.get(name, name))
                    pts.append({"name": name, **{q: s_[q] for q in ("cost_paid", "he_std", "price")}})
                for n in nn:
                    s_ = run_.one(n)
                    pts.append({"name": "nn_seed", **{q: s_[q] for q in ("cost_paid", "he_std", "price")}})
                res["frontier"].append({"model": model, "cost": cost, "points": [{kk: (r(v) if isinstance(v, float) else v) for kk, v in p.items()} for p in pts]})
            res["in_model"].append(row)
            hh = row["hedgers"]
            print(f"in_model {model} c={cost}: ww {hh['ww']['price']:.3f} tuned {hh['ww_tuned']['price']:.3f} nn {hh['nn']['price']:.3f} "
                  f"dh {hh['dh']['price']:.3f} distilled {hh['distilled']['price']:.3f} mix {hh['nn_mix']['price']:.3f}", flush=True)
    holm(fam_in)

    # 3. cross-model misspecification at 10 bp
    fams: dict[str, list] = {"ww": [], "ww_cvar": [], "oracle": [], "ww_tuned": []}
    for ei, eval_model in enumerate(MODELS):
        hedgers = dict(base)
        for t in MODELS:
            hedgers[f"ww_tuned_{t}"] = WhalleyWilmott(scale=tuned_ww_scale(t, CROSS_COST))
        for t in TRAIN_MODELS:
            for s in SEEDS:
                hedgers[f"nn_{t}_s{s}"] = nets[(t, s)]
        spot = Market(eval_model, 0.2).simulate(n_paths, generator_seed=2000 + ei)
        run_ = Run(spot, hedgers, 0.2, CROSS_COST)
        boot = Boot(run_.pl, n_boot=n_boot, seed=21 + ei)
        oracle = seeds_of(f"nn_{eval_model}", hedgers)
        for train_model in TRAIN_MODELS:
            g = seeds_of(f"nn_{train_model}", hedgers)
            row = {
                "train": train_model, "eval": eval_model,
                "ww_price": r(run_.one("ww")["price"]), "delta_price": r(run_.one("delta")["price"]),
                "leland_price": r(run_.one("leland")["price"]), "oracle_price": run_.summary(oracle)["price"],
                "nn": run_.summary(g), "seed_prices": [r(run_.one(n)["price"]) for n in g],
                "tests": {
                    "vs_ww": test(boot, g, "ww", family=fams["ww"]),
                    "vs_ww_cvar": test(boot, g, "ww", "cvar95", family=fams["ww_cvar"]),
                    "vs_oracle": test(boot, g, oracle, family=fams["oracle"] if train_model != eval_model else None),
                },
                "seed_vs_ww": [rl(boot.diff(n, "ww")["d"]) for n in g],
            }
            if train_model in MODELS:
                tw = f"ww_tuned_{train_model}"
                row["ww_tuned_price"] = r(run_.one(tw)["price"])
                row["tests"]["vs_ww_tuned"] = test(boot, g, tw, family=fams["ww_tuned"])
            res["cross"].append(row)
            print(f"cross {train_model}->{eval_model}: nn {row['nn']['price']:.3f} ww {row['ww_price']:.3f} oracle {row['oracle_price']:.3f}", flush=True)
    for f in fams.values():
        holm(f)

    # 4. wrong vol level: every hedger believes 20%
    fams = {"ww": [], "ww_tuned": [], "mix_ww": []}
    for mi, model in enumerate(MODELS):
        k = tuned_ww_scale(model, CROSS_COST)
        for vi, true_vol in enumerate(TRUE_VOLS):
            hedgers = dict(base, ww_tuned=WhalleyWilmott(scale=k))
            for s in SEEDS:
                hedgers[f"nn_s{s}"] = nets[(model, s)]
                hedgers[f"mix_s{s}"] = nets[(MIXTURE, s)]
            spot = Market(model, true_vol).simulate(n_paths, generator_seed=3000 + 10 * mi + vi)
            run_ = Run(spot, hedgers, BELIEVED_VOL, CROSS_COST)
            informed = Run(spot, {f"inf_s{s}": nets[(model, s)] for s in SEEDS}, true_vol, CROSS_COST)
            boot = Boot({k_: v for k_, v in run_.pl.items() if k_ != "naked"}, n_boot=n_boot, seed=31 + 10 * mi + vi)
            nn, mix = seeds_of("nn", hedgers), seeds_of("mix", hedgers)
            row = {"model": model, "true_vol": true_vol, "hedgers": {}}
            for name in ["delta", "leland", "ww", "ww_tuned", "nn", "nn_mix"]:
                row["hedgers"][name] = run_.summary({"nn": nn, "nn_mix": mix}.get(name, name))
            row["hedgers"]["nn_informed"] = informed.summary(list(informed.pl))
            row["tests"] = {
                "nn_vs_ww": test(boot, nn, "ww", family=fams["ww"]),
                "nn_vs_ww_tuned": test(boot, nn, "ww_tuned", family=fams["ww_tuned"]),
                "mix_vs_ww": test(boot, mix, "ww", family=fams["mix_ww"]),
            }
            res["wrong_vol"].append(row)
            print(f"wrong_vol {model} true={true_vol}: nn-ww {row['tests']['nn_vs_ww']['d']}", flush=True)
    for f in fams.values():
        holm(f)

    # 5. objectives: who is hedging changes what is best
    fam_obj: list = []
    for mi, model in enumerate(OBJ_MODELS):
        hedgers = {"delta": BSDelta(), **{f"ww_a{a}": WhalleyWilmott(a=a) for a in (0.5, 1.0, 2.0, 5.0)}}
        for v in OBJ_VARIANTS:
            for s in SEEDS:
                hedgers[f"{v}_s{s}"] = nets[(model, s)] if v == "base" else load_net(model, s, v)
        spot = Market(model, 0.2).simulate(n_paths, generator_seed=4000 + 10 * mi)
        run_ = Run(spot, hedgers, 0.2, CROSS_COST)
        boot = Boot(run_.pl, stats=OBJ_STATS, n_boot=n_boot, seed=41 + mi)
        names = {**{v: seeds_of(v, hedgers) for v in OBJ_VARIANTS}, "delta": "delta", **{f"ww_a{a}": f"ww_a{a}" for a in (0.5, 1.0, 2.0, 5.0)}}
        table = {h: {st: r(boot.value(g, st)) for st in OBJ_STATS} for h, g in names.items()}
        for h, g in names.items():
            gl = [g] if isinstance(g, str) else g
            table[h]["turnover"] = r(sum(run_.one(n)["turnover"] for n in gl) / len(gl))
            table[h]["cost_paid"] = r(sum(run_.one(n)["cost_paid"] for n in gl) / len(gl))
        tests = {}
        for v, st in OBJ_VARIANTS.items():
            for other in OBJ_VARIANTS:
                if other != v:
                    tests[f"{v}_vs_{other}@{st}"] = test(boot, names[v], names[other], st, family=fam_obj)
            ww_match = {"ent0.5": "ww_a0.5", "entropic": "ww_a1.0", "ent2": "ww_a2.0", "ent5": "ww_a5.0"}.get(st)
            if ww_match:
                tests[f"{v}_vs_{ww_match}@{st}"] = test(boot, names[v], ww_match, st, family=fam_obj)
        res["objectives"].append({"model": model, "cost": CROSS_COST, "table": table, "tests": tests})
        print(f"objectives {model}: " + json.dumps({h: table[h]["entropic"] for h in table}), flush=True)
    holm(fam_obj)

    # 6. sensitivity grid: where in (cost, vol) the network beats WW, and by how much
    res["grid"] = {"costs": GRID_COSTS, "vols": GRID_VOLS, "n_paths": GRID_PATHS, "cells": []}
    fam_grid: list = []
    for mi, model in enumerate(MODELS):
        for vi, vol in enumerate(GRID_VOLS):
            spot = Market(model, vol).simulate(GRID_PATHS, generator_seed=8000 + 10 * mi + vi)
            for cost in GRID_COSTS:
                hedgers = {"ww": WhalleyWilmott(), **{f"nn_s{s}": nets[(model, s)] for s in SEEDS}}
                run_ = Run(spot, hedgers, vol, cost)
                boot = Boot(run_.pl, stats=("entropic",), n_boot=max(200, n_boot // 4), seed=61 + mi)
                nn = seeds_of("nn", hedgers)
                t = test(boot, nn, "ww", family=fam_grid)
                ww_p = run_.one("ww")["price"]
                res["grid"]["cells"].append({"model": model, "vol": vol, "cost": cost, "ww": r(ww_p), "nn": run_.summary(nn)["price"],
                                             "saving_pct": r(-100 * t["d"][0] / ww_p, 2), "test": t})
        print(f"grid {model} done", flush=True)
    holm(fam_grid)

    # 7. horizons: longer contract, finer rebalancing, each with its own trained networks
    res["horizons"] = []
    fam_h: list = []
    for mi, model in enumerate(HORIZON_MODELS):
        for horizon, (n_steps, dt) in HORIZONS.items():
            spot = Market(model, 0.2, n_steps, dt).simulate(n_paths, generator_seed=9500 + 10 * mi + list(HORIZONS).index(horizon))
            hz = {s: (nets[(model, s)] if horizon == "30d" else load_net(model, s, "base", "call", horizon)) for s in SEEDS}
            k = tuned_ww_scale(model, CROSS_COST, horizon=horizon)
            hedgers = {"delta": BSDelta(), "leland": Leland(dt=dt), "ww": WhalleyWilmott(), "ww_tuned": WhalleyWilmott(scale=k),
                       **{f"nn_s{s}": hz[s] for s in SEEDS}}
            run_ = Run(spot, hedgers, 0.2, CROSS_COST, dt=dt)
            boot = Boot(run_.pl, n_boot=n_boot, seed=71 + mi)
            nn = seeds_of("nn", hedgers)
            row = {"model": model, "horizon": horizon, "n_steps": n_steps, "dt": dt, "ww_scale": k,
                   "hedgers": {h: run_.summary(nn if h == "nn" else h) for h in ["delta", "leland", "ww", "ww_tuned", "nn"]}}
            for h in row["hedgers"]:
                row["hedgers"][h]["price_ci"] = rl(boot.ci(nn if h == "nn" else h))
            row["tests"] = {"nn_vs_ww": test(boot, nn, "ww", family=fam_h), "nn_vs_ww_tuned": test(boot, nn, "ww_tuned", family=fam_h)}
            res["horizons"].append(row)
            print(f"horizon {model} {horizon}: ww {row['hedgers']['ww']['price']:.3f} nn {row['hedgers']['nn']['price']:.3f}", flush=True)
    holm(fam_h)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--paths", type=int, default=100_000)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--out", default="results.json")
    args = p.parse_args()
    t0 = time.time()
    res = run(args.paths, args.boot)
    res["config"]["runtime_s"] = round(time.time() - t0)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote results/{args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
