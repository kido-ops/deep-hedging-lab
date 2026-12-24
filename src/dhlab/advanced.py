"""Third study: the hard questions. Writes results/advanced.json.

Same conventions as study.py: fresh evaluation paths, every hedger on the same paths,
network numbers averaged over training seeds, paired percentile bootstrap intervals,
Holm-adjusted tests within each table.

1. optimum     - the exact optimal hedge (dhlab.optimal, Hodges-Neuberger solved on a grid
                 as in Clewlow and Hodges 1997) under GBM: what share of the best possible
                 improvement over Whalley-Wilmott does the network capture?
2. rough       - rough Bergomi (Bayer, Friz and Gatheral 2016), a market no network was trained on.
3. digital     - a near-digital option, whose gamma explodes at the strike near expiry.
4. fixed_costs - a fixed cost per trade plus quadratic impact: band vs two-band networks vs
                 tuned classical double bands.
5. two_instr   - Heston with a variance swap as a second hedging instrument (Buehler et al. 2019).
6. adversarial - worst-of-four training against the average-case mixture, on stressed markets.
7. seeds       - ten training seeds instead of three: how much is initialisation luck?
8. memory      - networks trained on rough Bergomi itself: no memory, an EWMA of realised vol,
                 or a GRU that reads the whole path. Does memory pay where the market is not Markov?
9. ensemble    - the ten seeds played as one policy (average band edges) against each seed alone.
10. symbolic   - a formula whose form was found by symbolic regression (dhlab.symbolic) against
                 the fixed-form two-line rule, the network and the exact optimum.
11. heston_optimum - the exact optimum under Heston (variance observed; dhlab.optimal.solve_heston)
                 against the networks that do and do not see the variance and the KMK band.
12. path       - path-dependent claims (Asian, up-and-out; dhlab.pathdep): a network told the path
                 state, one without it, and a GRU that must rebuild it.
13. budget     - training-budget curve: the three rough-volatility networks at 500 to 8,000 steps.
"""
from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache

import torch

from .distill import load_rules
from .hedgers import (VS_COST_MULT, BSDelta, DeltaVega, DoubleBand, EnsembleBand, KMKBand, Leland, NoHedge, WhalleyWilmott,
                      rollout, rollout2)
from .markets import DIGITAL, HESTON_KAPPA, HESTON_RHO, HESTON_XI, JUMP_RATE, MODELS, Market, var_swap_value
from .metrics import FIXED_COST, IMPACT, Boot, cvar, entropic, general_pl, holm, trade_costs, turnover, two_instrument_pl
from .optimal import OptimalBand, solve
from .study import TUNE_PATHS, WW_SCALES, r, rl, test, tuned_ww_scale
from .train import MIXTURE, ROOT, load_net, model_path

RESULTS = ROOT / "results"
SEEDS = [0, 1, 2]
ALL_SEEDS = list(range(10))
OPT_COSTS = [0.0005, 0.001, 0.002, 0.003]
COSTS = [0.0005, 0.001, 0.003]
MAIN_COST = 0.001
BAND_DAYS_LEFT = [25, 15, 5]  # band snapshots for the optimum figure
INNER = [0.0, 0.25, 0.5, 0.75, 1.0]


def have(model: str, seed: int, variant: str = "base", product: str = "call") -> bool:
    return model_path(model, seed, variant, product).exists()


def nets(model: str, variant: str = "base", product: str = "call", seeds=SEEDS) -> dict:
    return {f"{variant}:{model}:{product}_s{s}": load_net(model, s, variant, product) for s in seeds if have(model, s, variant, product)}


def summarise(pl: dict, cost_paid: dict, units: dict, names) -> dict:
    names = [names] if isinstance(names, str) else list(names)
    vals = [{"price": entropic(pl[n]).item(), "std": pl[n].std().item(), "cvar95": cvar(pl[n]).item(),
             "cost_paid": cost_paid[n].mean().item(), "turnover": turnover(units[n]).mean().item()} for n in names]
    return {k: r(sum(v[k] for v in vals) / len(vals)) for k in vals[0]}


def table(pl, cost_paid, units, boot, groups: dict) -> dict:
    out = {}
    for name, members in groups.items():
        if not members:
            continue
        out[name] = summarise(pl, cost_paid, units, members)
        out[name]["price_ci"] = rl(boot.ci(members))
    return out


@torch.no_grad()
def play(hedgers: dict, spot, quote, cost, fixed=0.0, impact=0.0, product=None, var=None):
    pl, cp, un = {}, {}, {}
    kw = {"product": product} if product is not None else {}
    for k, h in hedgers.items():
        sees = getattr(h, "observes_var", False) or getattr(h, "uses_true_var", False)
        u = rollout(h, spot, quote, cost, var=var if sees else None)
        un[k] = u
        cp[k] = trade_costs(spot, u, cost, fixed, impact)
        pl[k] = general_pl(spot, u, cost, fixed=fixed, impact=impact, **kw)
    return pl, cp, un


# ---------------------------------------------------------------- 1. optimum
def optimum(n_paths: int, n_boot: int) -> dict:
    out, fam = {"rows": [], "bands": []}, []
    spot = Market("gbm", 0.2).simulate(n_paths, generator_seed=20_001)
    nn = {**nets("gbm"), **nets("gbm", seeds=ALL_SEEDS[3:])}
    mix = nets(MIXTURE)
    rule = load_rules("refined")["gbm"]
    for cost in OPT_COSTS:
        sol = solve(cost)
        hedgers = {"delta": BSDelta(), "ww": WhalleyWilmott(), "ww_tuned": WhalleyWilmott(scale=tuned_ww_scale("gbm", cost)),
                   "distilled": rule, "optimal": OptimalBand(sol), **nn, **mix}
        pl, cp, un = play(hedgers, spot, 0.2, cost)
        boot = Boot(pl, n_boot=n_boot, seed=201)
        g3 = [k for k in nn if int(k.rsplit("_s", 1)[1]) in SEEDS]
        groups = {"delta": ["delta"], "ww": ["ww"], "ww_tuned": ["ww_tuned"], "distilled": ["distilled"],
                  "nn": g3, "nn_10": list(nn), "nn_mix": list(mix), "optimal": ["optimal"]}
        row = {"cost": cost, "grid_price": r(sol.price), "hedgers": table(pl, cp, un, boot, groups)}
        h = row["hedgers"]
        gap = h["ww"]["price"] - h["optimal"]["price"]
        row["capture"] = {k: r((h["ww"]["price"] - h[k]["price"]) / gap, 3) if gap > 0 else None
                          for k in ("ww_tuned", "distilled", "nn", "nn_10", "nn_mix") if k in h}
        row["tests"] = {f"{k}_vs_optimal": test(boot, groups[k], "optimal", family=fam) for k in ("nn", "ww_tuned", "ww", "nn_mix") if groups[k]}
        out["rows"].append(row)
        print(f"optimum c={cost}: grid {sol.price:.4f} mc {h['optimal']['price']:.4f} ww {h['ww']['price']:.4f} "
              f"nn {h['nn']['price']:.4f} capture {row['capture'].get('nn')}", flush=True)
        if cost == MAIN_COST:
            x = torch.linspace(-0.08, 0.08, 81)
            net0 = nn[g3[0]] if g3 else None
            ob = OptimalBand(sol)
            for left in BAND_DAYS_LEFT:
                t = 30 - left
                tau = torch.full_like(x, left / 250)
                vol, c = torch.full_like(x, 0.2), torch.full_like(x, cost)
                ww = WhalleyWilmott()
                # WW band = delta +- width: read it off by clamping far-away positions
                ww_lo, ww_hi = ww.step(x, tau, vol, c, torch.full_like(x, -9.0)), ww.step(x, tau, vol, c, torch.full_like(x, 9.0))
                band = {"days_left": left, "x": rl(x.tolist()), "delta": rl(BSDelta().step(x, tau, vol, c, x).tolist()),
                        "opt_lo": rl(ob._interp(ob.lo, x, t).tolist()), "opt_hi": rl(ob._interp(ob.hi, x, t).tolist()),
                        "ww_lo": rl(ww_lo.tolist()), "ww_hi": rl(ww_hi.tolist())}
                if net0 is not None:
                    with torch.no_grad():
                        lo, hi = net0.band(x, tau, vol, c)
                    band["nn_lo"], band["nn_hi"] = rl(lo.tolist()), rl(hi.tolist())
                out["bands"].append(band)
    holm(fam)
    return out


# ---------------------------------------------------------------- 2. rough volatility
@lru_cache(maxsize=None)
@torch.no_grad()
def oracle_scale(model: str, cost: float, product_name: str = "call", fixed: float = 0.0, impact: float = 0.0) -> float:
    """WW width multiplier tuned on the evaluation model itself (an oracle a real desk would not have)."""
    prod = DIGITAL if product_name == "digital" else None
    spot = Market(model, 0.2).simulate(TUNE_PATHS, generator_seed=5100 + len(model))
    kw = {"product": prod} if prod else {}
    risks = {k: entropic(general_pl(spot, rollout(WhalleyWilmott(scale=k, **kw), spot, 0.2, cost), cost, fixed=fixed, impact=impact, **kw)).item()
             for k in WW_SCALES}
    return min(risks, key=risks.get)


def rough(n_paths: int, n_boot: int) -> dict:
    out, fam = [], []
    spot = Market("rbergomi", 0.2).simulate(n_paths, generator_seed=20_002)
    trained = {m: nets(m) for m in (*MODELS, MIXTURE)}
    adv = nets(MIXTURE, "adv")
    rv = nets(MIXTURE, "rv")
    common = load_rules("refined")[MIXTURE]
    for cost in COSTS:
        hedgers = {"delta": BSDelta(), "leland": Leland(), "ww": WhalleyWilmott(),
                   "ww_tuned": WhalleyWilmott(scale=tuned_ww_scale("gbm", cost)),
                   "ww_oracle": WhalleyWilmott(scale=oracle_scale("rbergomi", cost)), "distilled_common": common,
                   **{k: v for d in trained.values() for k, v in d.items()}, **adv, **rv}
        pl, cp, un = play(hedgers, spot, 0.2, cost)
        boot = Boot(pl, n_boot=n_boot, seed=202)
        groups = {k: [k] for k in ("delta", "leland", "ww", "ww_tuned", "ww_oracle", "distilled_common")}
        groups |= {f"nn_{m}": list(d) for m, d in trained.items()} | {"adv": list(adv), "rv_mix": list(rv)}
        row = {"cost": cost, "hedgers": table(pl, cp, un, boot, groups), "tests": {}}
        for k in ("nn_gbm", "nn_heston", "nn_mixture", "adv", "rv_mix"):
            if groups.get(k):
                row["tests"][f"{k}_vs_ww"] = test(boot, groups[k], "ww", family=fam)
                row["tests"][f"{k}_vs_ww_oracle"] = test(boot, groups[k], "ww_oracle", family=fam)
        out.append(row)
        h = row["hedgers"]
        print(f"rough c={cost}: ww {h['ww']['price']:.3f} oracle {h['ww_oracle']['price']:.3f} mix {h.get('nn_mixture', {}).get('price')} "
              f"adv {h.get('adv', {}).get('price')}", flush=True)
    holm(fam)
    return out


# ---------------------------------------------------------------- 3. near-digital
def digital(n_paths: int, n_boot: int) -> dict:
    out, fam = [], []
    for mi, model in enumerate(("gbm", "heston")):
        spot = Market(model, 0.2).simulate(n_paths, generator_seed=20_010 + mi)
        nn = nets(model, product="digital")
        for cost in COSTS:
            hedgers = {"naked": NoHedge(product=DIGITAL), "delta": BSDelta(product=DIGITAL), "ww": WhalleyWilmott(product=DIGITAL),
                       "ww_tuned": WhalleyWilmott(scale=oracle_scale(model, cost, "digital"), product=DIGITAL), **nn}
            pl, cp, un = play(hedgers, spot, 0.2, cost, product=DIGITAL)
            boot = Boot(pl, n_boot=n_boot, seed=203 + mi)
            groups = {k: [k] for k in ("naked", "delta", "ww", "ww_tuned")} | {"nn": list(nn)}
            row = {"model": model, "cost": cost, "hedgers": table(pl, cp, un, boot, groups), "tests": {}}
            if nn:
                for b in ("ww", "ww_tuned", "delta"):
                    row["tests"][f"nn_vs_{b}"] = test(boot, list(nn), b, family=fam)
            out.append(row)
            h = row["hedgers"]
            print(f"digital {model} c={cost}: delta {h['delta']['price']:.3f} ww {h['ww']['price']:.3f} tuned {h['ww_tuned']['price']:.3f} "
                  f"nn {h.get('nn', {}).get('price')}", flush=True)
    holm(fam)
    return out


# ---------------------------------------------------------------- 4. fixed + impact costs
@lru_cache(maxsize=None)
@torch.no_grad()
def tuned_double(model: str, cost: float) -> tuple[float, float]:
    spot = Market(model, 0.2).simulate(TUNE_PATHS, generator_seed=5200 + len(model))
    risks = {(k, q): entropic(general_pl(spot, rollout(DoubleBand(k, q), spot, 0.2, cost), cost, fixed=FIXED_COST, impact=IMPACT)).item()
             for k in WW_SCALES for q in INNER}
    return min(risks, key=risks.get)


def fixed_costs(n_paths: int, n_boot: int) -> dict:
    out, fam = [], []
    fx, fx2, base = nets("gbm", "fx"), nets("gbm", "fx2"), nets("gbm")
    for mi, model in enumerate(("gbm", "heston")):
        spot = Market(model, 0.2).simulate(n_paths, generator_seed=20_020 + mi)
        for cost in COSTS:
            k, q = tuned_double(model, cost)
            hedgers = {"delta": BSDelta(), "ww": WhalleyWilmott(), "ww_tuned": WhalleyWilmott(scale=oracle_scale(model, cost, fixed=FIXED_COST, impact=IMPACT)),
                       "double": DoubleBand(k, q), **base, **fx, **fx2}
            pl, cp, un = play(hedgers, spot, 0.2, cost, fixed=FIXED_COST, impact=IMPACT)
            boot = Boot(pl, n_boot=n_boot, seed=204 + mi)
            groups = {kk: [kk] for kk in ("delta", "ww", "ww_tuned", "double")} | {"nn": list(base), "fx": list(fx), "fx2": list(fx2)}
            row = {"model": model, "cost": cost, "double": [k, q], "hedgers": table(pl, cp, un, boot, groups), "tests": {}}
            for a, b in (("fx2", "double"), ("fx", "double"), ("fx2", "fx"), ("fx", "nn"), ("double", "ww_tuned")):
                if groups[a] and groups[b]:
                    row["tests"][f"{a}_vs_{b}"] = test(boot, groups[a], groups[b], family=fam)
            out.append(row)
            h = row["hedgers"]
            print(f"fixed {model} c={cost}: ww_tuned {h['ww_tuned']['price']:.3f} double{(k, q)} {h['double']['price']:.3f} "
                  f"nn {h.get('nn', {}).get('price')} fx {h.get('fx', {}).get('price')} fx2 {h.get('fx2', {}).get('price')}", flush=True)
    holm(fam)
    return out


# ---------------------------------------------------------------- 5. two instruments
@lru_cache(maxsize=None)
@torch.no_grad()
def tuned_dv(cost: float) -> float:
    spot, var = Market("heston", 0.2).simulate_with_var(TUNE_PATHS, generator_seed=5300)
    swap = var_swap_value(var, 1 / 250)
    risks = {}
    for k in [0.0, *WW_SCALES]:
        us, uv = rollout2(DeltaVega(HESTON_KAPPA, band=k), spot, var, cost, HESTON_KAPPA)
        risks[k] = entropic(two_instrument_pl(spot, us, swap, uv, cost, VS_COST_MULT)).item()
    return min(risks, key=risks.get)


def two_instruments(n_paths: int, n_boot: int) -> dict:
    out, fam = [], []
    spot, var = Market("heston", 0.2).simulate_with_var(n_paths, generator_seed=20_030)
    swap = var_swap_value(var, 1 / 250)
    nn, vs = nets("heston"), nets("heston", "vs")
    for cost in COSTS:
        one = {"delta": BSDelta(), "ww": WhalleyWilmott(), "kmk": KMKBand(0.04, HESTON_KAPPA, HESTON_XI, HESTON_RHO), **nn}
        pl, cp, un = play(one, spot, 0.2, cost, var=var)
        two = {"dv": DeltaVega(HESTON_KAPPA), "dv_tuned": DeltaVega(HESTON_KAPPA, band=tuned_dv(cost)), **vs}
        with torch.no_grad():
            for k, h in two.items():
                us, uv = rollout2(h, spot, var, cost, HESTON_KAPPA)
                pl[k] = two_instrument_pl(spot, us, swap, uv, cost, VS_COST_MULT)
                cp[k] = trade_costs(spot, us, cost) + trade_costs(swap, uv, cost * VS_COST_MULT)
                un[k] = us
        boot = Boot(pl, n_boot=n_boot, seed=205)
        groups = {k: [k] for k in ("delta", "ww", "kmk", "dv", "dv_tuned")} | {"nn": list(nn), "vs": list(vs)}
        row = {"cost": cost, "dv_band": tuned_dv(cost), "hedgers": table(pl, cp, un, boot, groups), "tests": {}}
        for a, b in (("vs", "dv_tuned"), ("vs", "nn"), ("vs", "kmk"), ("dv_tuned", "kmk"), ("nn", "kmk")):
            if groups[a] and groups[b]:
                row["tests"][f"{a}_vs_{b}"] = test(boot, groups[a], groups[b], family=fam)
        out.append(row)
        h = row["hedgers"]
        print(f"two-instr c={cost}: kmk {h['kmk']['price']:.3f} nn {h.get('nn', {}).get('price')} dv {h['dv']['price']:.3f} "
              f"dv_tuned {h['dv_tuned']['price']:.3f} vs {h.get('vs', {}).get('price')}", flush=True)
    holm(fam)
    return out


# ---------------------------------------------------------------- 6. adversarial training
STRESS = {
    "gbm": dict(model="gbm"),
    "merton": dict(model="merton"),
    "heston": dict(model="heston"),
    "rough": dict(model="rbergomi"),
    "3x the jumps (total vol 30%)": dict(model="merton", jump_rate=3 * JUMP_RATE, vol=0.3),
    "2x the vol of vol": dict(model="heston", xi=2 * HESTON_XI),
    "vol 30%, quoted 20%": dict(model="gbm", vol=0.3),
}


def adversarial(n_paths: int, n_boot: int) -> dict:
    out, fam = [], []
    groups_all = {"nn_" + m: nets(m) for m in MODELS} | {"nn_mixture": nets(MIXTURE), "adv": nets(MIXTURE, "adv")}
    for si, (name, spec) in enumerate(STRESS.items()):
        spec = dict(spec)
        vol = spec.pop("vol", 0.2)
        spot = Market(vol=vol, **spec).simulate(n_paths, generator_seed=20_040 + si)
        hedgers = {"ww": WhalleyWilmott(), "ww_tuned": WhalleyWilmott(scale=tuned_ww_scale("gbm", MAIN_COST)),
                   **{k: v for d in groups_all.values() for k, v in d.items()}}
        pl, cp, un = play(hedgers, spot, 0.2, MAIN_COST)
        boot = Boot(pl, n_boot=n_boot, seed=206 + si)
        groups = {"ww": ["ww"], "ww_tuned": ["ww_tuned"]} | {k: list(v) for k, v in groups_all.items()}
        row = {"market": name, "true_vol": vol, "hedgers": table(pl, cp, un, boot, groups), "tests": {}}
        best = min(v["price"] for v in row["hedgers"].values())
        row["regret"] = {k: r(v["price"] - best) for k, v in row["hedgers"].items()}
        if groups["adv"] and groups["nn_mixture"]:
            row["tests"]["adv_vs_mixture"] = test(boot, groups["adv"], groups["nn_mixture"], family=fam)
            row["tests"]["adv_vs_ww_tuned"] = test(boot, groups["adv"], "ww_tuned", family=fam)
        out.append(row)
        print(f"adversarial {name}: " + " ".join(f"{k} {v['price']:.3f}" for k, v in row["hedgers"].items()), flush=True)
    holm(fam)
    worst = {}
    for k in out[0]["regret"]:
        vals = [row["regret"].get(k) for row in out if k in row["regret"]]
        worst[k] = {"worst": max(vals), "mean": r(sum(vals) / len(vals))}
    return {"rows": out, "worst_regret": worst}


# ---------------------------------------------------------------- 7. seeds
def seeds(n_paths: int, n_boot: int) -> dict:
    out = []
    for mi, (trained, model) in enumerate([("gbm", "gbm"), ("heston", "heston"), (MIXTURE, "gbm"), (MIXTURE, "merton"), (MIXTURE, "heston")]):
        nn = nets(trained, seeds=ALL_SEEDS)
        if not nn:
            continue
        spot = Market(model, 0.2).simulate(n_paths, generator_seed=20_050 + mi)
        hedgers = {"ww": WhalleyWilmott(), "ww_tuned": WhalleyWilmott(scale=tuned_ww_scale(model, MAIN_COST)), **nn}
        pl, cp, un = play(hedgers, spot, 0.2, MAIN_COST)
        boot = Boot(pl, n_boot=n_boot, seed=207 + mi)
        keys = list(nn)
        fam: list = []
        per_seed = [{"seed": int(k.rsplit("_s", 1)[1]), "price": r(entropic(pl[k]).item()),
                     "vs_ww": test(boot, k, "ww", family=fam)} for k in keys]
        holm(fam)
        prices = torch.tensor([p["price"] for p in per_seed])
        k3 = [k for k in keys if int(k.rsplit("_s", 1)[1]) in SEEDS]
        row = {"trained": trained, "model": model, "cost": MAIN_COST, "n_seeds": len(keys),
               "ww": r(entropic(pl["ww"]).item()), "ww_tuned": r(entropic(pl["ww_tuned"]).item()),
               "seeds": per_seed, "seed_sd": r(prices.std().item()) if len(keys) > 1 else None,
               "seed_range": [r(prices.min().item()), r(prices.max().item())],
               "share_beating_ww": r(sum(p["vs_ww"]["sig"] == -1 for p in per_seed) / len(per_seed), 3),
               "mean3": {"price": r(boot.value(k3)), "ci": rl(boot.ci(k3)), "vs_ww": test(boot, k3, "ww")} if k3 else None,
               "mean_all": {"price": r(boot.value(keys)), "ci": rl(boot.ci(keys)), "vs_ww": test(boot, keys, "ww")}}
        out.append(row)
        print(f"seeds {trained}->{model}: n={len(keys)} sd {row['seed_sd']} range {row['seed_range']} ww {row['ww']}", flush=True)
    return out


# ---------------------------------------------------------------- 8. memory under rough volatility
def memory(n_paths: int, n_boot: int) -> dict:
    out, fam = [], []
    spot = Market("rbergomi", 0.2).simulate(n_paths, generator_seed=20_060)
    own = {"nn_rough": nets("rbergomi"), "rv_rough": nets("rbergomi", "rv"), "gru_rough": nets("rbergomi", "gru")}
    ref = {"nn_heston": nets("heston"), "nn_mixture": nets(MIXTURE)}
    for cost in COSTS:
        hedgers = {"ww": WhalleyWilmott(), "ww_oracle": WhalleyWilmott(scale=oracle_scale("rbergomi", cost)),
                   **{k: v for d in (*own.values(), *ref.values()) for k, v in d.items()}}
        pl, cp, un = play(hedgers, spot, 0.2, cost)
        boot = Boot(pl, n_boot=n_boot, seed=208)
        groups = {"ww": ["ww"], "ww_oracle": ["ww_oracle"]} | {k: list(v) for k, v in (own | ref).items()}
        row = {"cost": cost, "hedgers": table(pl, cp, un, boot, groups), "tests": {}}
        for a, b in (("gru_rough", "nn_rough"), ("gru_rough", "rv_rough"), ("rv_rough", "nn_rough"), ("gru_rough", "ww_oracle"), ("nn_rough", "nn_mixture")):
            if groups.get(a) and groups.get(b):
                row["tests"][f"{a}_vs_{b}"] = test(boot, groups[a], groups[b], family=fam)
        out.append(row)
        h = row["hedgers"]
        print(f"memory c={cost}: " + " ".join(f"{k} {v['price']:.3f}" for k, v in h.items()), flush=True)
    holm(fam)
    return out


# ---------------------------------------------------------------- 9. ensemble of seeds
def ensemble(n_paths: int, n_boot: int) -> dict:
    out = []
    cases = [("gbm", "gbm", c) for c in OPT_COSTS] + [("heston", "heston", MAIN_COST), (MIXTURE, "merton", MAIN_COST), (MIXTURE, "heston", MAIN_COST)]
    sols = {}
    for ci, (trained, model, cost) in enumerate(cases):
        members = nets(trained, seeds=ALL_SEEDS)
        if len(members) < 2:
            continue
        keys = list(members)
        k3 = [k for k in keys if int(k.rsplit("_s", 1)[1]) in SEEDS]
        spot = Market(model, 0.2).simulate(n_paths, generator_seed=20_001 if model == "gbm" else 20_070 + ci)
        hedgers = {"ww": WhalleyWilmott(), "ens": EnsembleBand([members[k] for k in keys]),
                   "ens3": EnsembleBand([members[k] for k in k3]), **members}
        if model == "gbm":
            sols.setdefault(cost, solve(cost))
            hedgers["optimal"] = OptimalBand(sols[cost])
        pl, cp, un = play(hedgers, spot, 0.2, cost)
        boot = Boot(pl, n_boot=n_boot, seed=209 + ci)
        fam: list = []
        row = {"trained": trained, "model": model, "cost": cost, "n_seeds": len(keys),
               "single": [r(entropic(pl[k]).item()) for k in keys], "mean_single": r(boot.value(keys)),
               "best_single": r(min(entropic(pl[k]).item() for k in keys)), "ww": r(entropic(pl["ww"]).item()),
               "ens": summarise(pl, cp, un, "ens") | {"price_ci": rl(boot.ci("ens"))},
               "ens3": summarise(pl, cp, un, "ens3") | {"price_ci": rl(boot.ci("ens3"))},
               "tests": {"ens_vs_mean_single": test(boot, "ens", keys, family=fam), "ens3_vs_mean3": test(boot, "ens3", k3, family=fam),
                         "ens_vs_ww": test(boot, "ens", "ww", family=fam)}}
        if "optimal" in hedgers:
            opt = entropic(pl["optimal"]).item()
            row["optimal"] = r(opt)
            gap = row["ww"] - opt
            row["capture"] = {"ens": r((row["ww"] - row["ens"]["price"]) / gap, 3), "mean_single": r((row["ww"] - row["mean_single"]) / gap, 3),
                              "best_single": r((row["ww"] - row["best_single"]) / gap, 3)}
            row["tests"]["ens_vs_optimal"] = test(boot, "ens", "optimal", family=fam)
        holm(fam)
        out.append(row)
        print(f"ensemble {trained}->{model} c={cost}: singles {row['mean_single']:.4f} (best {row['best_single']:.4f}) ens {row['ens']['price']:.4f} "
              f"ww {row['ww']:.4f} opt {row.get('optimal')}", flush=True)
    return out


# ---------------------------------------------------------------- 10. symbolic rule
def symbolic(n_paths: int, n_boot: int) -> dict:
    from .symbolic import OUT as SYM_OUT, load_symbolic
    if not SYM_OUT.exists():
        return {}
    info = json.loads(SYM_OUT.read_text())
    sym, sym_fit = load_symbolic("refined"), load_symbolic("fitted")
    rules, reg = load_rules("refined"), load_rules("regression")
    out, fam = {"formulas": {m: {k: info[m][k] for k in ("formula_up", "formula_lo", "r2_up", "r2_lo", "size_up", "size_lo")} for m in info},
                "two_line_r2": {m: {k: v for k, v in d["regression"].items() if k.startswith("r2")} for m, d in json.loads((RESULTS / "distilled.json").read_text()).items()},
                "rows": []}, []
    cases = [(m, MAIN_COST) for m in MODELS] + [("gbm", 0.003)]
    for ci, (model, cost) in enumerate(cases):
        spot = Market(model, 0.2).simulate(n_paths, generator_seed=20_001 if model == "gbm" else 20_080 + ci)
        nn = nets(model)
        hedgers = {"ww": WhalleyWilmott(), "distilled_reg": reg[model], "distilled": rules[model],
                   "symbolic_fit": sym_fit[model], "symbolic": sym[model], **nn}
        if model == "gbm":
            hedgers["optimal"] = OptimalBand(solve(cost))
        pl, cp, un = play(hedgers, spot, 0.2, cost)
        boot = Boot(pl, n_boot=n_boot, seed=210 + ci)
        groups = {k: [k] for k in hedgers if k not in nn} | {"nn": list(nn)}
        row = {"model": model, "cost": cost, "hedgers": table(pl, cp, un, boot, groups), "tests": {}}
        h = row["hedgers"]
        gap = h["ww"]["price"] - h["nn"]["price"]
        row["recovered"] = {k: r((h["ww"]["price"] - h[k]["price"]) / gap, 3) if gap > 0 else None
                            for k in ("distilled_reg", "distilled", "symbolic_fit", "symbolic")}
        if "optimal" in h:
            og = h["ww"]["price"] - h["optimal"]["price"]
            row["capture"] = {k: r((h["ww"]["price"] - h[k]["price"]) / og, 3) for k in ("distilled", "symbolic", "nn")}
        for a, b in (("symbolic", "distilled"), ("symbolic", "nn"), ("symbolic_fit", "distilled_reg")):
            row["tests"][f"{a}_vs_{b}"] = test(boot, groups[a], groups[b], family=fam)
        out["rows"].append(row)
        print(f"symbolic {model} c={cost}: " + " ".join(f"{k} {v['price']:.4f}" for k, v in h.items()), flush=True)
    holm(fam)
    return out


# ---------------------------------------------------------------- 11. exact optimum under Heston
HESTON_OPT = RESULTS / "heston_optimum.npz"


def heston_optimum(n_paths: int, n_boot: int) -> dict:
    import numpy as np
    from .optimal import HestonSolution, OptimalBandHeston
    if not HESTON_OPT.exists():
        return {}
    z = np.load(HESTON_OPT)
    spot, var = Market("heston", 0.2).simulate_with_var(n_paths, generator_seed=20_090)
    nn, sv = nets("heston"), nets("heston", "sv")
    out, fam = {"rows": []}, []
    for cost in COSTS:
        k = f"{cost:g}"
        if f"price_{k}" not in z:
            continue
        sol = HestonSolution(float(z[f"price_{k}"]), z["x"], z["sv"], z[f"lower_{k}"], z[f"upper_{k}"], cost)
        hedgers = {"ww": WhalleyWilmott(), "ww_tuned": WhalleyWilmott(scale=tuned_ww_scale("heston", cost)),
                   "kmk": KMKBand(0.04, HESTON_KAPPA, HESTON_XI, HESTON_RHO), "optimal": OptimalBandHeston(sol), **nn, **sv}
        pl, cp, un = play(hedgers, spot, 0.2, cost, var=var)
        boot = Boot(pl, n_boot=n_boot, seed=211)
        groups = {"ww": ["ww"], "ww_tuned": ["ww_tuned"], "kmk": ["kmk"], "nn": list(nn), "nn_sv": list(sv), "optimal": ["optimal"]}
        row = {"cost": cost, "grid_price": r(sol.price), "hedgers": table(pl, cp, un, boot, groups), "tests": {}}
        h = row["hedgers"]
        gap = h["ww"]["price"] - h["optimal"]["price"]
        row["capture"] = {g: r((h["ww"]["price"] - h[g]["price"]) / gap, 3) if gap > 0 else None
                          for g in ("ww_tuned", "kmk", "nn", "nn_sv") if g in h}
        for a, b in (("nn", "optimal"), ("nn_sv", "optimal"), ("nn_sv", "nn"), ("kmk", "optimal")):
            if groups[a] and groups[b]:
                row["tests"][f"{a}_vs_{b}"] = test(boot, groups[a], groups[b], family=fam)
        out["rows"].append(row)
        if cost == MAIN_COST:  # the optimal band at three variance levels, 15 days left, against the blind network's
            x = torch.linspace(-0.08, 0.08, 81)
            ob, t, left = OptimalBandHeston(sol), 15, 15
            tau, c = torch.full_like(x, left / 250), torch.full_like(x, cost)
            out["bands"] = {"x": rl(x.tolist()), "days_left": left, "levels": []}
            for svl in (0.14, 0.2, 0.28):
                svt = torch.full_like(x, svl)
                out["bands"]["levels"].append({"sv": svl, "lo": rl(ob._interp(ob.lo, x, svt, t).tolist()), "hi": rl(ob._interp(ob.hi, x, svt, t).tolist())})
            if nn:
                with torch.no_grad():
                    lo, hi = next(iter(nn.values())).band(x, tau, torch.full_like(x, 0.2), c)
                out["bands"]["nn_lo"], out["bands"]["nn_hi"] = rl(lo.tolist()), rl(hi.tolist())
        print(f"heston optimum c={cost}: grid {sol.price:.4f} " + " ".join(f"{g} {v['price']:.4f}" for g, v in h.items())
              + f" capture {row['capture']}", flush=True)
    holm(fam)
    return out


# ---------------------------------------------------------------- 12. path-dependent claims
@torch.no_grad()
def play_path(hedgers: dict, spot, cost, product):
    from .pathdep import rollout_path
    pl, cp, un = {}, {}, {}
    for k, h in hedgers.items():
        u = rollout_path(h, spot, 0.2, cost, product)
        un[k], cp[k] = u, trade_costs(spot, u, cost)
        pl[k] = general_pl(spot, u, cost, product=product)
    return pl, cp, un


@lru_cache(maxsize=None)
def tuned_path_ww(product_name: str, cost: float) -> float:
    from .pathdep import PATH_PRODUCTS, PathWW
    prod = PATH_PRODUCTS[product_name]
    spot = Market("gbm", 0.2).simulate(TUNE_PATHS, generator_seed=5100)
    risks = {k: entropic(play_path({"w": PathWW(prod, k)}, spot, cost, prod)[0]["w"]).item() for k in WW_SCALES}
    return min(risks, key=risks.get)


def path(n_paths: int, n_boot: int) -> dict:
    from .pathdep import PATH_PRODUCTS, PathDelta, PathWW
    out, fam = [], []
    for pi, (pname, prod) in enumerate(PATH_PRODUCTS.items()):
        spot = Market("gbm", 0.2).simulate(n_paths, generator_seed=20_100 + pi)
        told, markov, gru = (nets("gbm", v, pname) for v in ("told", "markov", "gru"))
        for cost in COSTS:
            hedgers = {"delta": PathDelta(prod), "ww": PathWW(prod), "ww_tuned": PathWW(prod, tuned_path_ww(pname, cost)),
                       **told, **markov, **gru}
            pl, cp, un = play_path(hedgers, spot, cost, prod)
            boot = Boot(pl, n_boot=n_boot, seed=212 + pi)
            groups = {"delta": ["delta"], "ww": ["ww"], "ww_tuned": ["ww_tuned"], "told": list(told), "markov": list(markov), "gru": list(gru)}
            row = {"product": pname, "cost": cost, "hedgers": table(pl, cp, un, boot, groups), "tests": {}}
            h = row["hedgers"]
            if all(g in h for g in ("told", "markov", "gru")):
                gap = h["markov"]["price"] - h["told"]["price"]
                row["recovered"] = r((h["markov"]["price"] - h["gru"]["price"]) / gap, 3) if gap > 0 else None
            for a, b in (("gru", "markov"), ("told", "gru"), ("told", "ww_tuned"), ("gru", "ww_tuned")):
                if groups[a] and groups[b]:
                    row["tests"][f"{a}_vs_{b}"] = test(boot, groups[a], groups[b], family=fam)
            out.append(row)
            print(f"path {pname} c={cost}: " + " ".join(f"{g} {v['price']:.3f}" for g, v in h.items()) + f" recovered {row.get('recovered')}", flush=True)
    holm(fam)
    return out


# ---------------------------------------------------------------- 13. training budget (rough volatility)
BUDGETS = [500, 1000, 2000, 4000, 8000]


def budget(n_paths: int, n_boot: int) -> dict:
    from .train import DEFAULT_STEPS
    spot = Market("rbergomi", 0.2).simulate(n_paths, generator_seed=20_060)  # the memory section's paths
    out, fam = [], []
    for cost in (MAIN_COST, 0.003):
        hedgers, groups = {"ww": WhalleyWilmott()}, {"ww": ["ww"]}
        for steps in BUDGETS:
            for v in ("base", "rv", "gru"):
                ks = []
                for sd in SEEDS:
                    if model_path("rbergomi", sd, v, steps=steps).exists():
                        k = f"{v}_b{steps}_s{sd}"
                        hedgers[k] = load_net("rbergomi", sd, v, steps=steps)
                        ks.append(k)
                if ks:
                    groups[f"{v}_b{steps}"] = ks
        pl, cp, un = play(hedgers, spot, 0.2, cost)
        boot = Boot(pl, n_boot=n_boot, seed=213)
        tab = table(pl, cp, un, boot, groups)
        rows = []
        for steps in BUDGETS:
            row = {"steps": steps, "default": steps == DEFAULT_STEPS, "hedgers": {v: tab.get(f"{v}_b{steps}") for v in ("base", "rv", "gru")}, "tests": {}}
            for a, b in (("gru", "base"), ("gru", "rv")):
                ga, gb = groups.get(f"{a}_b{steps}"), groups.get(f"{b}_b{steps}")
                if ga and gb:
                    row["tests"][f"{a}_vs_{b}"] = test(boot, ga, gb, family=fam)
            rows.append(row)
        out.append({"cost": cost, "ww": tab["ww"], "rows": rows})
        print(f"budget c={cost}: " + " | ".join(f"{x['steps']}: " + " ".join(f"{v} {d['price']:.3f}" for v, d in x["hedgers"].items() if d) for x in rows), flush=True)
    holm(fam)
    return out


def finite(x):
    """NaN or infinity -> None, so the JSON stays valid for the site."""
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return None if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))) else x


SECTIONS = {"optimum": optimum, "rough": rough, "digital": digital, "fixed_costs": fixed_costs,
            "two_instruments": two_instruments, "adversarial": adversarial, "seeds": seeds,
            "memory": memory, "ensemble": ensemble, "symbolic": symbolic,
            "heston_optimum": heston_optimum, "path": path, "budget": budget}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--paths", type=int, default=100_000)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--only", nargs="*", default=list(SECTIONS))
    p.add_argument("--out", default="advanced.json")
    args = p.parse_args()
    t0 = time.time()
    path = RESULTS / args.out
    res = json.loads(path.read_text()) if path.exists() and set(args.only) != set(SECTIONS) else {}
    res["config"] = {"n_paths": args.paths, "n_boot": args.boot, "costs": COSTS, "opt_costs": OPT_COSTS, "main_cost": MAIN_COST,
                     "fixed_cost": FIXED_COST, "impact": IMPACT, "swap_cost_mult": VS_COST_MULT}
    for name in args.only:
        res[name] = SECTIONS[name](args.paths, args.boot)
    res["config"]["runtime_s"] = round(time.time() - t0)
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(finite(res), indent=1, allow_nan=False))
    print(f"wrote results/{args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
