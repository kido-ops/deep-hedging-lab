"""Run the evaluation study and write results/results.json.

Experiments (all on fresh evaluation paths, independent of training/tuning paths;
every hedger is evaluated on the *same* paths so differences are paired):

1. in_model   - each model x cost level: naked, BS delta, Leland, Whalley-Wilmott,
                WW with a tuned band width, band network trained on that model,
                and the mixture-trained ("robust") network.
2. cross      - network trained on model A (or the mixture), evaluated on model B (10 bp).
3. wrong_vol  - every hedger believes vol = 20% while the true GBM/Heston vol varies.

Baselines that need no training (delta, Leland, WW) are the same everywhere;
"ww_tuned" scales the WW band by a factor chosen on separate tuning paths of the
model the hedger *believes* in, which is the fair non-neural counterpart of training.
"""
from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache

import torch

from .hedgers import BandNet, BSDelta, Leland, NoHedge, WhalleyWilmott, rollout
from .markets import MODELS, Market
from .metrics import bootstrap, entropic, hedge_pl, summarize
from .train import MIXTURE, ROOT, TRAIN_MODELS, model_path

RESULTS = ROOT / "results"
COSTS = [0.0, 0.0005, 0.001, 0.002, 0.003]
CROSS_COST = 0.001
TRUE_VOLS = [0.15, 0.2, 0.25, 0.3, 0.35]
BELIEVED_VOL = 0.2
SEEDS = [0, 1, 2]
WW_SCALES = [0.25, 0.35, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0]
TUNE_PATHS = 30_000


def load_nets(models=TRAIN_MODELS, seeds=SEEDS) -> dict[tuple[str, int], BandNet]:
    """Loads every available (model, seed); the mixture network may have fewer seeds."""
    nets = {}
    for m in models:
        for s in seeds:
            if not model_path(m, s).exists() and m == MIXTURE and s > 0:
                continue
            net = BandNet()
            net.load_state_dict(torch.load(model_path(m, s), weights_only=True))
            net.eval()
            nets[(m, s)] = net
    return nets


@lru_cache(maxsize=None)
@torch.no_grad()
def tuned_ww_scale(model: str, cost: float, vol: float = BELIEVED_VOL) -> float:
    """Band-width multiplier minimising entropic risk on dedicated tuning paths."""
    if cost == 0:
        return 1.0
    spot = Market(model, vol).simulate(TUNE_PATHS, generator_seed=5000 + MODELS.index(model))
    risks = {k: entropic(hedge_pl(spot, rollout(WhalleyWilmott(scale=k), spot, vol, cost), cost)).item() for k in WW_SCALES}
    return min(risks, key=risks.get)


def histogram(pls: dict[str, torch.Tensor], bins: int = 60) -> dict:
    allv = torch.cat(list(pls.values()))
    lo, hi = torch.quantile(allv, torch.tensor([0.002, 0.998])).tolist()
    edges = torch.linspace(lo, hi, bins + 1)
    out = {"edges": [round(e, 4) for e in edges.tolist()], "counts": {}}
    for k, v in pls.items():
        out["counts"][k] = torch.histc(v.clamp(lo, hi), bins=bins, min=lo, max=hi).int().tolist()
    return out


def r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def ci(t: tuple[float, float, float]) -> list[float]:
    return [r(t[0]), r(t[1]), r(t[2])]


@torch.no_grad()
def evaluate(market: Market, hedgers: dict, vol_belief: float, cost: float, n_paths: int, seed: int):
    spot = market.simulate(n_paths, generator_seed=seed)
    pls, units = {}, {}
    for name, h in hedgers.items():
        units[name] = rollout(h, spot, vol_belief, cost)
        pls[name] = hedge_pl(spot, units[name], cost)
    return spot, pls, units


def stats(pls, units, spot, cost, name):
    return {k: r(v) for k, v in summarize(pls[name], units[name], spot, cost).items()}


def run(n_paths: int, n_boot: int, seeds=SEEDS) -> dict:
    global SEEDS
    SEEDS = list(seeds)
    nets = load_nets(seeds=SEEDS)
    base = {"naked": NoHedge(), "delta": BSDelta(), "leland": Leland(), "ww": WhalleyWilmott()}
    res: dict = {
        "config": {
            "n_paths": n_paths,
            "n_boot": n_boot,
            "costs": COSTS,
            "cross_cost": CROSS_COST,
            "true_vols": TRUE_VOLS,
            "believed_vol": BELIEVED_VOL,
            "seeds": SEEDS,
            "ww_scales": WW_SCALES,
            "tune_paths": TUNE_PATHS,
        },
        "in_model": [],
        "cross": [],
        "wrong_vol": [],
    }

    # 1. in-model study
    for mi, model in enumerate(MODELS):
        for cost in COSTS:
            k = tuned_ww_scale(model, cost)
            hedgers = dict(base, ww_tuned=WhalleyWilmott(scale=k), nn_mix=nets[(MIXTURE, 0)])
            for s in SEEDS:
                hedgers[f"nn_s{s}"] = nets[(model, s)]
            spot, pls, units = evaluate(Market(model, 0.2), hedgers, 0.2, cost, n_paths, 1000 + 10 * mi)  # same paths at every cost
            row = {"model": model, "cost": cost, "ww_scale": k, "hedgers": {}}
            for name in ["naked", "delta", "leland", "ww", "ww_tuned", "nn_s0", "nn_mix"]:
                key = "nn" if name == "nn_s0" else name
                row["hedgers"][key] = stats(pls, units, spot, cost, name)
                row["hedgers"][key]["price_ci"] = ci(bootstrap(pls[name], "entropic", n_boot=n_boot))[1:]
                row["hedgers"][key]["cvar95_ci"] = ci(bootstrap(pls[name], "cvar95", n_boot=n_boot))[1:]
            row["nn_seed_prices"] = [stats(pls, units, spot, cost, f"nn_s{s}")["price"] for s in SEEDS]
            row["diff"] = {
                f"nn_minus_{b}_{stat}": ci(bootstrap(pls["nn_s0"], stat, y=pls[b], n_boot=n_boot))
                for b in ["ww", "delta", "leland", "ww_tuned"]
                for stat in ["entropic", "cvar95"]
            }
            row["diff"]["mix_minus_ww_entropic"] = ci(bootstrap(pls["nn_mix"], "entropic", y=pls["ww"], n_boot=n_boot))
            row["diff"]["mix_minus_nn_entropic"] = ci(bootstrap(pls["nn_mix"], "entropic", y=pls["nn_s0"], n_boot=n_boot))
            row["hist"] = histogram({kk: pls[kk] for kk in ["delta", "ww", "nn_s0"]})
            res["in_model"].append(row)
            h = row["hedgers"]
            print(f"in_model {model} c={cost}: ww {h['ww']['price']:.3f} tuned(x{k}) {h['ww_tuned']['price']:.3f} "
                  f"leland {h['leland']['price']:.3f} nn {h['nn']['price']:.3f} mix {h['nn_mix']['price']:.3f}", flush=True)

    # 2. cross-model misspecification
    for ei, eval_model in enumerate(MODELS):
        hedgers = dict(base)
        for t in TRAIN_MODELS:
            if t in MODELS:
                hedgers[f"ww_tuned_{t}"] = WhalleyWilmott(scale=tuned_ww_scale(t, CROSS_COST))
            for s in SEEDS:
                if (t, s) in nets:
                    hedgers[f"nn_{t}_s{s}"] = nets[(t, s)]
        spot, pls, units = evaluate(Market(eval_model, 0.2), hedgers, 0.2, CROSS_COST, n_paths, 2000 + ei)
        oracle = f"nn_{eval_model}_s0"
        for train_model in TRAIN_MODELS:
            name = f"nn_{train_model}_s0"
            row = {
                "train": train_model,
                "eval": eval_model,
                "ww_price": stats(pls, units, spot, CROSS_COST, "ww")["price"],
                "delta_price": stats(pls, units, spot, CROSS_COST, "delta")["price"],
                "leland_price": stats(pls, units, spot, CROSS_COST, "leland")["price"],
                "oracle_price": stats(pls, units, spot, CROSS_COST, oracle)["price"],
                "nn": stats(pls, units, spot, CROSS_COST, name),
                "seeds": [],
            }
            if train_model in MODELS:
                tw = f"ww_tuned_{train_model}"
                row["ww_tuned_price"] = stats(pls, units, spot, CROSS_COST, tw)["price"]
                row["minus_ww_tuned_entropic"] = ci(bootstrap(pls[name], "entropic", y=pls[tw], n_boot=n_boot))
                row["ww_tuned_minus_ww_entropic"] = ci(bootstrap(pls[tw], "entropic", y=pls["ww"], n_boot=n_boot))
            for stat in ["entropic", "cvar95"]:
                row[f"minus_ww_{stat}"] = ci(bootstrap(pls[name], stat, y=pls["ww"], n_boot=n_boot))
                row[f"minus_oracle_{stat}"] = ci(bootstrap(pls[name], stat, y=pls[oracle], n_boot=n_boot))
            for s in [s for s in SEEDS if (train_model, s) in nets]:
                n_s = f"nn_{train_model}_s{s}"
                row["seeds"].append(
                    {
                        "price": stats(pls, units, spot, CROSS_COST, n_s)["price"],
                        "minus_ww_entropic": ci(bootstrap(pls[n_s], "entropic", y=pls["ww"], n_boot=n_boot // 2)),
                    }
                )
            res["cross"].append(row)
            print(f"cross train={train_model} eval={eval_model}: nn-ww {row['minus_ww_entropic']} nn-oracle {row['minus_oracle_entropic']}", flush=True)

    # 3. wrong vol level: hedgers believe 20%
    for mi, model in enumerate(["gbm", "heston"]):
        k = tuned_ww_scale(model, CROSS_COST)
        for vi, true_vol in enumerate(TRUE_VOLS):
            hedgers = dict(base, ww_tuned=WhalleyWilmott(scale=k), nn_mix=nets[(MIXTURE, 0)])
            for s in SEEDS:
                hedgers[f"nn_s{s}"] = nets[(model, s)]
            spot, pls, units = evaluate(
                Market(model, true_vol), hedgers, BELIEVED_VOL, CROSS_COST, n_paths, 3000 + 10 * mi + vi
            )
            row = {"model": model, "true_vol": true_vol, "hedgers": {}}
            for name in ["delta", "leland", "ww", "ww_tuned", "nn_s0", "nn_mix"]:
                row["hedgers"]["nn" if name == "nn_s0" else name] = stats(pls, units, spot, CROSS_COST, name)
            # reference: network that is *told* the true vol (what it was trained to use)
            u_inf = rollout(nets[(model, 0)], spot, true_vol, CROSS_COST)
            row["hedgers"]["nn_informed"] = {
                kk: r(v) for kk, v in summarize(hedge_pl(spot, u_inf, CROSS_COST), u_inf, spot, CROSS_COST).items()
            }
            for stat in ["entropic", "cvar95"]:
                row[f"nn_minus_ww_{stat}"] = ci(bootstrap(pls["nn_s0"], stat, y=pls["ww"], n_boot=n_boot))
            row["nn_minus_ww_tuned_entropic"] = ci(bootstrap(pls["nn_s0"], "entropic", y=pls["ww_tuned"], n_boot=n_boot))
            row["seed_minus_ww_entropic"] = [
                ci(bootstrap(pls[f"nn_s{s}"], "entropic", y=pls["ww"], n_boot=n_boot // 2)) for s in SEEDS
            ]
            res["wrong_vol"].append(row)
            print(f"wrong_vol {model} true={true_vol}: nn-ww {row['nn_minus_ww_entropic']} nn-tuned {row['nn_minus_ww_tuned_entropic']}", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--paths", type=int, default=100_000)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--out", default="results.json")
    args = p.parse_args()
    t0 = time.time()
    res = run(args.paths, args.boot, args.seeds)
    res["config"]["runtime_s"] = round(time.time() - t0)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / args.out).write_text(json.dumps(res, indent=1))
    print(f"wrote results/{args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
