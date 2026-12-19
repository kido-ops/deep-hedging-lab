"""Run the evaluation study and write results/results.json.

Experiments (all on fresh evaluation paths, independent of training paths,
each hedger evaluated on the *same* paths so differences are paired):

1. in_model   - each model x cost level: naked, BS delta, Whalley-Wilmott,
                band network trained on that model.
2. cross      - band network trained on model A, evaluated on model B (10 bps).
3. wrong_vol  - every hedger believes vol = 20% while the true GBM/Heston vol varies.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .hedgers import BandNet, BSDelta, NoHedge, WhalleyWilmott, rollout
from .markets import MODELS, Market
from .metrics import bootstrap, hedge_pl, summarize
from .train import ROOT, model_path

RESULTS = ROOT / "results"
COSTS = [0.0, 0.0005, 0.001, 0.002, 0.003]
CROSS_COST = 0.001
TRUE_VOLS = [0.15, 0.2, 0.25, 0.3, 0.35]
BELIEVED_VOL = 0.2
SEEDS = [0, 1, 2]


def load_nets(models=MODELS, seeds=SEEDS) -> dict[tuple[str, int], BandNet]:
    nets = {}
    for m in models:
        for s in seeds:
            net = BandNet()
            net.load_state_dict(torch.load(model_path(m, s), weights_only=True))
            net.eval()
            nets[(m, s)] = net
    return nets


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


def run(n_paths: int, n_boot: int, seeds=SEEDS) -> dict:
    global SEEDS
    SEEDS = list(seeds)
    nets = load_nets(seeds=SEEDS)
    base = {"naked": NoHedge(), "delta": BSDelta(), "ww": WhalleyWilmott()}
    res: dict = {
        "config": {
            "n_paths": n_paths,
            "n_boot": n_boot,
            "costs": COSTS,
            "cross_cost": CROSS_COST,
            "true_vols": TRUE_VOLS,
            "believed_vol": BELIEVED_VOL,
            "seeds": SEEDS,
        },
        "in_model": [],
        "cross": [],
        "wrong_vol": [],
    }

    # 1. in-model study
    for mi, model in enumerate(MODELS):
        for ci_, cost in enumerate(COSTS):
            hedgers = dict(base)
            for s in SEEDS:
                hedgers[f"nn_s{s}"] = nets[(model, s)]
            spot, pls, units = evaluate(Market(model, 0.2), hedgers, 0.2, cost, n_paths, 1000 + 10 * mi)  # same paths at every cost level
            row = {"model": model, "cost": cost, "hedgers": {}}
            for name in ["naked", "delta", "ww", "nn_s0"]:
                key = "nn" if name == "nn_s0" else name
                row["hedgers"][key] = {k: r(v) for k, v in summarize(pls[name], units[name], spot, cost).items()}
                row["hedgers"][key]["price_ci"] = ci(bootstrap(pls[name], "entropic", n_boot=n_boot))[1:]
                row["hedgers"][key]["cvar95_ci"] = ci(bootstrap(pls[name], "cvar95", n_boot=n_boot))[1:]
            row["nn_seed_prices"] = [r(summarize(pls[f"nn_s{s}"], units[f"nn_s{s}"], spot, cost)["price"]) for s in SEEDS]
            row["diff"] = {
                f"nn_minus_{b}_{stat}": ci(bootstrap(pls["nn_s0"], stat, y=pls[b], n_boot=n_boot))
                for b in ["ww", "delta"]
                for stat in ["entropic", "cvar95"]
            }
            row["hist"] = histogram({k: pls[k] for k in ["delta", "ww", "nn_s0"]})
            res["in_model"].append(row)
            print(f"in_model {model} c={cost}: ww {row['hedgers']['ww']['price']:.3f} nn {row['hedgers']['nn']['price']:.3f}", flush=True)

    # 2. cross-model misspecification
    for ei, eval_model in enumerate(MODELS):
        hedgers = dict(base)
        for m in MODELS:
            for s in SEEDS:
                hedgers[f"nn_{m}_s{s}"] = nets[(m, s)]
        spot, pls, units = evaluate(Market(eval_model, 0.2), hedgers, 0.2, CROSS_COST, n_paths, 2000 + ei)
        for train_model in MODELS:
            row = {
                "train": train_model,
                "eval": eval_model,
                "ww_price": r(summarize(pls["ww"], units["ww"], spot, CROSS_COST)["price"]),
                "delta_price": r(summarize(pls["delta"], units["delta"], spot, CROSS_COST)["price"]),
                "nn": {},
                "seeds": [],
            }
            name = f"nn_{train_model}_s0"
            row["nn"] = {k: r(v) for k, v in summarize(pls[name], units[name], spot, CROSS_COST).items()}
            for stat in ["entropic", "cvar95"]:
                row[f"minus_ww_{stat}"] = ci(bootstrap(pls[name], stat, y=pls["ww"], n_boot=n_boot))
                row[f"minus_oracle_{stat}"] = ci(
                    bootstrap(pls[name], stat, y=pls[f"nn_{eval_model}_s0"], n_boot=n_boot)
                )
            for s in SEEDS:
                n_s = f"nn_{train_model}_s{s}"
                row["seeds"].append(
                    {
                        "price": r(summarize(pls[n_s], units[n_s], spot, CROSS_COST)["price"]),
                        "minus_ww_entropic": ci(bootstrap(pls[n_s], "entropic", y=pls["ww"], n_boot=n_boot // 2)),
                    }
                )
            res["cross"].append(row)
            print(f"cross train={train_model} eval={eval_model}: nn-ww {row['minus_ww_entropic']}", flush=True)

    # 3. wrong vol level: hedgers believe 20%
    for mi, model in enumerate(["gbm", "heston"]):
        for vi, true_vol in enumerate(TRUE_VOLS):
            hedgers = dict(base)
            for s in SEEDS:
                hedgers[f"nn_s{s}"] = nets[(model, s)]
            spot, pls, units = evaluate(
                Market(model, true_vol), hedgers, BELIEVED_VOL, CROSS_COST, n_paths, 3000 + 10 * mi + vi
            )
            row = {"model": model, "true_vol": true_vol, "hedgers": {}}
            for name in ["delta", "ww", "nn_s0"]:
                key = "nn" if name == "nn_s0" else name
                row["hedgers"][key] = {k: r(v) for k, v in summarize(pls[name], units[name], spot, CROSS_COST).items()}
            # reference: network that is *told* the true vol (what it was trained to use)
            u_inf = rollout(nets[(model, 0)], spot, true_vol, CROSS_COST)
            row["hedgers"]["nn_informed"] = {
                k: r(v) for k, v in summarize(hedge_pl(spot, u_inf, CROSS_COST), u_inf, spot, CROSS_COST).items()
            }
            for stat in ["entropic", "cvar95"]:
                row[f"nn_minus_ww_{stat}"] = ci(bootstrap(pls["nn_s0"], stat, y=pls["ww"], n_boot=n_boot))
            row["seed_minus_ww_entropic"] = [
                ci(bootstrap(pls[f"nn_s{s}"], "entropic", y=pls["ww"], n_boot=n_boot // 2)) for s in SEEDS
            ]
            res["wrong_vol"].append(row)
            print(f"wrong_vol {model} true={true_vol}: nn-ww {row['nn_minus_ww_entropic']}", flush=True)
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
