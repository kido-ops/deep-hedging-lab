"""Protocol primary comparison. Run after training all seeds."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from cvar_train import OUT, SEEDS
from jump_audit import band

from dhlab.diagnostics import Capped
from dhlab.hedgers import BSDelta, Leland, WhalleyWilmott, rollout
from dhlab.jump_variance import targets
from dhlab.markets import Market
from dhlab.metrics import hedge_pl
from dhlab.walkforward import MAIN_COST, make_net


def policy(seed, fold="wide"):
    net = make_net()
    net.load_state_dict(torch.load(OUT / f"{fold}_{seed}.pt", weights_only=True))
    return Capped(net.eval())


def es(loss):
    k = math.ceil(0.05 * loss.size)
    return float(np.partition(loss.ravel(), -k)[-k:].mean())


def paired(a, b, block=1):
    # Last dimension indexes paths or aligned FX dates.
    n = a.shape[-1]
    gen = np.random.default_rng(820027)

    def draw():
        if block == 1:
            return gen.integers(n, size=n)
        start = gen.integers(n - block + 1, size=math.ceil(n / block))
        return (start[:, None] + np.arange(block)).ravel()[:n]

    boot = []
    for _ in range(2000):
        i = draw()
        boot.append(es(a[..., i]) - es(b[..., i]))
    return [es(a) - es(b), *np.quantile(boot, [0.025, 0.975]).tolist()]


def classical(s):
    yield "delta", rollout(BSDelta(), s, 0.2, MAIN_COST)
    yield "leland", rollout(Leland(), s, 0.2, MAIN_COST)
    for w in (0.25, 0.35, 0.5, 0.7, 1, 1.4, 2):
        yield f"ww_{w}", rollout(WhalleyWilmott(scale=w), s, 0.2, MAIN_COST)
    target = targets(s)
    for w in (0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3):
        yield f"projection_{w}", band(target, w)


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    market = Market("merton")

    def loss(s, u):
        return -hedge_pl(s, u, MAIN_COST).double().numpy()

    s = market.simulate(30000, generator_seed=820025)
    tune = {k: es(loss(s, u)) for k, u in classical(s)}
    choice = min(tune, key=tune.get)
    s = market.simulate(100000, generator_seed=820026)
    scores = {}
    for k, u in classical(s):
        l = loss(s, u)
        scores[k] = es(l)
        if k == choice:
            ref = l
    total = torch.zeros_like(s, dtype=torch.float64)
    seeds = {}
    for i in SEEDS:
        h = policy(i)
        u = torch.cat([rollout(h, b, 0.2, MAIN_COST) for b in s.split(10000)])
        seeds[i] = es(loss(s, u))
        total += u.double()
    ens = loss(s, (total / len(SEEDS)).float())
    return {
        "selected": choice,
        "tune": tune,
        "classical": scores,
        "seeds": seeds,
        "ensemble": es(ens),
        "saving": paired(ref, ens),
        "seed_sd": float(np.std(list(seeds.values()), ddof=1)),
    }


if __name__ == "__main__":
    Path("results/cvar_primary.json").write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
