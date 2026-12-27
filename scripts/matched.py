"""Exploratory matched budgets. No jump projection inside either fitted policy."""

import json
import sys
from pathlib import Path

import torch
from challenge import adaptive
from cvar_eval import BSDelta, Market, es, hedge_pl, paired, policy, rollout
from cvar_train import OUT, cvar, fit, make_net, premium, sim_batch

SEEDS = range(100, 105)


def special(n, g):
    return Market("merton").simulate(n), torch.full((n,), 0.2)


def fit_rule(batch, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 10000)
    p = torch.nn.Parameter(torch.tensor([0.075, 0.075, 0.0, 0.0]))
    opt = torch.optim.Adam([p], lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600)
    for _ in range(600):
        s, q = batch(512, g)
        d = rollout(BSDelta(), s, q, 0.001)[:, :-1]
        u = adaptive(d, p)
        loss = cvar(hedge_pl(s, u, 0.001) / premium(q))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p], 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        with torch.no_grad():
            p[:2].clamp_(0, 0.3)
            p[2:].clamp_(-0.9, 0.9)
    return p.detach().tolist()


def train(seed):
    torch.manual_seed(seed)
    net = make_net()
    history = fit(net, special, seed, 600, 0.002)
    torch.save(net.state_dict(), OUT / f"special_{seed}.pt")
    record = {
        "history": history,
        "wide": fit_rule(sim_batch, seed),
        "special": fit_rule(special, seed),
    }
    (OUT / f"matched_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(seed, flush=True)


if __name__ == "__main__" and len(sys.argv) > 1:
    torch.set_num_threads(1)
    for i in sys.argv[1:]:
        train(int(i))


@torch.no_grad()
def evaluate():
    from cvar_eval import targets

    torch.set_num_threads(2)
    params = json.loads(Path("results/challenge.json").read_text())["params"]
    fits = [json.loads((OUT / f"matched_{seed}.json").read_text()) for seed in SEEDS]
    result = {}
    for i, market in enumerate(("merton", "gbm", "heston")):
        s = Market(market).simulate(50000, generator_seed=840001 + i)
        d = rollout(BSDelta(), s, 0.2, 0.001)[:, :-1]

        def loss(u, s=s):
            return -hedge_pl(s, u.float(), 0.001).double().numpy()

        losses = {}
        for kind in ("wide", "special"):
            models = [policy(seed, kind) for seed in SEEDS]
            units = [
                torch.cat([rollout(h, b, 0.2, 0.001) for b in s.split(10000)])
                for h in models
            ]
            losses[kind + "_net"] = loss(torch.stack(units).double().mean(0))
            losses[kind + "_band"] = loss(
                torch.stack([adaptive(d, r[kind]) for r in fits]).double().mean(0)
            )
        if market == "merton":
            losses["projection_band"] = loss(adaptive(targets(s), params))
        result[market] = {
            "scores": {k: es(x) for k, x in losses.items()},
            "savings": {
                k: paired(losses[k + "_band"], losses[k + "_net"])
                for k in ("wide", "special")
            },
        }
        result[market]["specialization"] = paired(
            losses["wide_net"], losses["special_net"]
        )
        if i == 0:
            result[market]["against_projection"] = paired(
                losses["projection_band"], losses["special_net"]
            )
    return result


if __name__ == "__main__" and len(sys.argv) == 1:
    Path("results/matched.json").write_text(
        json.dumps(evaluate(), indent=2, allow_nan=False) + "\n"
    )
