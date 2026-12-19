"""Distil a trained band network into a six-number closed-form rule.

For each market model we roll the network over simulated paths drawn from its own
training distribution (cost > 0), record the states it visits, and regress the log
of its band distances (averaged over the training seeds) on the log of the textbook
Whalley-Wilmott half-width and the standardised moneyness:

    log(upper - delta) = u0 + u1 log W + u2 z
    log(delta - lower) = l0 + l1 log W + l2 z

That is pure distillation: the formula only imitates the network. ``refine`` then
keeps the formula and its six numbers as a starting point and tunes them directly on
the training objective (entropic risk, a = 1) over the training distribution of
(cost, vol), 300 Adam steps on fresh paths. The study evaluates both versions with
dhlab.hedgers.DistilledBand to measure how much of the network's edge two lines of
algebra recover, and whether the network's *shape* is what carries it.
"""
from __future__ import annotations

import json

import torch
from pfhedge.nn.functional import ww_width

from .hedgers import DistilledBand, product_delta, product_gamma, rollout
from .markets import CALL, DT, MODELS, N_STEPS, STRIKE, Market
from .metrics import entropic, hedge_pl
from .train import MIXTURE, ROOT, load_net, sample_condition

OUT = ROOT / "results" / "distilled.json"


@torch.no_grad()
def visited_states(model: str, nets, n_conditions: int = 40, n_paths: int = 1500, seed: int = 0):
    gen = torch.Generator().manual_seed(9000 + seed)
    rows = []
    for c in range(n_conditions):
        cost, vol = sample_condition(gen)
        cost = max(cost, 1e-4)  # the rule is fitted where there is a band
        m = MODELS[c % len(MODELS)] if model == MIXTURE else model
        spot = Market(m, vol).simulate(n_paths, generator_seed=9100 + c)
        t = torch.arange(N_STEPS).repeat(n_paths)
        lm = (spot[:, :N_STEPS] / STRIKE).log().reshape(-1)
        tau = (N_STEPS - t) * DT
        rows.append(torch.stack([lm, tau.float(), torch.full_like(lm, vol), torch.full_like(lm, cost)], 1))
    return torch.cat(rows)


@torch.no_grad()
def fit(model: str, seeds=(0, 1, 2)) -> dict:
    nets = [load_net(model, s) for s in seeds]
    x = visited_states(model, nets)
    lm, tau, vol, cost = x.unbind(1)
    delta = product_delta(CALL, lm, tau, vol)
    ups, los = [], []
    for net in nets:
        lo, hi = net.band(lm, tau, vol, cost)
        ups.append(hi - delta)
        los.append(delta - lo)
    up, lo = torch.stack(ups).mean(0), torch.stack(los).mean(0)
    w = ww_width(product_gamma(CALL, lm, tau, vol), STRIKE * lm.exp(), cost)
    keep = (w > 1e-6) & (up > 1e-5) & (lo > 1e-5)
    z = lm / (vol * tau.sqrt())
    A = torch.stack([torch.ones_like(z), w.log(), z], 1)[keep].double()
    out = {}
    for name, target in (("up", up), ("lo", lo)):
        y = target[keep].log().double()
        coef = torch.linalg.lstsq(A, y.unsqueeze(1)).solution.squeeze(1)
        resid = y - A @ coef
        out[name] = [round(v, 4) for v in coef.tolist()]
        out[f"r2_{name}"] = round(1 - resid.var().item() / y.var().item(), 3)
    out["n_states"] = int(keep.sum())
    return out


def refine(model: str, start: dict, steps: int = 300, conditions: int = 4, n_paths: int = 1024, seed: int = 0) -> dict:
    torch.manual_seed(20_000 + seed)
    gen = torch.Generator().manual_seed(21_000 + seed)
    up = torch.tensor(start["up"], requires_grad=True)
    lo = torch.tensor(start["lo"], requires_grad=True)
    rule = DistilledBand(start["up"], start["lo"])
    opt = torch.optim.Adam([up, lo], lr=0.02)
    for _ in range(steps):
        loss = 0.0
        for _ in range(conditions):
            cost, vol = sample_condition(gen)
            cost = max(cost, 1e-4)
            m = MODELS[int(torch.randint(len(MODELS), (1,), generator=gen))] if model == MIXTURE else model
            spot = Market(m, vol).simulate(n_paths)
            rule.up, rule.lo = up, lo
            loss = loss + entropic(hedge_pl(spot, rollout(rule, spot, vol, cost), cost)) / conditions
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"up": [round(v, 4) for v in up.tolist()], "lo": [round(v, 4) for v in lo.tolist()], "steps": steps}


def load_rules(kind: str = "refined") -> dict[str, DistilledBand]:
    rules = json.loads(OUT.read_text())
    return {m: DistilledBand(r[kind]["up"], r[kind]["lo"]) for m, r in rules.items()}


def main() -> None:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    rules = {}
    # one rule per market, plus one common rule fitted to the mixture-trained network and
    # refined on paths drawn from all three markets
    for m in (*MODELS, MIXTURE):
        reg = fit(m)
        rules[m] = {"regression": reg, "refined": refine(m, reg)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rules, indent=1))
    for m, r in rules.items():
        print(m, r)


if __name__ == "__main__":
    main()
