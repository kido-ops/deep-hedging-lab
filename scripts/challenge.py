"""Exploratory CVaR fits and disjoint seed groups on shared fresh test paths."""

import json
from pathlib import Path

import torch
from cvar_eval import Market, band, es, hedge_pl, paired, policy, rollout, targets


def adaptive(t, params):
    buy, sell, time, sensitivity = params
    prev = torch.zeros_like(t[:, 0])
    positions = []
    for i, d in enumerate(t.unbind(1)):
        scale = (1 + time * (2 * i / (t.size(1) - 1) - 1)) * (
            1 + sensitivity * (4 * d * (1 - d) - 0.5)
        )
        prev = prev.clamp(d - buy * scale, d + sell * scale).clamp(0, 1)
        positions.append(prev)
    return torch.stack([*positions, prev], 1)


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    market = Market("merton")

    def loss(s, u):
        return -hedge_pl(s, u.float(), 0.001).double().numpy()

    s = market.simulate(30000, generator_seed=830001)
    t = targets(s)
    params = [0.075, 0.075, 0.0, 0.0]

    def score(p):
        return es(loss(s, adaptive(t, p)))

    for step in [1, 0.5, 0.25, 0.125]:
        for j in range(4):

            def trial(k, params=params, j=j, step=step):
                p = params.copy()
                p[j] += k * step * (0.025 if j < 2 else 0.25)
                p[j] = max(0, min(0.3, p[j])) if j < 2 else max(-0.9, min(0.9, p[j]))
                return p

            params = min(map(trial, [0, -1, 1, -2, 2, -3, 3]), key=score)
    result = {"params": params, "tune": score(params), "groups": {}}
    s = market.simulate(100000, generator_seed=830002)
    t = targets(s)
    ref = loss(s, adaptive(t, params))
    result.update(adaptive=es(ref), constant=es(loss(s, band(t, 0.075))))
    totals = {n: torch.zeros_like(s, dtype=torch.float64) for n in (1, 2, 5, 10, 20)}
    for i in range(100, 140):
        h = policy(i)
        u = torch.cat([rollout(h, b, 0.2, 0.001) for b in s.split(10000)])
        for n, total in totals.items():
            total += u
            if (i + 1) % n == 0:
                l = loss(s, total / n)
                result["groups"].setdefault(n, []).append(es(l))
                if n == 20:
                    result[f"saving_{i - 19}"] = paired(ref, l)
                total.zero_()
    return result


if __name__ == "__main__":
    Path("results/challenge.json").write_text(
        json.dumps(run(), indent=2, allow_nan=False) + "\n"
    )
