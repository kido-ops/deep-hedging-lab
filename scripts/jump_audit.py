"""Exploratory Merton comparison at 10 bp. Independent tuning and evaluation streams."""
import json
import math
from pathlib import Path

import torch

from dhlab.hedgers import WhalleyWilmott, rollout
from dhlab.markets import DT, JUMP_MEAN, JUMP_STD, STRIKE, Market
from dhlab.metrics import hedge_pl, entropic, cvar
from dhlab.train import load_net


def delta(lm, tau, sigma, intensity, terms=18):
    """Spot derivative of the discounted call under the simulator's zero-drift law.

    Conditioning on the jump count gives lognormal components. Differentiating
    weights their normal CDFs by a Poisson law with stock-tilted intensity.
    """
    mean = JUMP_MEAN + JUMP_STD**2 / 2
    rate = intensity * math.exp(mean)
    w = torch.exp(-rate*tau)
    total = torch.zeros_like(lm)
    for i in range(terms):
        v = sigma**2*tau + i*JUMP_STD**2
        d1 = (lm - (rate-intensity)*tau + i*mean + v/2)/v.sqrt()
        total += w*torch.special.ndtr(d1)
        w = w*(rate*tau)/(i+1)
    return total


def band(target, width):
    prev = torch.zeros_like(target[:, 0])
    units = []
    for d in target.unbind(1):
        prev = prev.clamp(d-width, d+width)
        units.append(prev)
    return torch.stack([*units, prev], 1)


@torch.no_grad()
def run():
    torch.set_num_threads(3)
    market = Market('merton')
    cost = .001

    def sample(n, seed):
        s = market.simulate(n, generator_seed=seed)
        tau = torch.arange(30, 0, -1)*DT
        return s, delta((s[:, :-1]/STRIKE).log(), tau, market.merton_sigma, market.jump_rate)

    s, target = sample(30000, 47301)
    widths = [0., .01, .025, .05, .075, .10, .15, .20, .30]
    losses = [hedge_pl(s, band(target, w), cost) for w in widths]
    chosen = {name: min(range(len(widths)), key=lambda i: float(fn(losses[i])))
              for name, fn in [('es', cvar), ('risk', entropic)]}
    nets = [load_net('merton', i) for i in range(3)]
    result = dict(grid=widths, width={k: widths[i] for k, i in chosen.items()}, batches={})
    for seed in range(47302, 47305):
        s, target = sample(100000, seed)
        units = {'jump_delta': [band(target, 0.)], 'ww': [rollout(WhalleyWilmott(), s, .2, cost)],
                 'net': [rollout(net, s, .2, cost) for net in nets]}
        units.update({k: [band(target, widths[i])] for k, i in chosen.items()})
        row = {}
        for k, group in units.items():
            pl = [hedge_pl(s, u, cost).double() for u in group]
            row[k] = {name: sum(float(fn(p)) for p in pl)/len(pl)
                      for name, fn in [('risk', entropic), ('es95', cvar)]}
        result['batches'][seed] = row
    Path('results/jump_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
