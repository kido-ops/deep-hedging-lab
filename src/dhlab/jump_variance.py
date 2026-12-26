"""Discrete L2 projection under the project's martingale Merton simulator."""

import math

import torch

from .markets import DT, JUMP_MEAN, JUMP_STD, STRIKE, Market


def ratio(spot, steps, market, dt=DT):
    """Cov(payoff, next gross return) / (spot Var(next gross return)).

    Weighting by next gross return exponentially tilts only the first increment.
    Conditional on jump counts, both terminal laws are lognormal.
    """
    if market.model != "merton" or steps < 1:
        raise ValueError("positive remaining Merton steps required")
    s = spot.double()
    lam = market.jump_rate
    v = market.merton_sigma**2
    j = JUMP_STD**2
    a = math.exp(JUMP_MEAN + j / 2)
    drift = (-v / 2 - lam * (a - 1)) * steps * dt
    variance = math.expm1(dt * (v + lam * (math.exp(2 * JUMP_MEAN + 2 * j) - 2 * a + 1)))
    lm = (s / STRIKE).log()

    def call(mu, var):
        d = (lm + mu) / math.sqrt(var)
        return s * math.exp(mu + var / 2) * torch.special.ndtr(d + math.sqrt(var)) - STRIKE * torch.special.ndtr(d)

    def poisson(n, x):
        return math.exp(-x) * x**n / math.factorial(n)

    diff = torch.zeros_like(s)
    for n in range(19):
        mu = drift + n * JUMP_MEAN
        var = v * steps * dt + n * j
        diff -= poisson(n, lam * steps * dt) * call(mu, var)
        for k in range(min(n, 9) + 1):
            prob = poisson(k, lam * a * dt) * poisson(n - k, lam * (steps - 1) * dt)
            if prob > 1e-19:
                diff += prob * call(mu + v * dt + k * j, var)
    return diff / (s * variance)


def targets(spot, market=None):
    market = market or Market("merton")
    # Independent of evaluation paths. 1 cent spacing near strike.
    grid = torch.linspace(20, 220, 20001, dtype=torch.float64)
    cols = []
    for i in range(spot.size(1) - 1):
        steps = spot.size(1) - 1 - i
        x = spot[:, i].double()
        y = ratio(grid, steps, market)
        f = (x - 20) * 100
        ix = f.long().clamp(0, len(grid) - 2)
        h = y[ix] + (f - ix) * (y[ix + 1] - y[ix])
        outside = (x < 20) | (x > 220)
        if outside.any():
            h[outside] = ratio(x[outside], steps, market)
        cols.append(h.to(spot.dtype))
    return torch.stack(cols, 1)
