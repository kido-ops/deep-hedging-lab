"""Hedging strategies and the path-wise rollout that applies them.

All hedgers share one interface: given the current state of a path
(log-moneyness, time to maturity, the hedger's *belief* about volatility,
the proportional cost rate and the previous position) they return the new
number of shares to hold. Nothing in the state reveals the latent Heston
variance or the jump process: every hedger sees only the spot and a quoted vol.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from pfhedge.nn import MultiLayerPerceptron
from pfhedge.nn.functional import bs_european_delta, bs_european_gamma, clamp, ww_width
from torch import Tensor, nn

from .markets import DT, MATURITY, N_STEPS, STRIKE

COST_SCALE = 0.003  # upper end of the cost range used in training (30 bps)


class Hedger(nn.Module):
    name = "hedger"

    def step(self, log_moneyness: Tensor, tau: Tensor, vol: Tensor, cost: Tensor, prev: Tensor) -> Tensor:
        raise NotImplementedError


class NoHedge(Hedger):
    name = "naked"

    def step(self, log_moneyness, tau, vol, cost, prev):
        return torch.zeros_like(prev)


class BSDelta(Hedger):
    """Rebalance to the Black-Scholes delta every period, ignoring costs."""

    name = "delta"

    def step(self, log_moneyness, tau, vol, cost, prev):
        return bs_european_delta(log_moneyness, tau, vol)


class WhalleyWilmott(Hedger):
    """Whalley-Wilmott asymptotic no-transaction band around the BS delta."""

    name = "ww"

    def __init__(self, a: float = 1.0, scale: float = 1.0) -> None:
        super().__init__()
        self.a = a
        self.scale = scale  # multiplier on the band half-width (1 = textbook WW)

    def step(self, log_moneyness, tau, vol, cost, prev):
        delta = bs_european_delta(log_moneyness, tau, vol)
        spot = STRIKE * log_moneyness.exp()
        gamma = bs_european_gamma(log_moneyness, tau, vol, strike=STRIKE)
        width = self.scale * ww_width(gamma, spot, cost, a=self.a)
        return clamp(prev, delta - width, delta + width)


def leland_vol(vol: Tensor, cost: Tensor, dt: float = DT) -> Tensor:
    """Leland (1985) adjusted volatility for the option writer:
    sigma_L^2 = sigma^2 (1 + sqrt(2/pi) k / (sigma sqrt(dt))), k = 2c the round-trip cost."""
    return vol * (1.0 + math.sqrt(2.0 / math.pi) * 2.0 * cost / (vol * math.sqrt(dt))).sqrt()


class Leland(Hedger):
    """Delta hedge every period at Leland's cost-adjusted volatility."""

    name = "leland"

    def step(self, log_moneyness, tau, vol, cost, prev):
        return bs_european_delta(log_moneyness, tau, leland_vol(vol, cost))


def nn_features(log_moneyness: Tensor, tau: Tensor, vol: Tensor, cost: Tensor) -> Tensor:
    """Normalised inputs to the band network (mirrored exactly in site/js/engine.js)."""
    return torch.stack(
        [
            log_moneyness / (vol * tau.sqrt()),
            (tau / MATURITY).sqrt(),
            vol / 0.2 - 1.0,
            (cost / COST_SCALE).clamp(min=0.0).sqrt(),
        ],
        dim=-1,
    )


class BandNet(Hedger):
    """No-transaction band network (Imaki et al. 2021) conditioned on cost and vol.

    An MLP outputs the lower/upper distances of a band around the BS delta;
    the position only moves when it leaves the band. One network serves the
    whole (cost, vol) grid, which lets the website query it continuously.
    """

    name = "nn"

    def __init__(self, n_layers: int = 3, n_units: int = 32) -> None:
        super().__init__()
        self.mlp = MultiLayerPerceptron(4, 2, n_layers=n_layers, n_units=n_units)
        with torch.no_grad():  # start close to delta hedging: narrow initial band
            last = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
            last.weight.mul_(0.1)
            last.bias.fill_(-3.0)

    def band(self, log_moneyness, tau, vol, cost):
        delta = bs_european_delta(log_moneyness, tau, vol)
        out = self.mlp(nn_features(log_moneyness, tau, vol, cost))
        lower = delta - F.softplus(out[..., 0])
        upper = delta + F.softplus(out[..., 1])
        return lower, upper

    def step(self, log_moneyness, tau, vol, cost, prev):
        lower, upper = self.band(log_moneyness, tau, vol, cost)
        return clamp(prev, lower, upper)


def rollout(hedger: Hedger, spot: Tensor, vol: float | Tensor, cost: float | Tensor) -> Tensor:
    """Positions held over each period, shape (N, N_STEPS + 1).

    unit[:, t] is the number of shares held from t to t+1, decided at t with
    spot[:, t]. The final column repeats the last position (no trade at maturity,
    matching pfhedge's ``deduct_final_cost=False``).
    """
    n = spot.size(0)
    vol_t = torch.as_tensor(vol, dtype=spot.dtype).expand(n)
    cost_t = torch.as_tensor(cost, dtype=spot.dtype).expand(n)
    prev = torch.zeros(n, dtype=spot.dtype)
    units = []
    for t in range(N_STEPS):
        lm = (spot[:, t] / STRIKE).log()
        tau = torch.full((n,), (N_STEPS - t) * DT, dtype=spot.dtype)
        prev = hedger.step(lm, tau, vol_t, cost_t, prev)
        units.append(prev)
    units.append(prev)
    return torch.stack(units, dim=1)


def hedger_by_name(name: str) -> Hedger:
    return {"naked": NoHedge, "delta": BSDelta, "ww": WhalleyWilmott, "leland": Leland}[name]()


assert math.isclose(MATURITY, N_STEPS * DT)
