"""The exact optimal hedge under Black-Scholes dynamics with proportional costs.

For a dealer with exponential utility (risk aversion a) the indifference price of the
short call is rho(PL*) = (1/a) log E[exp(-a PL*)] under the best possible strategy,
which is the problem of Hodges and Neuberger (1989), solved numerically on a grid as in
Clewlow and Hodges (1997). Exponential utility makes the value function separate from
wealth, so with x = log(S/K) and y the shares held before trading at date t,

    J(T, x, y) = a (S_T - K)^+                       (log of E[exp(-a PL)] from date T on)
    G(t, x, y') = log E[ exp(-a y' (S_{t+1} - S_t) + J(t+1, x_{t+1}, y')) ]
    J(t, x, y)  = min_{y'} G(t, x, y') + a c S_t |y' - y|

with the same conventions as the rest of the study: one trade per date, costs c S |dy|
on every trade including the first, no trade at maturity, GBM with zero drift. The price
is J(0, 0, 0) / a.

The expectation uses Gauss-Hermite quadrature over the lognormal step and linear
interpolation in x. The minimisation over y' is exact over the grid (two running
minima), and the optimal policy is the no-trade band

    lower(t, x) = argmin_{y'} G + a c S y',   upper(t, x) = argmin_{y'} G - a c S y':

buy up to ``lower`` below it, sell down to ``upper`` above it, otherwise hold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .hedgers import Hedger
from .markets import DT, N_STEPS, STRIKE
from .metrics import RISK_AVERSION
from pfhedge.nn.functional import clamp

X_HALF = 0.6  # log-moneyness grid covers +-0.6 (about 8.7 sd of a 30-day, 20% vol move)
NX = 601
Y_RANGE = (-0.1, 1.1)
NY = 481
N_GH = 16


@dataclass
class Solution:
    price: float  # exact optimal indifference price on the grid
    x: np.ndarray  # log-moneyness grid, (NX,)
    lower: np.ndarray  # optimal band, (n_steps, NX)
    upper: np.ndarray
    cost: float
    vol: float


def _argmin_refined(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise argmin of f over the y grid, refined by a parabola through the three nearest points."""
    i = f.argmin(axis=1).clip(1, f.shape[1] - 2)
    r = np.arange(f.shape[0])
    f0, f1, f2 = f[r, i - 1], f[r, i], f[r, i + 1]
    den = f0 - 2 * f1 + f2
    off = np.where(den > 1e-14, 0.5 * (f0 - f2) / np.where(den > 1e-14, den, 1.0), 0.0).clip(-1, 1)
    return y[i] + off * (y[1] - y[0])


def solve(cost: float, vol: float = 0.2, n_steps: int = N_STEPS, dt: float = DT, a: float = RISK_AVERSION) -> Solution:
    x = np.linspace(-X_HALF, X_HALF, NX)
    y = np.linspace(*Y_RANGE, NY)
    s = STRIKE * np.exp(x)
    dx = x[1] - x[0]
    z, w = np.polynomial.hermite_e.hermegauss(N_GH)  # nodes and weights for the standard normal
    logw = np.log(w / w.sum())
    step = -0.5 * vol**2 * dt + vol * math.sqrt(dt) * z  # log-return at each node
    J = a * np.maximum(s - STRIKE, 0.0)[:, None] * np.ones((1, NY))  # J(T, x, y), (NX, NY)
    lowers, uppers = [], []
    for _ in range(n_steps):
        # G(x, y') = logsumexp_k [log w_k - a y' S (e^{step_k} - 1) + J(x + step_k, y')]
        terms = []
        for k in range(N_GH):
            xn = x + step[k]
            pos = ((xn - x[0]) / dx).clip(0, NX - 1 - 1e-9)
            i0 = pos.astype(int)
            fr = (pos - i0)[:, None]
            Jn = (1 - fr) * J[i0] + fr * J[i0 + 1]
            gain = (s * (math.exp(step[k]) - 1.0))[:, None] * y[None, :]
            terms.append(logw[k] - a * gain + Jn)
        T = np.stack(terms)
        mx = T.max(axis=0)
        G = mx + np.log(np.exp(T - mx).sum(axis=0))
        acs = (a * cost * s)[:, None]
        # J(x, y) = min_{y'} G(x, y') + acs |y' - y|, exactly over the grid:
        #   y' <= y:  acs y + cummin_{y' <= y}(G - acs y')
        #   y' >= y: -acs y + reverse cummin_{y' >= y}(G + acs y')
        below = acs * y + np.minimum.accumulate(G - acs * y, axis=1)
        above = -acs * y + np.minimum.accumulate((G + acs * y)[:, ::-1], axis=1)[:, ::-1]
        J = np.minimum(below, above)
        lowers.append(_argmin_refined(G + acs * y, y))
        uppers.append(_argmin_refined(G - acs * y, y))
    j0 = np.array([np.interp(0.0, x, J[:, iy]) for iy in range(NY)])  # J(0, x=0, .)
    price = float(np.interp(0.0, y, j0)) / a
    return Solution(price, x, np.array(lowers[::-1]), np.array(uppers[::-1]), cost, vol)


class OptimalBand(Hedger):
    """Plays the solved optimal band on simulated paths (linear interpolation in log-moneyness).
    Valid only for the market and vol it was solved for: GBM at ``sol.vol``, on the solver's dates."""

    name = "optimal"

    def __init__(self, sol: Solution) -> None:
        super().__init__()
        self.sol = sol
        self.register_buffer("x", torch.tensor(sol.x, dtype=torch.float32))
        self.register_buffer("lo", torch.tensor(sol.lower, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(sol.upper, dtype=torch.float32))
        self.t = 0

    def _interp(self, table: Tensor, lm: Tensor, t: int) -> Tensor:
        dx = self.x[1] - self.x[0]
        pos = ((lm - self.x[0]) / dx).clamp(0, len(self.x) - 1 - 1e-6)
        i0 = pos.long()
        fr = pos - i0
        row = table[t]
        return (1 - fr) * row[i0] + fr * row[i0 + 1]

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        t = int(round(N_STEPS - tau[0].item() / DT))
        return clamp(prev, self._interp(self.lo, log_moneyness, t), self._interp(self.hi, log_moneyness, t))
