"""A finite-grid hedge benchmark under Black-Scholes dynamics with proportional costs.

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


# ---------------------------------------------------------------- Heston: the optimum with the variance observed
# The same recursion with the variance as a second state variable. The hedger observes v_t (as the
# Kallsen-Muhle-Karbe band does), so this is the best any hedger can do, including one that sees v.
# One day of the variance and the log-price is an Euler step with full truncation, its two
# Gaussians integrated by a tensor Gauss-Hermite rule; J is interpolated bilinearly in
# (log-moneyness, sqrt variance). Indifference price J(0, 0, v0, 0) / a.
HX_HALF = 0.6
HNX = 601
HSV = (0.02, 0.62)  # grid in sqrt(v): 0.2 (v0 = 0.04) is a node
HNV = 41
HNY = 241
H_GH = 8


@dataclass
class HestonSolution:
    price: float
    x: np.ndarray  # (NX,)
    sv: np.ndarray  # (NV,) sqrt-variance grid
    lower: np.ndarray  # (n_steps, NX, NV)
    upper: np.ndarray
    cost: float


def solve_heston(cost: float, vol: float = 0.2, kappa: float | None = None, xi: float | None = None, rho: float | None = None,
                 n_steps: int = N_STEPS, dt: float = DT, a: float = RISK_AVERSION,
                 nx: int = HNX, nv: int = HNV, ny: int = HNY, n_gh: int = H_GH) -> HestonSolution:
    from .markets import HESTON_KAPPA, HESTON_RHO, HESTON_XI
    kappa = HESTON_KAPPA if kappa is None else kappa
    xi = HESTON_XI if xi is None else xi
    rho = HESTON_RHO if rho is None else rho
    theta = vol**2
    f64 = torch.float64
    x = torch.linspace(-HX_HALF, HX_HALF, nx, dtype=f64)
    sv = torch.linspace(*HSV, nv, dtype=f64)
    v = sv.square()
    y = torch.linspace(*Y_RANGE, ny, dtype=f64)
    s = STRIKE * x.exp()
    dx, dsv = (x[1] - x[0]).item(), (sv[1] - sv[0]).item()
    z, w = np.polynomial.hermite_e.hermegauss(n_gh)
    logw = torch.tensor(np.log(w / w.sum()), dtype=f64)
    zt = torch.tensor(z, dtype=f64)
    J = (a * (s - STRIKE).clamp(min=0.0))[:, None, None].expand(nx, nv, ny).clone()
    lowers, uppers = [], []
    sq = math.sqrt(dt)
    for _ in range(n_steps):
        G = torch.full((nx, nv, ny), -math.inf, dtype=f64)
        for i in range(n_gh):  # variance shock
            vn = (v + kappa * (theta - v) * dt + xi * v.sqrt() * sq * zt[i]).clamp(min=0.0)
            pv = ((vn.sqrt() - HSV[0]) / dsv).clamp(0, nv - 1 - 1e-9)
            iv0 = pv.long()
            fv = (pv - iv0)[None, :, None]
            for j in range(n_gh):  # independent part of the price shock
                ret = -0.5 * v * dt + v.sqrt() * sq * (rho * zt[i] + math.sqrt(1 - rho**2) * zt[j])  # (NV,)
                xn = x[:, None] + ret[None, :]  # (NX, NV)
                px = ((xn - x[0]) / dx).clamp(0, nx - 1 - 1e-9)
                ix0 = px.long()
                fx = (px - ix0)[..., None]
                ivb = iv0[None, :].expand(nx, nv)
                Jn = ((1 - fx) * ((1 - fv) * J[ix0, ivb] + fv * J[ix0, ivb + 1])
                      + fx * ((1 - fv) * J[ix0 + 1, ivb] + fv * J[ix0 + 1, ivb + 1]))
                gain = (s[:, None] * (ret[None, :].exp() - 1.0))[..., None] * y
                G = torch.logaddexp(G, logw[i] + logw[j] - a * gain + Jn)
        acs = (a * cost * s)[:, None, None]
        below = acs * y + torch.cummin(G - acs * y, dim=2).values
        above = -acs * y + torch.cummin((G + acs * y).flip(2), dim=2).values.flip(2)
        J = torch.minimum(below, above)
        g2 = G.reshape(nx * nv, ny).numpy()
        ac2 = acs.expand(nx, nv, 1).reshape(nx * nv, 1).numpy()
        yn = y.numpy()
        lowers.append(_argmin_refined(g2 + ac2 * yn, yn).reshape(nx, nv))
        uppers.append(_argmin_refined(g2 - ac2 * yn, yn).reshape(nx, nv))
    # J(0, x = 0, sqrt v = vol, y = 0): linear interpolation along x, then sqrt v, then y
    xs, svs = x.numpy(), sv.numpy()
    ix = int(np.searchsorted(xs, 0.0)) - 1
    fx = (0.0 - xs[ix]) / (xs[ix + 1] - xs[ix])
    plane = (1 - fx) * J[ix].numpy() + fx * J[ix + 1].numpy()  # (NV, NY)
    iv = int(np.searchsorted(svs, vol)) - 1
    fv = (vol - svs[iv]) / (svs[iv + 1] - svs[iv])
    line = (1 - fv) * plane[iv] + fv * plane[iv + 1]  # (NY,)
    price = float(np.interp(0.0, yn, line)) / a
    return HestonSolution(price, xs, svs, np.array(lowers[::-1]), np.array(uppers[::-1]), cost)


class OptimalBandHeston(Hedger):
    """Plays the solved Heston optimum; observes the variance (rollout passes sqrt(v_t) as ``vol``)."""

    name = "optimal"
    observes_var = True

    def __init__(self, sol: HestonSolution) -> None:
        super().__init__()
        self.sol = sol
        self.register_buffer("x", torch.tensor(sol.x, dtype=torch.float32))
        self.register_buffer("sv", torch.tensor(sol.sv, dtype=torch.float32))
        self.register_buffer("lo", torch.tensor(sol.lower, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(sol.upper, dtype=torch.float32))

    def _interp(self, table: Tensor, lm: Tensor, sv: Tensor, t: int) -> Tensor:
        px = ((lm - self.x[0]) / (self.x[1] - self.x[0])).clamp(0, len(self.x) - 1 - 1e-6)
        pv = ((sv - self.sv[0]) / (self.sv[1] - self.sv[0])).clamp(0, len(self.sv) - 1 - 1e-6)
        ix, iv = px.long(), pv.long()
        fx, fv = px - ix, pv - iv
        tb = table[t]
        return ((1 - fx) * ((1 - fv) * tb[ix, iv] + fv * tb[ix, iv + 1])
                + fx * ((1 - fv) * tb[ix + 1, iv] + fv * tb[ix + 1, iv + 1]))

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        t = int(round(N_STEPS - tau[0].item() / DT))
        return clamp(prev, self._interp(self.lo, log_moneyness, vol, t), self._interp(self.hi, log_moneyness, vol, t))
