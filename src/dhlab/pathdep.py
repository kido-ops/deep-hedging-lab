"""Path-dependent claims: where memory is not optional.

Two claims on the 30-day contract, both struck at 100 with daily fixings:

* ``asian`` - an arithmetic-average call, (mean(S_1..S_30) - K)^+. What the dealer owes
  depends on every fixing so far, not on today's price alone.
* ``uoc``   - an up-and-out call, (S_T - K)^+ unless any daily close reaches 110. Its delta
  turns sharply negative near the barrier and drops to zero once it is hit.

A hedger that sees only today's price and time cannot know the running average or whether
the barrier was hit: the market is Markov but the claim is not. Four networks, same budget:

* ``told``   - a band around the analytic delta, with the path state (fraction fixed and the
               expected average; or the distance to the barrier and whether it is still alive)
               as extra inputs: the information is handed to it.
* ``state``  - the same path state, but a band around the plain call delta with a movable centre:
               ``markov`` plus the information and nothing else, so it prices the information alone.
* ``markov`` - no path state: a band around the plain call delta with a movable centre.
* ``gru``    - no path state either, but a GRU reads every daily return and can rebuild it.

The analytic references (r = 0):

* Asian: the future fixings' sum is moment-matched to a lognormal (Levy 1992), with the
  fixings already made moving the strike; exact when that strike is already covered.
* Up-and-out: the method of images for zero rates,
      V(S) = g(S) - (S/H) g(H^2/S),   g(S) = C(S,K) - C(S,H) - (H-K) N(d2(S,H)),
  with the barrier shifted up by exp(0.5826 vol sqrt(dt)) for daily monitoring
  (Broadie, Glasserman and Kou 1997).

Deltas and gammas are taken by automatic differentiation of these prices.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from pfhedge.nn import MultiLayerPerceptron
from pfhedge.nn.functional import clamp, ww_width
from torch import Tensor, nn

from .hedgers import CALL, Hedger, nn_features, product_delta
from .markets import DT, MATURITY, STRIKE

BARRIER = 110.0
BGK = 0.5826  # -zeta(1/2) / sqrt(2 pi)
PATH_SHIFT = 2.0  # largest move of the band centre away from the plain call delta, in shares
_N = torch.distributions.Normal(0.0, 1.0)


@dataclass(frozen=True)
class PathProduct:
    name: str
    kind: str  # "asian" or "uoc"
    strike: float = STRIKE
    barrier: float = BARRIER
    legs: tuple = field(default=((STRIKE, 1.0),))  # the plain call the untold networks centre on

    def payoff(self, spot: Tensor) -> Tensor:
        fix = spot[:, 1:]
        if self.kind == "asian":
            return (fix.mean(1) - self.strike).clamp(min=0.0)
        alive = (fix.amax(1) < self.barrier).to(spot.dtype)
        return alive * (spot[:, -1] - self.strike).clamp(min=0.0)


ASIAN = PathProduct("asian", "asian")
UOC = PathProduct("uoc", "uoc")
PATH_PRODUCTS = {p.name: p for p in (ASIAN, UOC)}


@dataclass
class PathState:
    """What has happened by date t (fixings 1..t; date 0 has none)."""

    spot: Tensor  # S_t
    fix_sum: Tensor  # sum of fixings 1..t
    alive: Tensor  # no fixing 1..t at or above the barrier (bool)
    t: int
    n: int  # number of fixings (= hedging dates)
    dt: float
    _ref: dict = field(default_factory=dict)


# ---------------------------------------------------------------- analytic prices (r = 0)
def _call(s: Tensor, k, tau: Tensor, vol: Tensor) -> Tensor:
    sd = vol * tau.sqrt()
    d1 = (torch.log(s / k) + 0.5 * sd**2) / sd
    return s * _N.cdf(d1) - k * _N.cdf(d1 - sd)


def _digital(s: Tensor, k, tau: Tensor, vol: Tensor) -> Tensor:
    sd = vol * tau.sqrt()
    return _N.cdf((torch.log(s / k) - 0.5 * sd**2) / sd)


def asian_price(s: Tensor, fix_sum: Tensor, t: int, n: int, vol: Tensor, dt: float, k: float = STRIKE) -> Tensor:
    m = n - t  # fixings still to come, at dt, 2dt, ..., m dt from now
    j = torch.arange(1, m + 1, dtype=s.dtype)
    m2 = ((2 * (m - j) + 1) * torch.exp(vol.unsqueeze(-1) ** 2 * dt * j)).sum(-1)  # E[S_F^2] / S^2
    f = m * s  # E[S_F]
    var = torch.log(m2 / m**2).clamp(min=1e-12)
    kstar = n * k - fix_sum
    covered = kstar <= 1e-9
    ks = torch.where(covered, torch.ones_like(kstar), kstar)
    d1 = (torch.log(f / ks) + 0.5 * var) / var.sqrt()
    black = f * _N.cdf(d1) - ks * _N.cdf(d1 - var.sqrt())
    return torch.where(covered, (fix_sum + f) / n - k, black / n)


def uoc_price(s: Tensor, alive: Tensor, tau: Tensor, vol: Tensor, dt: float, k: float = STRIKE, h: float = BARRIER,
              continuity: bool = True) -> Tensor:
    hh = h * torch.exp(BGK * vol * math.sqrt(dt)) if continuity else torch.full_like(s, h)

    def g(x):
        return _call(x, k, tau, vol) - _call(x, hh, tau, vol) - (hh - k) * _digital(x, hh, tau, vol)

    s_ = torch.where(alive, s, torch.full_like(s, k))  # keep dead paths finite
    v = g(s_) - (s_ / hh) * g(hh**2 / s_)
    return torch.where(alive, v, torch.zeros_like(v))


def reference(product: PathProduct, st: PathState, vol: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(price, delta, gamma) of the claim given the path so far, cached on the state."""
    if "pdg" in st._ref:
        return st._ref["pdg"]
    tau = torch.full_like(st.spot, (st.n - st.t) * st.dt)
    with torch.enable_grad():
        s = st.spot.detach().double().requires_grad_(True)
        v, tau_, fs = vol.detach().double(), tau.double(), st.fix_sum.double()
        if product.kind == "asian":
            p = asian_price(s, fs, st.t, st.n, v, st.dt, product.strike)
        else:
            p = uoc_price(s, st.alive, tau_, v, st.dt, product.strike, product.barrier)
        (d,) = torch.autograd.grad(p.sum(), s, create_graph=True)
        (gm,) = torch.autograd.grad(d.sum(), s)
    out = tuple(x.detach().to(st.spot.dtype) for x in (p, d, gm))
    st._ref["pdg"] = out
    return out


def state_features(product: PathProduct, st: PathState, vol: Tensor) -> Tensor:
    """The path state handed to the ``told`` network."""
    if product.kind == "asian":
        expected_avg = (st.fix_sum + (st.n - st.t) * st.spot) / st.n
        return torch.stack([torch.full_like(st.spot, st.t / st.n),
                            (expected_avg / product.strike - 1) / (vol * math.sqrt(MATURITY))], -1)
    tau = (st.n - st.t) * st.dt
    dist = (torch.log(product.barrier / st.spot) / (vol * math.sqrt(tau))).clamp(0.0, 8.0)
    alive = st.alive.to(st.spot.dtype)
    return torch.stack([alive, alive * dist], -1)


# ---------------------------------------------------------------- hedgers
class PathHedger(Hedger):
    """A hedger for a path-dependent claim: ``step_path`` also receives the path state."""

    def step_path(self, lm, tau, vol, cost, prev, st: PathState) -> Tensor:
        raise NotImplementedError


class PathDelta(PathHedger):
    name = "delta"

    def __init__(self, product: PathProduct) -> None:
        super().__init__()
        self.claim = product

    def step_path(self, lm, tau, vol, cost, prev, st):
        return reference(self.claim, st, vol)[1]


class PathWW(PathHedger):
    """Whalley-Wilmott band around the analytic delta, width from the analytic gamma."""

    name = "ww"

    def __init__(self, product: PathProduct, scale: float = 1.0) -> None:
        super().__init__()
        self.claim, self.scale = product, scale

    def step_path(self, lm, tau, vol, cost, prev, st):
        _, d, gm = reference(self.claim, st, vol)
        w = self.scale * ww_width(gm, st.spot, cost)
        return clamp(prev, d - w, d + w)


def _init_last(mlp: nn.Module, shift: bool) -> None:
    with torch.no_grad():
        last = [m for m in mlp.modules() if isinstance(m, nn.Linear)][-1]
        last.weight.mul_(0.1)
        last.bias.fill_(-3.0)
        if shift:
            last.bias[2] = 0.0


class PathBand(PathHedger):
    """``told=True``: band around the analytic delta, with the path state as extra inputs.
    ``told=False``: band around the plain call delta with a movable centre; the path state is an
    input only if ``state=True``."""

    def __init__(self, product: PathProduct, told: bool, state: bool = False, n_layers: int = 3, n_units: int = 32) -> None:
        super().__init__()
        self.claim, self.told, self.sees = product, told, told or state
        self.name = "told" if told else "state" if state else "markov"
        self.mlp = MultiLayerPerceptron(4 + 2 * self.sees, 2 + (not told), n_layers=n_layers, n_units=n_units)
        _init_last(self.mlp, shift=not told)

    def band(self, lm, tau, vol, cost, st):
        x = nn_features(lm, tau, vol, cost)
        if self.sees:
            x = torch.cat([x, state_features(self.claim, st, vol)], -1)
        out = self.mlp(x)
        if self.told:
            centre = reference(self.claim, st, vol)[1]
        else:
            centre = product_delta(CALL, lm, tau, vol) + PATH_SHIFT * torch.tanh(out[..., 2])
        return centre - F.softplus(out[..., 0]), centre + F.softplus(out[..., 1])

    def step_path(self, lm, tau, vol, cost, prev, st):
        lo, hi = self.band(lm, tau, vol, cost, st)
        return clamp(prev, lo, hi)


class PathGRU(PathHedger):
    """No path state, but a GRU reads every daily return: it can rebuild the running average,
    or remember that the barrier was hit, on its own."""

    name = "gru"

    def __init__(self, product: PathProduct, hidden: int = 16, n_layers: int = 3, n_units: int = 32) -> None:
        super().__init__()
        self.claim = product
        self.cell = nn.GRUCell(5, hidden)
        self.head = MultiLayerPerceptron(4 + hidden, 3, n_layers=n_layers, n_units=n_units)
        _init_last(self.head, shift=True)
        self.h = self.last_lm = None
        self.dt = DT

    def reset(self, n: int, dtype=torch.float32, dt: float = DT) -> None:
        self.h = torch.zeros(n, self.cell.hidden_size, dtype=dtype)
        self.last_lm, self.dt = None, dt

    def step_path(self, lm, tau, vol, cost, prev, st):
        if self.h is None or self.h.size(0) != lm.size(0):
            self.reset(lm.size(0), lm.dtype)
        ret = torch.zeros_like(lm) if self.last_lm is None else lm - self.last_lm
        self.last_lm = lm
        x = nn_features(lm, tau, vol, cost)
        self.h = self.cell(torch.cat([(ret / (vol * math.sqrt(self.dt))).clamp(-8, 8).unsqueeze(-1), x], -1), self.h)
        out = self.head(torch.cat([x, self.h], -1))
        centre = product_delta(CALL, lm, tau, vol) + PATH_SHIFT * torch.tanh(out[..., 2])
        return clamp(prev, centre - F.softplus(out[..., 0]), centre + F.softplus(out[..., 1]))


def make_path_net(variant: str, product: str) -> PathHedger:
    p = PATH_PRODUCTS[product]
    if variant == "told":
        return PathBand(p, told=True)
    if variant == "state":
        return PathBand(p, told=False, state=True)
    if variant == "markov":
        return PathBand(p, told=False)
    if variant == "gru":
        return PathGRU(p)
    raise ValueError(f"variant {variant!r} is not defined for path-dependent claims")


def rollout_path(hedger: PathHedger, spot: Tensor, vol, cost, product: PathProduct, dt: float = DT) -> Tensor:
    """Positions (N, n_steps + 1), as dhlab.hedgers.rollout, with the path state tracked."""
    n, n_steps = spot.size(0), spot.size(1) - 1
    vol_t = torch.as_tensor(vol, dtype=spot.dtype).expand(n)
    cost_t = torch.as_tensor(cost, dtype=spot.dtype).expand(n)
    prev = torch.zeros(n, dtype=spot.dtype)
    if hasattr(hedger, "reset"):
        hedger.reset(n, spot.dtype, dt)
    fix_sum = torch.zeros(n, dtype=spot.dtype)
    alive = torch.ones(n, dtype=torch.bool)
    units = []
    for t in range(n_steps):
        s = spot[:, t]
        if t > 0:
            fix_sum = fix_sum + s
            alive = alive & (s < product.barrier)
        st = PathState(s, fix_sum, alive, t, n_steps, dt)
        lm = (s / STRIKE).log()
        tau = torch.full((n,), (n_steps - t) * dt, dtype=spot.dtype)
        prev = hedger.step_path(lm, tau, vol_t, cost_t, prev, st)
        units.append(prev)
    units.append(prev)
    return torch.stack(units, dim=1)
