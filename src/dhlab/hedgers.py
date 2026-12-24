"""Hedging strategies and the path-wise rollout that applies them.

All hedgers share one interface: given the current state of a path
(log-moneyness against the 100 strike, time to maturity, the hedger's *belief*
about volatility, the proportional cost rate, the previous position and a
running realised-vol estimate) they return the new number of shares to hold.
Nothing in the state reveals the latent Heston variance or the jump process:
every hedger sees only the spot path and a quoted vol.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from pfhedge.nn import MultiLayerPerceptron
from pfhedge.nn.functional import bs_european_delta, bs_european_gamma, clamp, ww_width
from torch import Tensor, nn

from .markets import CALL, DT, MATURITY, N_STEPS, STRIKE, Product

COST_SCALE = 0.003  # upper end of the cost range used in training (30 bps)
RV_LAMBDA = 0.9  # EWMA weight of the running realised variance (half-life ~6.6 days)
RV_CLIP = 1.5  # |log(rv / quoted vol)| is clipped to this in the network input
RULE_EXP_MAX = 2.0  # cap on the exponent of the closed-form rules' band edges
SHIFT_MAX = 0.5  # largest shift of the band centre away from the BS delta, in shares


def product_delta(product: Product, lm: Tensor, tau: Tensor, vol: Tensor) -> Tensor:
    """BS delta of the claim; ``lm`` is log(S / 100) and each leg is re-centred on its strike."""
    return sum(w * bs_european_delta(lm + math.log(STRIKE / k), tau, vol) for k, w in product.legs)


def product_gamma(product: Product, lm: Tensor, tau: Tensor, vol: Tensor) -> Tensor:
    return sum(w * bs_european_gamma(lm + math.log(STRIKE / k), tau, vol, strike=k) for k, w in product.legs)


class Hedger(nn.Module):
    name = "hedger"

    def __init__(self, product: Product = CALL) -> None:
        super().__init__()
        self.product = product

    def step(self, log_moneyness: Tensor, tau: Tensor, vol: Tensor, cost: Tensor, prev: Tensor, rv: Tensor | None = None) -> Tensor:
        raise NotImplementedError


class NoHedge(Hedger):
    name = "naked"

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        return torch.zeros_like(prev)


class BSDelta(Hedger):
    """Rebalance to the Black-Scholes delta every period, ignoring costs."""

    name = "delta"

    def __init__(self, product: Product = CALL, use_rv: bool = False) -> None:
        super().__init__(product)
        self.use_rv = use_rv

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        if self.use_rv and rv is not None:
            vol = rv.clamp(min=0.02)
        return product_delta(self.product, log_moneyness, tau, vol)


class WhalleyWilmott(Hedger):
    """Whalley-Wilmott asymptotic no-transaction band around the BS delta.

    ``use_rv`` evaluates delta and gamma at the path's running realised vol instead
    of the quote: the classical hedger given the same extra information as the
    realised-vol network, so that network's edge can be split into information
    and learning.
    """

    name = "ww"

    def __init__(self, a: float = 1.0, scale: float = 1.0, product: Product = CALL, use_rv: bool = False) -> None:
        super().__init__(product)
        self.a = a
        self.scale = scale  # multiplier on the band half-width (1 = textbook WW)
        self.use_rv = use_rv

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        if self.use_rv and rv is not None:
            vol = rv.clamp(min=0.02)
        delta = product_delta(self.product, log_moneyness, tau, vol)
        spot = STRIKE * log_moneyness.exp()
        gamma = product_gamma(self.product, log_moneyness, tau, vol)
        width = self.scale * ww_width(gamma, spot, cost, a=self.a)
        return clamp(prev, delta - width, delta + width)


def leland_vol(vol: Tensor, cost: Tensor, dt: float = DT) -> Tensor:
    """Leland (1985) adjusted volatility for the option writer:
    sigma_L^2 = sigma^2 (1 + sqrt(2/pi) k / (sigma sqrt(dt))), k = 2c the round-trip cost."""
    return vol * (1.0 + math.sqrt(2.0 / math.pi) * 2.0 * cost / (vol * math.sqrt(dt))).sqrt()


class Leland(Hedger):
    """Delta hedge every period at Leland's cost-adjusted volatility (convex payoffs only).
    ``dt`` is the rebalancing interval the adjustment is computed for."""

    name = "leland"

    def __init__(self, product: Product = CALL, dt: float = DT) -> None:
        super().__init__(product)
        self.dt = dt

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        return product_delta(self.product, log_moneyness, tau, leland_vol(vol, cost, self.dt))


class KMKBand(Hedger):
    """Small-cost no-trade band under Heston with the variance *observed*, after
    Kallsen and Muhle-Karbe (2015): a stronger classical benchmark than WW, which
    only sees a quoted vol. It knows the Heston parameters and sees v_t.

    The frictionless claim is valued with Black-Scholes at the expected average
    variance over the remaining life,
        vbar = theta + (v_t - theta) (1 - e^{-kappa tau}) / (kappa tau),
    the usual practitioner approximation to the Heston price.
    Centre: the minimum-variance hedge  phi = dC/dS + rho xi (dC/dv) / S.
    Half-width: the leading-order band of Kallsen and Muhle-Karbe,
        ( 3/(2a) * c S * (d<phi>/dt) / (d<S>/dt) )^(1/3),
    where with dphi = phi_S dS + phi_v dv under Heston
        (d<phi>/dt) / (d<S>/dt) = phi_S^2 + 2 rho xi phi_S phi_v / S + xi^2 phi_v^2 / S^2
    (derivatives by finite differences). With xi = 0 this is exactly Whalley-Wilmott.
    The rollout feeds sqrt(v_t) in place of the quote because ``observes_var`` is set.
    """

    name = "kmk"
    observes_var = True

    def __init__(self, theta: float, kappa: float, xi: float, rho: float, a: float = 1.0, product: Product = CALL) -> None:
        super().__init__(product)
        self.theta, self.kappa, self.xi, self.rho, self.a = theta, kappa, xi, rho, a

    def centre(self, lm: Tensor, tau: Tensor, v: Tensor) -> Tensor:
        w = (1 - torch.exp(-self.kappa * tau)) / (self.kappa * tau)
        vbar = (self.theta + (v - self.theta) * w).clamp(min=1e-6)
        vol = vbar.sqrt()
        spot = STRIKE * lm.exp()
        dc_dvbar = sum(
            wt * STRIKE * (lm + math.log(STRIKE / k)).exp() * (k / STRIKE)
            * torch.exp(-0.5 * ((lm + math.log(STRIKE / k) + 0.5 * vbar * tau) / (vol * tau.sqrt())).square())
            / math.sqrt(2 * math.pi) * tau.sqrt() / (2 * vol)
            for k, wt in self.product.legs
        )
        return product_delta(self.product, lm, tau, vol) + self.rho * self.xi * dc_dvbar * w / spot

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        v = vol.square()
        spot = STRIKE * log_moneyness.exp()
        phi = self.centre(log_moneyness, tau, v)
        hs, hv = 1e-3, 1e-4  # finite differences in log-spot and in variance
        phi_s = (self.centre(log_moneyness + hs, tau, v) - self.centre(log_moneyness - hs, tau, v)) / (2 * hs * spot)
        phi_v = (self.centre(log_moneyness, tau, v + hv) - self.centre(log_moneyness, tau, (v - hv).clamp(min=1e-6))) / (2 * hv)
        ratio = phi_s.square() + 2 * self.rho * self.xi * phi_s * phi_v / spot + (self.xi * phi_v / spot).square()
        width = (1.5 / self.a * cost * spot * ratio.clamp(min=0.0)).pow(1.0 / 3.0)
        return clamp(prev, phi - width, phi + width)


def nn_features(log_moneyness: Tensor, tau: Tensor, vol: Tensor, cost: Tensor, rv: Tensor | None = None) -> Tensor:
    """Normalised inputs to the band network (mirrored exactly in site/js/engine.js)."""
    feats = [
        log_moneyness / (vol * tau.sqrt()),
        (tau / MATURITY).sqrt(),
        vol / 0.2 - 1.0,
        (cost / COST_SCALE).clamp(min=0.0).sqrt(),
    ]
    if rv is not None:
        feats.append((rv / vol).log().clamp(-RV_CLIP, RV_CLIP))
    return torch.stack(feats, dim=-1)


class BandNet(Hedger):
    """No-transaction band network (Imaki et al. 2021) conditioned on cost and vol.

    An MLP outputs the lower/upper distances of a band around the BS delta;
    the position only moves when it leaves the band. One network serves the
    whole (cost, vol) grid, which lets the website query it continuously.

    Two optional extensions are used in the information study:

    * ``use_rv``: a fifth input, log(realised vol / quoted vol), where realised
      vol is an EWMA of the path's own squared log returns started at the quote.
    * ``shift``: a third output that moves the band centre away from the delta
      at the quoted vol (by at most SHIFT_MAX shares), so the network can act
      on what it infers instead of only widening the band.
    """

    name = "nn"

    def __init__(self, n_layers: int = 3, n_units: int = 32, use_rv: bool = False, shift: bool = False, product: Product = CALL) -> None:
        super().__init__(product)
        self.use_rv = use_rv
        self.shift = shift
        self.mlp = MultiLayerPerceptron(4 + use_rv, 2 + shift, n_layers=n_layers, n_units=n_units)
        with torch.no_grad():  # start close to delta hedging: narrow band, no shift
            last = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
            last.weight.mul_(0.1)
            last.bias.fill_(-3.0)
            if shift:
                last.bias[2] = 0.0

    def band(self, log_moneyness, tau, vol, cost, rv=None):
        delta = product_delta(self.product, log_moneyness, tau, vol)
        if self.use_rv and rv is None:
            rv = vol  # no history yet: realised vol equals the quote
        out = self.mlp(nn_features(log_moneyness, tau, vol, cost, rv if self.use_rv else None))
        centre = delta + SHIFT_MAX * torch.tanh(out[..., 2]) if self.shift else delta
        return centre - F.softplus(out[..., 0]), centre + F.softplus(out[..., 1])

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        lower, upper = self.band(log_moneyness, tau, vol, cost, rv)
        return clamp(prev, lower, upper)


class DistilledBand(Hedger):
    """A closed-form band fitted to a trained network (see dhlab.distill):

        upper = delta + exp(u0) * W^u1 * exp(u2 * z)
        lower = delta - exp(l0) * W^l1 * exp(l2 * z)

    with W the textbook Whalley-Wilmott half-width and z = log(S/K) / (vol sqrt(tau))
    the standardised moneyness. Six numbers per market model.
    """

    name = "distilled"

    def __init__(self, up: tuple[float, float, float], lo: tuple[float, float, float], product: Product = CALL) -> None:
        super().__init__(product)
        self.up, self.lo = tuple(up), tuple(lo)

    def band(self, log_moneyness, tau, vol, cost, rv=None):
        delta = product_delta(self.product, log_moneyness, tau, vol)
        spot = STRIKE * log_moneyness.exp()
        w = ww_width(product_gamma(self.product, log_moneyness, tau, vol), spot, cost).clamp(min=1e-12)
        z = log_moneyness / (vol * tau.sqrt())
        # the exponent is capped so a state far outside training (a crash path under rough vol) cannot
        # overflow: e^2 = 7.4 shares is wider than any position a call hedge can need
        up = (self.up[0] + self.up[1] * w.log() + self.up[2] * z).clamp(max=RULE_EXP_MAX).exp()
        lo = (self.lo[0] + self.lo[1] * w.log() + self.lo[2] * z).clamp(max=RULE_EXP_MAX).exp()
        zero = cost <= 0  # no cost, no band: the rule collapses to delta like the network
        return torch.where(zero, delta, delta - lo), torch.where(zero, delta, delta + up)

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        lower, upper = self.band(log_moneyness, tau, vol, cost)
        return clamp(prev, lower, upper)


class DeepHedgeNet(Hedger):
    """The plain deep-hedging policy (Buehler et al. 2019, as in pfhedge's examples):
    an MLP of the same size maps (features, previous position) straight to the new
    position, with no band structure. The architecture ablation for BandNet."""

    name = "dh"

    def __init__(self, n_layers: int = 3, n_units: int = 32, product: Product = CALL) -> None:
        super().__init__(product)
        self.mlp = MultiLayerPerceptron(5, 1, n_layers=n_layers, n_units=n_units)
        with torch.no_grad():  # start from a constant half-share hedge
            last = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
            last.weight.mul_(0.1)
            last.bias.fill_(0.5)

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        x = torch.cat([nn_features(log_moneyness, tau, vol, cost), prev.unsqueeze(-1)], dim=-1)
        return self.mlp(x).squeeze(-1)


class GRUBand(Hedger):
    """A no-transaction band network with memory. A GRU cell reads, every date, the latest
    log return (in units of the quoted vol) and the usual four inputs, and the band edges are
    read off its hidden state together with those inputs. Unlike BandNet, which sees only the
    current state (plus an EWMA of realised vol in the +RV variant), it can learn its own
    summary of the whole path: the information a non-Markovian market such as rough Bergomi
    hides in the past. The rollout calls ``reset`` before the first date."""

    name = "gru"

    def __init__(self, hidden: int = 16, n_layers: int = 3, n_units: int = 32, product: Product = CALL) -> None:
        super().__init__(product)
        self.cell = nn.GRUCell(5, hidden)
        self.head = MultiLayerPerceptron(4 + hidden, 2, n_layers=n_layers, n_units=n_units)
        with torch.no_grad():
            last = [m for m in self.head.modules() if isinstance(m, nn.Linear)][-1]
            last.weight.mul_(0.1)
            last.bias.fill_(-3.0)
        self.h = self.last_lm = None
        self.dt = DT

    def reset(self, n: int, dtype=torch.float32, dt: float = DT) -> None:
        self.h = torch.zeros(n, self.cell.hidden_size, dtype=dtype)
        self.last_lm, self.dt = None, dt

    def band(self, log_moneyness, tau, vol, cost, rv=None):
        if self.h is None or self.h.size(0) != log_moneyness.size(0):
            self.reset(log_moneyness.size(0), log_moneyness.dtype)
        ret = torch.zeros_like(log_moneyness) if self.last_lm is None else log_moneyness - self.last_lm
        self.last_lm = log_moneyness
        feats = nn_features(log_moneyness, tau, vol, cost)
        self.h = self.cell(torch.cat([(ret / (vol * math.sqrt(self.dt))).clamp(-8, 8).unsqueeze(-1), feats], -1), self.h)
        out = self.head(torch.cat([feats, self.h], -1))
        delta = product_delta(self.product, log_moneyness, tau, vol)
        return delta - F.softplus(out[..., 0]), delta + F.softplus(out[..., 1])

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        lower, upper = self.band(log_moneyness, tau, vol, cost)
        return clamp(prev, lower, upper)


class EnsembleBand(Hedger):
    """Several trained band networks played as one policy: the band edges are the average
    of the members' edges (members must be stateless BandNets)."""

    name = "ensemble"

    def __init__(self, members) -> None:
        super().__init__(members[0].product)
        self.members = nn.ModuleList(members)

    def band(self, log_moneyness, tau, vol, cost, rv=None):
        los, his = zip(*(m.band(log_moneyness, tau, vol, cost, rv) for m in self.members))
        return torch.stack(los).mean(0), torch.stack(his).mean(0)

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        lower, upper = self.band(log_moneyness, tau, vol, cost, rv)
        return clamp(prev, lower, upper)


class TwoBandNet(BandNet):
    """Band network for fixed and impact costs. With a fixed cost per trade the optimal rule
    (Korn 1998; Zakamouline 2006) has two bands: do nothing inside the outer band, and when
    the position leaves it trade back only to an *inner* band, not to its edge. Outputs:
    outer distances (softplus) and, per side, the fraction of that distance kept after a
    trade (sigmoid). In training the hard "outside the band" switch is relaxed to
    1 - exp(-distance / GATE) so the outer edges get a gradient; evaluation uses the hard rule."""

    name = "nn2"
    GATE = 0.01

    def __init__(self, n_layers: int = 3, n_units: int = 32, product: Product = CALL) -> None:
        super().__init__(n_layers, n_units, product=product)
        self.mlp = MultiLayerPerceptron(4, 4, n_layers=n_layers, n_units=n_units)
        with torch.no_grad():
            last = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
            last.weight.mul_(0.1)
            last.bias.copy_(torch.tensor([-3.0, -3.0, 0.0, 0.0]))

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        delta = product_delta(self.product, log_moneyness, tau, vol)
        out = self.mlp(nn_features(log_moneyness, tau, vol, cost))
        dlo, dhi = F.softplus(out[..., 0]), F.softplus(out[..., 1])
        lo, hi = delta - dlo, delta + dhi
        tlo, thi = delta - torch.sigmoid(out[..., 2]) * dlo, delta + torch.sigmoid(out[..., 3]) * dhi
        below, above = F.relu(lo - prev), F.relu(prev - hi)
        if self.training:
            gb, ga = 1 - torch.exp(-below / self.GATE), 1 - torch.exp(-above / self.GATE)
        else:
            gb, ga = (below > 0).to(prev.dtype), (above > 0).to(prev.dtype)
        return prev + gb * (tlo - prev) + ga * (thi - prev)


class DoubleBand(Hedger):
    """Classical two-band rule: Whalley-Wilmott width W times ``outer``; once outside, trade to
    delta -+ ``inner`` * outer * W. ``inner`` = 1 is plain (scaled) WW, 0 trades all the way to delta.
    Both numbers are tuned by grid search for each cost setting."""

    name = "double"

    def __init__(self, outer: float = 1.0, inner: float = 1.0, product: Product = CALL) -> None:
        super().__init__(product)
        self.outer, self.inner = outer, inner

    def step(self, log_moneyness, tau, vol, cost, prev, rv=None):
        delta = product_delta(self.product, log_moneyness, tau, vol)
        spot = STRIKE * log_moneyness.exp()
        w = self.outer * ww_width(product_gamma(self.product, log_moneyness, tau, vol), spot, cost)
        tgt = torch.where(prev < delta - w, delta - self.inner * w, torch.where(prev > delta + w, delta + self.inner * w, prev))
        return tgt


# ---------- two hedging instruments under Heston: the stock and a variance swap ----------
VS_COST_MULT = 5.0  # the variance swap costs 5x the stock's rate per dollar traded


def heston_targets(lm: Tensor, tau: Tensor, v: Tensor, theta: Tensor, kappa: float, product: Product = CALL) -> tuple[Tensor, Tensor, Tensor]:
    """Delta-vega hedge with a variance swap (Buehler et al. 2019, section 5). The claim is valued
    with Black-Scholes at the expected average variance vbar (as in KMKBand). The variance swap's
    price moves by (1 - e^{-kappa tau}) / kappa per unit of v_t, and vbar by (1 - e^{-kappa tau}) / (kappa tau),
    so the swap units that cancel the claim's variance exposure are dC/dvbar / tau.
    Returns (stock target, swap target, BS vol at vbar)."""
    w = (1 - torch.exp(-kappa * tau)) / (kappa * tau)
    vbar = (theta + (v - theta) * w).clamp(min=1e-6)
    vol = vbar.sqrt()
    spot = STRIKE * lm.exp()
    dc_dvbar = sum(
        wt * spot * torch.exp(-0.5 * ((lm + math.log(STRIKE / k) + 0.5 * vbar * tau) / (vol * tau.sqrt())).square())
        / math.sqrt(2 * math.pi) * tau.sqrt() / (2 * vol)
        for k, wt in product.legs
    )
    return product_delta(product, lm, tau, vol), dc_dvbar / tau, vol


class DeltaVega(nn.Module):
    """Classical two-instrument hedger: the delta-vega targets, with an optional Whalley-Wilmott
    band (times ``scale``) on the stock leg; the swap leg is rebalanced to target every date."""

    def __init__(self, kappa: float, band: float = 0.0, product: Product = CALL) -> None:
        super().__init__()
        self.kappa, self.band, self.product = kappa, band, product

    def step(self, lm, tau, v, theta, cost, prev_s, prev_v):
        ts, tv, vol = heston_targets(lm, tau, v, theta, self.kappa, self.product)
        if self.band:
            w = self.band * ww_width(product_gamma(self.product, lm, tau, vol), STRIKE * lm.exp(), cost)
            ts = clamp(prev_s, ts - w, ts + w)
        return ts, tv


class BandNet2(nn.Module):
    """Two no-trade bands, one per instrument, around the delta-vega targets. Sees what the
    classical two-instrument hedger sees: moneyness, time, the current variance and the cost.
    Swap band widths are in units of 50 swap contracts (the targets are of order 100-300)."""

    SWAP_UNIT = 50.0

    def __init__(self, kappa: float, n_layers: int = 3, n_units: int = 32, product: Product = CALL) -> None:
        super().__init__()
        self.kappa, self.product = kappa, product
        self.mlp = MultiLayerPerceptron(4, 4, n_layers=n_layers, n_units=n_units)
        with torch.no_grad():
            last = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
            last.weight.mul_(0.1)
            last.bias.fill_(-3.0)

    def step(self, lm, tau, v, theta, cost, prev_s, prev_v):
        ts, tv, vol = heston_targets(lm, tau, v, theta, self.kappa, self.product)
        out = self.mlp(nn_features(lm, tau, v.clamp(min=1e-8).sqrt(), cost))
        new_s = clamp(prev_s, ts - F.softplus(out[..., 0]), ts + F.softplus(out[..., 1]))
        new_v = clamp(prev_v, tv - self.SWAP_UNIT * F.softplus(out[..., 2]), tv + self.SWAP_UNIT * F.softplus(out[..., 3]))
        return new_s, new_v


def rollout2(hedger, spot: Tensor, var: Tensor, cost: float | Tensor, kappa: float, dt: float = DT) -> tuple[Tensor, Tensor]:
    """Positions in the stock and in the variance swap, each (N, n_steps + 1), as in ``rollout``.
    v0 = theta in this study, so theta is read off the first column of ``var``."""
    n, n_steps = spot.size(0), spot.size(1) - 1
    cost_t = torch.as_tensor(cost, dtype=spot.dtype).expand(n)
    theta = var[:, 0]
    ps, pv = torch.zeros(n, dtype=spot.dtype), torch.zeros(n, dtype=spot.dtype)
    us, uv = [], []
    for t in range(n_steps):
        lm = (spot[:, t] / STRIKE).log()
        tau = torch.full((n,), (n_steps - t) * dt, dtype=spot.dtype)
        ps, pv = hedger.step(lm, tau, var[:, t].clamp(min=1e-8), theta, cost_t, ps, pv)
        us.append(ps)
        uv.append(pv)
    us.append(ps)
    uv.append(pv)
    return torch.stack(us, dim=1), torch.stack(uv, dim=1)


def rollout(
    hedger: Hedger, spot: Tensor, vol: float | Tensor, cost: float | Tensor, dt: float = DT, var: Tensor | None = None
) -> Tensor:
    """Positions held over each period, shape (N, n_steps + 1) with n_steps = spot.size(1) - 1.

    unit[:, t] is the number of shares held from t to t+1, decided at t with
    spot[:, :t+1]. The final column repeats the last position (no trade at maturity,
    matching pfhedge's ``deduct_final_cost=False``). ``vol`` is the quoted vol, a
    scalar or one value per path; ``dt`` the rebalancing interval in years. ``var`` is
    the instantaneous variance path, used only by hedgers that observe it (KMKBand).
    """
    n, n_steps = spot.size(0), spot.size(1) - 1
    observes = getattr(hedger, "observes_var", False)
    if (observes or getattr(hedger, "uses_true_var", False)) and var is None:
        raise ValueError(f"{hedger.name} needs the variance path")
    vol_t = torch.as_tensor(vol, dtype=spot.dtype).expand(n)
    cost_t = torch.as_tensor(cost, dtype=spot.dtype).expand(n)
    prev = torch.zeros(n, dtype=spot.dtype)
    if hasattr(hedger, "reset"):
        hedger.reset(n, spot.dtype, dt)
    rv2 = vol_t.square()
    units = []
    for t in range(n_steps):
        if t > 0:
            ret = (spot[:, t] / spot[:, t - 1]).log()
            rv2 = RV_LAMBDA * rv2 + (1 - RV_LAMBDA) * ret.square() / dt
        lm = (spot[:, t] / STRIKE).log()
        tau = torch.full((n,), (n_steps - t) * dt, dtype=spot.dtype)
        quote = var[:, t].clamp(min=1e-8).sqrt() if observes else vol_t
        rv = var[:, t].clamp(min=1e-8).sqrt() if getattr(hedger, "uses_true_var", False) else rv2.sqrt()
        prev = hedger.step(lm, tau, quote, cost_t, prev, rv=rv)
        units.append(prev)
    units.append(prev)
    return torch.stack(units, dim=1)


def hedger_by_name(name: str, product: Product = CALL) -> Hedger:
    return {"naked": NoHedge, "delta": BSDelta, "ww": WhalleyWilmott, "leland": Leland}[name](product=product)


assert math.isclose(MATURITY, N_STEPS * DT)
