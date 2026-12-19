"""P&L, risk measures and bootstrap confidence intervals."""
from __future__ import annotations

import math

import torch
from pfhedge.nn.functional import entropic_risk_measure, expected_shortfall, pl
from torch import Tensor

from .markets import CALL, Product, payoff

RISK_AVERSION = 1.0  # entropic risk / exponential utility coefficient
ES_LEVEL = 0.05  # expected shortfall over the worst 5% of paths (CVaR 95%)


def hedge_pl(spot: Tensor, unit: Tensor, cost: float, product: Product = CALL) -> Tensor:
    """Terminal P&L of a dealer short ``product`` who hedges with ``unit`` (no premium)."""
    return pl(spot.unsqueeze(1), unit.unsqueeze(1), cost=[float(cost)], payoff=payoff(spot, product))


def entropic(x: Tensor, a: float = RISK_AVERSION) -> Tensor:
    return entropic_risk_measure(x, a=a)


def cvar(x: Tensor, level: float = ES_LEVEL) -> Tensor:
    return expected_shortfall(x, p=level)


def turnover(unit: Tensor) -> Tensor:
    """Shares traded per path, including the opening trade."""
    return unit[:, 0].abs() + unit.diff(dim=1).abs().sum(dim=1)


def cost_paid(spot: Tensor, unit: Tensor, cost: float) -> Tensor:
    """Transaction costs paid per path, with the same convention as pfhedge's ``pl``."""
    return cost * (unit[:, 0].abs() * spot[:, 0] + (unit.diff(dim=1).abs() * spot[:, 1:]).sum(dim=1))


def summarize(x: Tensor, unit: Tensor, spot: Tensor, cost: float) -> dict:
    """Point estimates. ``price`` is the entropic indifference price:
    the premium p with rho(PL + p) = 0, i.e. p = rho(PL) by cash invariance."""
    return {
        "mean": x.mean().item(),
        "std": x.std().item(),
        "cvar95": cvar(x).item(),
        "entropic": entropic(x).item(),
        "price": entropic(x).item(),
        "turnover": turnover(unit).mean().item(),
        "cost_paid": cost_paid(spot, unit, cost).mean().item(),
    }


_STATS = {
    "mean": lambda x: x.mean(dim=-1),
    "std": lambda x: x.std(dim=-1),
    "entropic": lambda x: (torch.logsumexp(-RISK_AVERSION * x, dim=-1) - torch.log(torch.tensor(float(x.size(-1))))) / RISK_AVERSION,
    "cvar95": lambda x: -x.topk(max(1, int(ES_LEVEL * x.size(-1))), dim=-1, largest=False).values.mean(dim=-1),
}


def bootstrap(
    x: Tensor,
    stat: str,
    y: Tensor | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    chunk: int = 50,
) -> tuple[float, float, float]:
    """Percentile bootstrap (95%) of ``stat(x)`` or, if ``y`` is given, of the
    paired difference ``stat(x) - stat(y)`` resampling the same paths for both."""
    f = _STATS[stat]
    point = f(x) - (f(y) if y is not None else 0.0)
    gen = torch.Generator().manual_seed(seed)
    n = x.size(0)
    draws = []
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        idx = torch.randint(0, n, (b, n), generator=gen)
        d = f(x[idx])
        if y is not None:
            d = d - f(y[idx])
        draws.append(d)
    draws = torch.cat(draws)
    lo, hi = torch.quantile(draws, torch.tensor([0.025, 0.975], dtype=draws.dtype)).tolist()
    return float(point), lo, hi


def hedging_error(spot: Tensor, unit: Tensor, product: Product = CALL) -> Tensor:
    """P&L before transaction costs: stock gains minus the payoff (so P&L = this - costs)."""
    return (unit[:, :-1] * spot.diff(dim=1)).sum(dim=1) - payoff(spot, product)


def decompose(x: Tensor, costs: Tensor, a: float = RISK_AVERSION) -> dict:
    """Exact split of the entropic price rho(PL) = mean loss + variance term + tail term.

    mean loss = E[costs] + E[-hedging error]; variance term = a Var(PL) / 2 (the whole
    risk premium if P&L were Gaussian); tail term = what is left, i.e. the contribution
    of skewness, kurtosis and higher cumulants.
    """
    price = entropic(x, a).item()
    mean_cost = costs.mean().item()
    mean_loss = -x.mean().item()
    var_term = a * x.var().item() / 2
    return {"cost": mean_cost, "hedge": mean_loss - mean_cost, "variance": var_term, "tail": price - mean_loss - var_term}


def _entropic_stat(a: float):
    return lambda x: (torch.logsumexp(-a * x, dim=-1) - torch.log(torch.tensor(float(x.size(-1))))) / a


STAT_FNS = {
    **_STATS,
    "ent0.5": _entropic_stat(0.5),
    "ent2": _entropic_stat(2.0),
    "ent5": _entropic_stat(5.0),
}


class Boot:
    """Paired percentile bootstrap shared by every hedger evaluated on the same paths.

    All hedgers are resampled with the *same* path indices, so any difference of two
    draws is a paired difference. A "hedger" may be a list of names (e.g. the three
    seeds of a network): its statistic is then the mean over the list, which is how
    seed-averaged results get their intervals.
    """

    def __init__(self, pls: dict[str, Tensor], stats=("entropic", "cvar95"), n_boot: int = 2000, seed: int = 0, chunk: int = 25, block: int = 1):
        """``block`` > 1 resamples contiguous blocks of that many observations (moving-block
        bootstrap), for dependent samples such as overlapping windows of one real series."""
        self.pls, self.stats, self.n_boot = pls, stats, n_boot
        n = next(iter(pls.values())).size(0)
        gen = torch.Generator().manual_seed(seed)
        draws = {(k, s): [] for k in pls for s in stats}
        for start in range(0, n_boot, chunk):
            b = min(chunk, n_boot - start)
            if block > 1:
                nb = -(-n // block)
                starts = torch.randint(0, n - block + 1, (b, nb), generator=gen)
                idx = (starts.unsqueeze(-1) + torch.arange(block)).reshape(b, -1)[:, :n]
            else:
                idx = torch.randint(0, n, (b, n), generator=gen)
            for k, x in pls.items():
                xb = x[idx]
                for s in stats:
                    draws[(k, s)].append(STAT_FNS[s](xb))
        self.draws = {key: torch.cat(v) for key, v in draws.items()}
        self.points = {(k, s): STAT_FNS[s](x).item() for k, x in pls.items() for s in stats}

    def _get(self, h, stat):
        names = [h] if isinstance(h, str) else list(h)
        return sum(self.points[(k, stat)] for k in names) / len(names), sum(self.draws[(k, stat)] for k in names) / len(names)

    def ci(self, h, stat: str = "entropic") -> list[float]:
        _, d = self._get(h, stat)
        lo, hi = torch.quantile(d.double(), torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        return [lo, hi]

    def value(self, h, stat: str = "entropic") -> float:
        return self._get(h, stat)[0]

    def diff(self, a, b, stat: str = "entropic") -> dict:
        """a minus b: point estimate, 95% percentile CI, and a two-sided p-value for 'no
        difference' from the bootstrap standard error (z = point / se). A p-value read off
        the bootstrap draws directly cannot go below 1/n_boot, which is too coarse for a
        Holm correction over a hundred tests; the CI stays the plain percentile interval."""
        pa, da = self._get(a, stat)
        pb, db = self._get(b, stat)
        d = (da - db).double()
        lo, hi = torch.quantile(d, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        point, se = pa - pb, d.std().item()
        p = 1.0 if se == 0 else math.erfc(abs(point) / se / math.sqrt(2))
        return {"d": [point, lo, hi], "p": p, "se": se}


def holm(tests: list[dict], key: str = "p_holm", alpha: float = 0.05) -> None:
    """Holm (1979) step-down adjustment, in place: adds adjusted p-values and a
    significance flag ('sig': +1 a > b, -1 a < b, 0 not significant) to each test."""
    m = len(tests)
    order = sorted(range(m), key=lambda i: tests[i]["p"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests[i]["p"]))
        tests[i][key] = running
    for t in tests:
        t["sig"] = 0 if t[key] >= alpha else (1 if t["d"][0] > 0 else -1)


# ---------- richer cost models (advanced study) ----------
FIXED_COST = 0.01  # dollars per trade, whatever its size
IMPACT = 0.002  # quadratic impact: IMPACT * S * (shares traded)^2, equal to 10 bp at half a share


def trade_costs(spot: Tensor, unit: Tensor, cost: float | Tensor, fixed: float = 0.0, impact: float = 0.0, smooth: float = 0.0) -> Tensor:
    """Costs per path: c S |d| + impact S d^2 + fixed 1[d != 0] on every trade (opening included, none
    at maturity). ``smooth`` > 0 replaces the indicator by 1 - exp(-|d| / smooth), for training only."""
    d = torch.cat([unit[:, :1], unit[:, :-1].diff(dim=1)], dim=1)  # trades at dates 0..n-1
    s = spot[:, :-1]
    c = torch.as_tensor(cost, dtype=spot.dtype)
    c = c.unsqueeze(-1) if c.dim() == 1 else c
    out = (c * s * d.abs() + impact * s * d.square()).sum(dim=1)
    if fixed:
        hit = 1 - torch.exp(-d.abs() / smooth) if smooth > 0 else (d.abs() > 1e-9).to(spot.dtype)
        out = out + fixed * hit.sum(dim=1)
    return out


def general_pl(spot: Tensor, unit: Tensor, cost, product: Product = CALL, fixed: float = 0.0, impact: float = 0.0, smooth: float = 0.0) -> Tensor:
    """Terminal P&L under the general cost model; equals ``hedge_pl`` when fixed = impact = 0."""
    gains = (unit[:, :-1] * spot.diff(dim=1)).sum(dim=1)
    return gains - trade_costs(spot, unit, cost, fixed, impact, smooth) - payoff(spot, product)


def two_instrument_pl(spot: Tensor, us: Tensor, swap: Tensor, uv: Tensor, cost, swap_mult: float, product: Product = CALL) -> Tensor:
    """P&L hedging with the stock (``us``) and a variance swap (``uv`` units of value ``swap``);
    the swap's proportional cost rate is ``swap_mult`` times the stock's."""
    gains = (us[:, :-1] * spot.diff(dim=1)).sum(dim=1) + (uv[:, :-1] * swap.diff(dim=1)).sum(dim=1)
    costs = trade_costs(spot, us, cost) + trade_costs(swap, uv, torch.as_tensor(cost) * swap_mult)
    return gains - costs - payoff(spot, product)
