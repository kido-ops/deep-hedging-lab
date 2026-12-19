"""P&L, risk measures and bootstrap confidence intervals."""
from __future__ import annotations

import torch
from pfhedge.nn.functional import entropic_risk_measure, expected_shortfall, pl
from torch import Tensor

from .markets import payoff

RISK_AVERSION = 1.0  # entropic risk / exponential utility coefficient
ES_LEVEL = 0.05  # expected shortfall over the worst 5% of paths (CVaR 95%)


def hedge_pl(spot: Tensor, unit: Tensor, cost: float) -> Tensor:
    """Terminal P&L of a dealer short one call who hedges with ``unit`` (no premium)."""
    return pl(spot.unsqueeze(1), unit.unsqueeze(1), cost=[float(cost)], payoff=payoff(spot))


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
