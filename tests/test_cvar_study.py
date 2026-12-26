import sys
from pathlib import Path

import numpy as np
import torch

from dhlab.hedgers import BSDelta, rollout
from dhlab.jump_variance import ratio, targets
from dhlab.markets import Market
from dhlab.metrics import hedge_pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from b3_options import pnl, positions, valid
from cvar_eval import es, paired
from cvar_fx import financed_loss


def test_es_ceil_and_paired_resampling():
    assert es(np.arange(21)) == 19.5
    x = np.arange(90).reshape(3, 30)
    assert np.allclose(paired(x + 7, x, 10), [7] * 3)


def test_projection_matches_independent_one_step_monte_carlo():
    m = Market("merton")
    s = Market("merton", n_steps=1).simulate(500000, generator_seed=718104).double()[:, 1]
    x = s - 100
    h = ratio(torch.tensor([100.0]), 1, m).item()
    assert 0 < h < 1
    residual = x.relu() - h * x
    assert abs(float(((residual - residual.mean()) * x).mean() / x.square().mean())) < 0.018


def test_projection_grid_and_no_lookahead():
    s = torch.tensor([[97.123, 103.0, 110.0], [97.123, 88.0, 72.0]], dtype=torch.float64)
    v = targets(s)
    assert v[0, 0] == v[1, 0]
    assert torch.allclose(v[:, 0], ratio(s[:, 0], 2, Market("merton")), atol=2e-6)


def test_financed_zero_rate_matches_and_lag():
    s = Market("gbm").simulate(32, generator_seed=13)
    u = rollout(BSDelta(), s, 0.2, 0.001)
    assert torch.allclose(financed_loss(s, u, 0, 0, 0.001, 0), -hedge_pl(s, u, 0.001).double(), atol=1e-5)
    lag = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-2], u[:, -3:-2]], 1)
    assert torch.allclose(financed_loss(s, u, 0, 0, 0.001, 1), -hedge_pl(s, lag, 0.001).double(), atol=1e-5)
    flat = torch.full_like(s, 100.0)
    assert financed_loss(flat, torch.ones_like(u), 0.05, 0.02, 0, 0).min() > 0
    assert financed_loss(flat, torch.ones_like(u), 0.02, 0.05, 0, 0).max() < 0


def test_traded_roundtrip_and_cash():
    quotes = np.tile([100.0, 99.0, 101.0], (1, 7, 1))
    r = np.zeros((1, 5))
    sell, buy = np.array([3.0]), np.array([4.0])
    u = np.ones((1, 5))
    assert pnl(u, quotes, r, sell, buy, True)[0] == -3
    assert pnl(u, quotes, r, sell, buy, False)[0] == -1
    assert np.isclose(pnl(u * 0, quotes, r + 0.01, sell, buy, True)[0], 3 * 1.01**5 - 4)
    assert not valid(0, 1) and not valid(2, 1)


def test_lagged_b3_ignores_execution_close():
    mid = torch.full((2, 7), 100.0)
    mid[1, 1] = 110.0
    k, v, d, r = [torch.full((2,), x) for x in (100.0, 0.2, 30.0, 0.1)]
    u = positions(BSDelta(), mid, k, v, d, r, 1)
    assert u[0, 0] == u[1, 0] and u[0, 1] != u[1, 1]


def test_jump_projection_global_orthogonality():
    # In a zero-drift model, the time-zero hedge residual must be orthogonal
    # to the first stock increment, even when the payoff is 30 days away.
    s = Market("merton").simulate(150000, generator_seed=432188).double()
    x = s[:, 1] - 100
    y = (s[:, -1] - 100).relu()
    h = ratio(torch.tensor([100.0]), 30, Market("merton")).item()
    z = (y - y.mean() - h * x) * x
    assert abs(z.mean().item()) < 4 * z.std().item() / len(z) ** 0.5


def test_block_draws_keep_all_contracts():
    from b3_options import date_intervals

    dates = np.repeat(np.arange(40), np.arange(1, 41))
    y = np.sin(np.arange(len(dates)))
    d = date_intervals(dates, {"delta": y + 2, "ww": y - 1, "ensemble": y})
    assert np.allclose(d["delta"], 2) and np.allclose(d["ww"], -1)


def test_b3_signal_requires_a_valid_underlying_quote():
    from datetime import date, timedelta

    from b3_options import entries

    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(28)]
    spot = {day: (100.0, 99.0, 101.0) for day in days}
    option = (b"BOVA", days[22] + timedelta(days=30), 100.0)
    calls = {days[i]: {option: (1.0, 1.1, 12)} for i in (21, 22, 27)}
    rates = dict.fromkeys(days, 0.0004)
    assert len(entries(spot, calls, rates)[0]) == 1
    spot[days[21]] = (100.0, 0.0, 0.0)
    assert entries(spot, calls, rates) == ([], 1, 1)
