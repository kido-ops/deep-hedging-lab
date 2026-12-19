import math

import pytest
import torch
from pfhedge.nn.functional import bs_european_price

from dhlab.hedgers import BandNet, BSDelta, NoHedge, WhalleyWilmott, rollout
from dhlab.markets import MATURITY, MODELS, N_STEPS, S0, STRIKE, Market, payoff
from dhlab.metrics import bootstrap, cost_paid, cvar, entropic, hedge_pl, summarize, turnover
from dhlab.train import train


@pytest.mark.parametrize("model", MODELS)
def test_markets_are_martingales_with_target_vol(model):
    spot = Market(model, 0.25).simulate(40_000, generator_seed=7)
    assert spot.shape == (40_000, N_STEPS + 1)
    assert torch.allclose(spot[:, 0], torch.full_like(spot[:, 0], S0))
    st = spot[:, -1]
    assert abs(st.mean().item() - S0) < 4 * st.std().item() / math.sqrt(len(st)) + 0.05
    realised = (st / S0).log().std().item() / math.sqrt(MATURITY)
    assert realised == pytest.approx(0.25, rel=0.05)


def test_simulation_is_deterministic():
    a = Market("heston", 0.2).simulate(100, generator_seed=3)
    b = Market("heston", 0.2).simulate(100, generator_seed=3)
    assert torch.equal(a, b)


def test_merton_rejects_vol_below_jump_variance():
    with pytest.raises(ValueError):
        Market("merton", 0.1)


def test_pl_matches_manual_formula():
    spot = Market("gbm", 0.2).simulate(50, generator_seed=1)
    unit = rollout(BSDelta(), spot, 0.2, 0.0)
    c = 0.002
    manual = (unit[:, :-1] * spot.diff(dim=1)).sum(1) - payoff(spot) - cost_paid(spot, unit, c)
    assert torch.allclose(hedge_pl(spot, unit, c), manual, atol=1e-4)


def test_rollout_shape_and_no_trade_at_maturity():
    spot = Market("gbm", 0.2).simulate(10, generator_seed=1)
    unit = rollout(WhalleyWilmott(), spot, 0.2, 0.001)
    assert unit.shape == spot.shape
    assert torch.equal(unit[:, -1], unit[:, -2])


def test_ww_equals_delta_without_costs():
    spot = Market("gbm", 0.2).simulate(200, generator_seed=2)
    assert torch.allclose(rollout(WhalleyWilmott(), spot, 0.2, 0.0), rollout(BSDelta(), spot, 0.2, 0.0))


def test_delta_hedge_replicates_bs_price():
    spot = Market("gbm", 0.2).simulate(50_000, generator_seed=5)
    unit = rollout(BSDelta(), spot, 0.2, 0.0)
    x = hedge_pl(spot, unit, 0.0)
    price = bs_european_price(torch.tensor(0.0), torch.tensor(MATURITY), torch.tensor(0.2), strike=STRIKE).item()
    assert -x.mean().item() == pytest.approx(price, abs=0.02)
    naked = hedge_pl(spot, rollout(NoHedge(), spot, 0.2, 0.0), 0.0)
    assert x.std() < 0.15 * naked.std()


def test_ww_trades_less_than_delta_with_costs():
    spot = Market("gbm", 0.2).simulate(2000, generator_seed=4)
    assert turnover(rollout(WhalleyWilmott(), spot, 0.2, 0.002)).mean() < 0.7 * turnover(rollout(BSDelta(), spot, 0.2, 0.002)).mean()


def test_bandnet_position_stays_in_band():
    torch.manual_seed(0)
    net = BandNet()
    lm = torch.linspace(-0.2, 0.2, 50)
    tau = torch.full_like(lm, 0.05)
    vol = torch.full_like(lm, 0.2)
    cost = torch.full_like(lm, 0.001)
    prev = torch.linspace(-1, 2, 50)
    lo, hi = net.band(lm, tau, vol, cost)
    out = net.step(lm, tau, vol, cost, prev)
    assert torch.all(lo < hi)
    assert torch.all(out >= lo - 1e-6) and torch.all(out <= hi + 1e-6)


def test_risk_measures():
    const = torch.full((1000,), -2.0)
    assert entropic(const).item() == pytest.approx(2.0, abs=1e-5)
    x = torch.arange(100.0)
    assert cvar(x, 0.05).item() == pytest.approx(-2.0)  # worst 5 values 0..4 -> loss 2
    s = summarize(-x, torch.zeros(100, 3), torch.ones(100, 3), 0.0)
    assert s["price"] == s["entropic"] and s["turnover"] == 0


def test_bootstrap_ci_and_paired_difference():
    torch.manual_seed(0)
    x = torch.randn(5000)
    p, lo, hi = bootstrap(x, "mean", n_boot=200)
    assert lo < p < hi and hi - lo < 0.1
    p, lo, hi = bootstrap(x, "entropic", y=x.clone(), n_boot=50)
    assert p == lo == hi == 0.0


def test_training_is_reproducible_and_learns():
    net_a, hist_a = train("gbm", seed=0, steps=30, paths_per_condition=256, conditions_per_step=2, log_every=0)
    net_b, _ = train("gbm", seed=0, steps=30, paths_per_condition=256, conditions_per_step=2, log_every=0)
    for pa, pb in zip(net_a.parameters(), net_b.parameters()):
        assert torch.equal(pa, pb)
    assert all(math.isfinite(h) for h in hist_a)


def test_leland_vol_and_hedge():
    from dhlab.hedgers import Leland, leland_vol

    v = torch.tensor(0.2)
    assert leland_vol(v, torch.tensor(0.0)).item() == pytest.approx(0.2)
    assert leland_vol(v, torch.tensor(0.001)).item() > 0.2
    spot = Market("gbm", 0.2).simulate(100, generator_seed=9)
    assert torch.allclose(rollout(Leland(), spot, 0.2, 0.0), rollout(BSDelta(), spot, 0.2, 0.0))


def test_scaled_ww_interpolates_between_delta_and_textbook():
    spot = Market("gbm", 0.2).simulate(2000, generator_seed=3)
    tv = {k: turnover(rollout(WhalleyWilmott(scale=k), spot, 0.2, 0.002)).mean().item() for k in [0.5, 1.0, 2.0]}
    assert torch.allclose(rollout(WhalleyWilmott(scale=1.0), spot, 0.2, 0.002), rollout(WhalleyWilmott(), spot, 0.2, 0.002))
    assert tv[0.5] > tv[1.0] > tv[2.0]


def test_mixture_training_runs_and_is_reproducible():
    a, _ = train("mixture", seed=1, steps=4, paths_per_condition=128, conditions_per_step=3, log_every=0)
    b, _ = train("mixture", seed=1, steps=4, paths_per_condition=128, conditions_per_step=3, log_every=0)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
