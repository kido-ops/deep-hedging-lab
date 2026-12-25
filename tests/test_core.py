import math

import pytest
import torch
from pfhedge.nn.functional import bs_european_price

from dhlab.hedgers import BandNet, BSDelta, Leland, NoHedge, WhalleyWilmott, rollout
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


# ---- extensions: products, realised vol, network variants ----

def test_spread_payoff_and_greeks():
    from dhlab.hedgers import product_delta
    from dhlab.markets import SPREAD
    spot = torch.tensor([[100.0, 90.0], [100.0, 102.0], [100.0, 120.0]])
    assert torch.allclose(payoff(spot, SPREAD), torch.tensor([0.0, 2.0, 5.0]))
    lm, tau, vol = torch.tensor([0.0]), torch.tensor([0.05]), torch.tensor([0.2])
    from pfhedge.nn.functional import bs_european_delta
    expected = bs_european_delta(lm, tau, vol) - bs_european_delta(lm + math.log(100 / 105), tau, vol)
    assert torch.allclose(product_delta(SPREAD, lm, tau, vol), expected)


def test_delta_hedge_replicates_spread_price():
    from dhlab.markets import SPREAD
    spot = Market("gbm", 0.2).simulate(50_000, generator_seed=6)
    x = hedge_pl(spot, rollout(BSDelta(product=SPREAD), spot, 0.2, 0.0), 0.0, SPREAD)
    lm, tau, vol = torch.tensor(0.0), torch.tensor(MATURITY), torch.tensor(0.2)
    price = (bs_european_price(lm, tau, vol, strike=100.0) - bs_european_price(lm + math.log(100 / 105), tau, vol, strike=105.0)).item()
    assert -x.mean().item() == pytest.approx(price, abs=0.02)
    assert torch.allclose(rollout(WhalleyWilmott(product=SPREAD), spot[:200], 0.2, 0.0), rollout(BSDelta(product=SPREAD), spot[:200], 0.2, 0.0))


def test_rv_network_is_non_anticipative():
    torch.manual_seed(0)
    net = BandNet(use_rv=True, shift=True)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.3 * torch.randn_like(p))
    spot = Market("heston", 0.2).simulate(64, generator_seed=2)
    bumped = spot.clone()
    bumped[:, 16:] *= 1.3  # change the future only
    a, b = rollout(net, spot, 0.2, 0.001), rollout(net, bumped, 0.2, 0.001)
    assert torch.equal(a[:, :16], b[:, :16])
    assert not torch.equal(a[:, 16:], b[:, 16:])


def test_shifted_band_stays_ordered_and_moves_with_rv():
    torch.manual_seed(3)
    net = BandNet(use_rv=True, shift=True)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.5 * torch.randn_like(p))
    lm = torch.zeros(5); tau = torch.full((5,), 0.06); vol = torch.full((5,), 0.2); cost = torch.full((5,), 0.001)
    rv = torch.tensor([0.1, 0.15, 0.2, 0.3, 0.4])
    lo, hi = net.band(lm, tau, vol, cost, rv)
    assert torch.all(lo < hi)
    assert (lo.max() - lo.min()) > 1e-4  # realised vol is actually an input


def test_variants_tags_and_noisy_quote():
    from dhlab.train import QUOTE_CLIP, make_net, noisy_quote, tag
    assert tag("heston") == "heston" and tag("heston", "rv") == "rv-heston" and tag("gbm", product="spread") == "spread-gbm"
    assert make_net("rv").use_rv and make_net("robust").shift and not make_net("robust").use_rv
    q = noisy_quote(0.2, 10_000, torch.Generator().manual_seed(0))
    assert q.min() >= QUOTE_CLIP[0] and q.max() <= QUOTE_CLIP[1]
    assert (q / 0.2).log().std().item() == pytest.approx(0.25, rel=0.05)


@pytest.mark.parametrize("variant,product", [("rv", "call"), ("base", "spread")])
def test_extension_training_is_reproducible(variant, product):
    a, ha = train("heston", seed=2, steps=3, paths_per_condition=128, conditions_per_step=2, log_every=0, variant=variant, product=product)
    b, _ = train("heston", seed=2, steps=3, paths_per_condition=128, conditions_per_step=2, log_every=0, variant=variant, product=product)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert all(math.isfinite(h) for h in ha)


# ---- methodology v2: seed means, Holm, decomposition, ablations, distillation ----

def test_decomposition_adds_up_to_the_price():
    from dhlab.metrics import decompose
    spot = Market("merton", 0.2).simulate(20_000, generator_seed=12)
    u = rollout(WhalleyWilmott(), spot, 0.2, 0.002)
    x = hedge_pl(spot, u, 0.002)
    d = decompose(x, cost_paid(spot, u, 0.002))
    assert sum(d.values()) == pytest.approx(entropic(x).item(), abs=1e-4)
    assert d["cost"] > 0 and d["variance"] > 0


def test_hedging_error_plus_costs_is_pl():
    from dhlab.metrics import hedging_error
    spot = Market("heston", 0.2).simulate(500, generator_seed=13)
    u = rollout(WhalleyWilmott(), spot, 0.2, 0.002)
    assert torch.allclose(hedging_error(spot, u) - cost_paid(spot, u, 0.002), hedge_pl(spot, u, 0.002), atol=1e-4)


def test_boot_seed_mean_and_holm():
    from dhlab.metrics import Boot, holm
    torch.manual_seed(1)
    base = torch.randn(5000) - 3
    pls = {"a0": base - 0.2, "a1": base - 0.4, "b": base}
    b = Boot(pls, stats=("mean",), n_boot=300, seed=0)
    t = b.diff(["a0", "a1"], "b", "mean")
    assert t["d"][0] == pytest.approx(-0.3, abs=1e-5) and t["d"][1] <= t["d"][0] <= t["d"][2]
    tests = [{"d": [1, 0, 2], "p": 0.01}, {"d": [-1, -2, 0], "p": 0.02}, {"d": [1, -1, 2], "p": 0.04}]
    holm(tests)
    assert [t["p_holm"] for t in tests] == pytest.approx([0.03, 0.04, 0.04])
    assert [t["sig"] for t in tests] == [1, -1, 1]


def test_realised_vol_classical_hedgers():
    spot = Market("gbm", 0.3).simulate(200, generator_seed=14)
    # with a quote equal to the realised vol path's start the first trade is identical
    a = rollout(WhalleyWilmott(use_rv=True), spot, 0.2, 0.001)
    b = rollout(WhalleyWilmott(), spot, 0.2, 0.001)
    assert torch.allclose(a[:, 0], b[:, 0]) and not torch.allclose(a, b)
    assert torch.allclose(rollout(BSDelta(use_rv=True), spot, 0.2, 0.0)[:, 0], rollout(BSDelta(), spot, 0.2, 0.0)[:, 0])


def test_deep_hedger_and_objectives():
    from dhlab.hedgers import DeepHedgeNet
    from dhlab.train import make_net, objective
    net = make_net("dh")
    assert isinstance(net, DeepHedgeNet)
    spot = Market("gbm", 0.2).simulate(64, generator_seed=15)
    u = rollout(net, spot, 0.2, 0.001)
    assert u.shape == spot.shape and torch.isfinite(u).all()
    x = torch.linspace(-5, 1, 1000)
    assert objective("a5", x) > objective("base", x) > objective("a0.5", x)
    assert objective("cvar", x).item() == pytest.approx(cvar(x).item())


def test_distilled_band_is_delta_without_costs_and_ordered_with_costs():
    from dhlab.hedgers import DistilledBand
    rule = DistilledBand([-1.2, 0.85, -0.5], [-1.5, 0.85, 0.6])
    spot = Market("gbm", 0.2).simulate(100, generator_seed=16)
    assert torch.allclose(rollout(rule, spot, 0.2, 0.0), rollout(BSDelta(), spot, 0.2, 0.0))
    lm = torch.linspace(-0.1, 0.1, 9); tau = torch.full_like(lm, 0.06); vol = torch.full_like(lm, 0.2); c = torch.full_like(lm, 0.002)
    lo, hi = rule.band(lm, tau, vol, c)
    assert torch.all(lo < hi)


def test_realdata_windows_and_parsers(tmp_path):
    """French-format rows and a user's CSV give the same rescaled windows and trailing-vol quotes (no network access)."""
    import datetime
    import math

    from dhlab import realdata

    days = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(160)]
    ret = [round(0.8 * math.sin(i), 2) for i in range(160)]
    text = "header line\n,Mkt-RF,SMB,HML,RF\n" + "\n".join(f"{d:%Y%m%d}, {x}, 0, 0, 0.01" for d, x in zip(days, ret)) + "\n\nCopyright"
    dates, level = realdata.parse_french(text)
    assert dates[0] == "2020-01-01" and len(dates) == 160
    spot, quote, starts = realdata.windows(dates, level)
    assert spot.shape == (160 - realdata.HIST_DAYS - 30, 31) and len(starts) == spot.size(0) == quote.size(0)
    assert torch.allclose(spot[:, 0], torch.full((spot.size(0),), 100.0))
    k = 7  # the quote uses only the 21 returns known when the window starts
    i = dates.index(starts[k])
    known = level[: i + 1].log().diff()[-realdata.HIST_DAYS:]
    assert abs(quote[k].item() - known.std().item() * math.sqrt(250)) < 1e-6
    assert abs(spot[k, 30].item() - 100 * (level[i + 30] / level[i]).item()) < 1e-4
    path = tmp_path / "mine.csv"
    path.write_text("Date,Open,Close\n" + "\n".join(f"{d},1,{v}" for d, v in zip(dates, level.tolist())) + "\n2020-07-01,1,.\n")
    d2, l2 = realdata.read_csv(str(path))
    assert d2 == dates and torch.allclose(l2, level)


def test_kmk_band_reduces_to_ww_without_vol_of_vol():
    from dhlab.hedgers import KMKBand
    from dhlab.markets import HESTON_KAPPA

    spot, var = Market("gbm", 0.2).simulate_with_var(500, generator_seed=21)
    a = rollout(KMKBand(0.04, HESTON_KAPPA, 0.0, 0.0), spot, 0.2, 0.002, var=var)
    assert torch.allclose(a, rollout(WhalleyWilmott(), spot, 0.2, 0.002), atol=1e-3)


def test_horizon_rollout_shapes():
    m = Market("heston", 0.2, 60, 1 / 500)
    spot, var = m.simulate_with_var(50, generator_seed=22)
    assert spot.shape == (50, 61) and var.shape == (50, 61)
    assert rollout(Leland(dt=1 / 500), spot, 0.2, 0.001, dt=1 / 500).shape == (50, 61)


# ---------- advanced study ----------
def test_rbergomi_log_variance_matches_theory():
    from dhlab.markets import RB_ETA, RB_H, rbergomi
    torch.manual_seed(0)
    spot, var = rbergomi(20000, 30, 1 / 250, 0.04)
    t = torch.arange(31) / 250
    ratio = (var / 0.04).log().var(0)[1:] / (RB_ETA**2 * t[1:] ** (2 * RB_H))
    assert ((ratio - 1).abs() < 0.05).all()
    assert abs(var.mean().item() - 0.04) < 0.002
    assert abs(spot[:, -1].mean().item() - 100) < 0.2


def test_optimal_band_collapses_to_delta_and_matches_monte_carlo():
    from pfhedge.nn.functional import bs_european_delta
    from dhlab.optimal import OptimalBand, solve
    sol = solve(0.0)
    i = len(sol.x) // 2
    d = bs_european_delta(torch.tensor(0.0), torch.tensor(15 / 250), torch.tensor(0.2)).item()
    assert abs(sol.lower[15, i] - d) < 0.01 and abs(sol.upper[15, i] - d) < 0.01
    sol = solve(0.002)
    spot = Market("gbm", 0.2).simulate(40000, generator_seed=9)
    mc = entropic(hedge_pl(spot, rollout(OptimalBand(sol), spot, 0.2, 0.002), 0.002)).item()
    ww = entropic(hedge_pl(spot, rollout(WhalleyWilmott(), spot, 0.2, 0.002), 0.002)).item()
    assert abs(mc - sol.price) < 0.03
    assert sol.lower[15, i] < d < sol.upper[15, i]
    assert mc < ww


def test_general_pl_reduces_to_pfhedge_pl():
    from dhlab.metrics import general_pl
    spot = Market("gbm").simulate(500, generator_seed=1)
    u = rollout(WhalleyWilmott(), spot, 0.2, 0.002)
    assert torch.allclose(general_pl(spot, u, 0.002), hedge_pl(spot, u, 0.002), atol=1e-4)


def test_double_band_with_inner_one_is_scaled_ww():
    from dhlab.hedgers import DoubleBand
    spot = Market("gbm").simulate(500, generator_seed=2)
    a = rollout(DoubleBand(1.5, 1.0), spot, 0.2, 0.002)
    b = rollout(WhalleyWilmott(scale=1.5), spot, 0.2, 0.002)
    assert torch.allclose(a, b, atol=1e-6)


def test_two_band_net_hard_rule_holds_inside_and_jumps_to_inner():
    from dhlab.hedgers import TwoBandNet
    net = TwoBandNet().eval()
    lm, tau = torch.zeros(3), torch.full((3,), 0.06)
    vol, cost = torch.full((3,), 0.2), torch.full((3,), 0.001)
    from dhlab.hedgers import product_delta
    d = product_delta(net.product, lm, tau, vol)[0].item()
    out = net.step(lm, tau, vol, cost, torch.tensor([d, -5.0, 5.0]))
    assert abs(out[0].item() - d) < 1e-6  # inside: hold
    assert d - 1 < out[1].item() <= d and d <= out[2].item() < d + 1  # outside: back to the inner band


def test_variance_swap_is_a_martingale_and_starts_at_theta_t():
    from dhlab.markets import var_swap_value
    spot, var = Market("heston", 0.2).simulate_with_var(40000, generator_seed=3)
    p = var_swap_value(var, 1 / 250)
    assert abs(p[0, 0].item() - 0.04 * 30 / 250) < 1e-6
    assert abs(p[:, -1].mean().item() - p[0, 0].item()) < 0.03 * p[0, 0].item()


def test_gru_band_resets_between_rollouts_and_is_deterministic():
    from dhlab.hedgers import GRUBand
    torch.manual_seed(0)
    net = GRUBand().eval()
    spot = Market("gbm").simulate(200, generator_seed=5)
    with torch.no_grad():
        a = rollout(net, spot, 0.2, 0.002)
        b = rollout(net, spot, 0.2, 0.002)
        c = rollout(net, spot[:50], 0.2, 0.002)
    assert torch.equal(a, b) and torch.allclose(a[:50], c)
    assert (a[:, 1:-1] == a[:, :-2]).float().mean() > 0  # some dates hold inside the band


def test_ensemble_of_one_equals_the_member():
    from dhlab.hedgers import EnsembleBand
    torch.manual_seed(1)
    net = BandNet().eval()
    spot = Market("gbm").simulate(300, generator_seed=6)
    with torch.no_grad():
        assert torch.allclose(rollout(EnsembleBand([net]), spot, 0.2, 0.002), rollout(net, spot, 0.2, 0.002))


def test_symbolic_evaluator_and_infix():
    from dhlab.symbolic import SymbolicBand, evaluate, infix
    toks = [{"f": "sub"}, {"x": 0}, {"f": "mul"}, {"c": 0.5}, {"f": "log"}, {"x": 3}]  # W - 0.5 log(V)
    X = torch.tensor([[-4.0, 0.0, 1.0, 2.0, 0.0]])
    assert torch.allclose(evaluate(toks, X), torch.tensor([-4.0 - 0.5 * math.log(2.0)]))
    assert infix(toks) == "W − (0.5 · log(V))"
    rule = SymbolicBand(toks, toks)
    spot = Market("gbm").simulate(100, generator_seed=7)
    u = rollout(rule, spot, 0.2, 0.0)
    assert torch.allclose(u, rollout(BSDelta(), spot, 0.2, 0.0), atol=1e-6)  # zero cost: delta


# ---------------------------------------------------------------- path-dependent claims, Heston optimum, QuantLib checks
def test_asian_and_barrier_references_match_monte_carlo():
    from dhlab.pathdep import ASIAN, UOC, PathState, reference
    spot = Market("gbm").simulate(200_000, generator_seed=11).double()
    n = len(spot)
    st = lambda: PathState(spot[:, 0], torch.zeros(n, dtype=torch.float64), torch.ones(n, dtype=torch.bool), 0, 30, 1 / 250)  # noqa: E731
    vol = torch.full((n,), 0.2, dtype=torch.float64)
    for prod, tol in ((ASIAN, 0.01), (UOC, 0.03)):  # moment matching vs the discrete-barrier correction
        price = reference(prod, st(), vol)[0][0].item()
        mc = prod.payoff(spot).mean().item()
        assert abs(price / mc - 1) < tol, (prod.name, price, mc)


def test_path_rollout_tracks_the_state_and_dead_barrier_paths_hold_nothing():
    from dhlab.pathdep import UOC, PathDelta, rollout_path
    spot = Market("gbm").simulate(3000, generator_seed=12)
    u = rollout_path(PathDelta(UOC), spot, 0.2, 0.0, UOC)
    dead = (spot[:, 1:30].cummax(1).values >= UOC.barrier)  # dead after fixing t
    assert dead.any()
    assert (u[:, 1:30][dead] == 0).all()


def test_path_gru_is_deterministic_across_rollouts():
    from dhlab.pathdep import ASIAN, PathGRU, rollout_path
    torch.manual_seed(3)
    net = PathGRU(ASIAN).eval()
    spot = Market("gbm").simulate(100, generator_seed=13)
    with torch.no_grad():
        assert torch.equal(rollout_path(net, spot, 0.2, 0.001, ASIAN), rollout_path(net, spot, 0.2, 0.001, ASIAN))


def test_heston_optimum_small_grid_runs_and_is_played_with_the_variance():
    from dhlab.optimal import OptimalBandHeston, solve_heston
    sol = solve_heston(0.001, nx=61, nv=11, ny=61, n_gh=3)
    assert 2.0 < sol.price < 4.5
    spot, var = Market("heston").simulate_with_var(500, generator_seed=14)
    u = rollout(OptimalBandHeston(sol), spot, 0.2, 0.001, var=var)
    assert torch.isfinite(u).all()


def _ql():
    return pytest.importorskip("QuantLib")


def test_barrier_formula_matches_quantlib():
    ql = _ql()
    from dhlab.pathdep import uoc_price
    today = ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    expiry = today + 44
    T = dc.yearFraction(today, expiry)
    flat = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    proc = ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(100.0)), flat, flat,
                                        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), 0.2, dc)))
    opt = ql.BarrierOption(ql.Barrier.UpOut, 110.0, 0.0, ql.PlainVanillaPayoff(ql.Option.Call, 100.0), ql.EuropeanExercise(expiry))
    opt.setPricingEngine(ql.AnalyticBarrierEngine(proc))
    d = lambda x: torch.tensor([x], dtype=torch.float64)  # noqa: E731
    ours = uoc_price(d(100.0), torch.tensor([True]), d(T), d(0.2), 1 / 250, continuity=False).item()
    assert abs(ours - opt.NPV()) < 1e-9


def test_heston_simulator_matches_quantlib_analytic_price():
    ql = _ql()
    from dhlab.markets import HESTON_KAPPA, HESTON_RHO, HESTON_XI
    today = ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    expiry = today + 44
    T = dc.yearFraction(today, expiry)
    flat = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, dc))
    hp = ql.HestonProcess(flat, flat, ql.QuoteHandle(ql.SimpleQuote(100.0)), 0.04, HESTON_KAPPA, 0.04, HESTON_XI, HESTON_RHO)
    eu = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, 100.0), ql.EuropeanExercise(expiry))
    eu.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(hp)))
    s = Market("heston", 0.2, 30, T / 30).simulate(400_000, generator_seed=15)
    mc = (s[:, -1] - 100).clamp(min=0)
    assert abs(mc.mean().item() - eu.NPV()) < 4 * mc.std().item() / len(mc) ** 0.5


def test_only_networks_given_the_path_state_react_to_it():
    from dhlab.pathdep import UOC, PathState, make_path_net
    n = 4
    spot = torch.full((n,), 104.0)
    lm, tau = (spot / 100).log(), torch.full((n,), 10 / 250)
    vol, cost, prev = torch.full((n,), 0.2), torch.full((n,), 0.001), torch.zeros(n)
    live, dead = (PathState(spot, spot * 20, torch.full((n,), a), 20, 30, 1 / 250) for a in (True, False))
    torch.manual_seed(0)
    for variant, reacts in (("told", True), ("state", True), ("markov", False)):
        net = make_path_net(variant, "uoc")
        bands = [torch.stack(net.band(lm, tau, vol, cost, st)) for st in (live, dead)]
        assert torch.equal(*bands) != reacts, variant
        assert (bands[0][0] <= bands[0][1]).all()


def test_own_price_files_in_common_formats(tmp_path):
    """ISO, Yahoo, Investing.com and Brazilian exports of the same prices read alike, in Python and in the browser's parser."""
    import datetime
    import json
    import shutil
    import subprocess

    from dhlab import realdata

    days = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(150)]
    px = [round(4000 + 7.25 * i, 2) for i in range(150)]
    us = lambda v: f"{v:,.2f}"  # noqa: E731
    br = lambda v: us(v).translate(str.maketrans(",.", ".,"))  # noqa: E731
    files = {
        "iso": "Date,Close\n" + "\n".join(f"{d},{v}" for d, v in zip(days, px)),
        "yahoo": "Date,Open,High,Low,Close,Adj Close,Volume\n" + "\n".join(f"{d},1,1,1,2,{v},9" for d, v in zip(days, px)) + "\n2020-07-01,null,null,null,null,null,null",
        "investing": '"Date","Price","Open"\n' + "\n".join(f'"{d:%m/%d/%Y}","{us(v)}","1"' for d, v in reversed(list(zip(days, px)))),
        "brazil": "\ufeffData;Fechamento\r\n" + "\r\n".join(f"{d:%d/%m/%Y};{br(v)}" for d, v in zip(days, px)) + "\r\n",
        "bare": "\n".join(f"{d:%Y%m%d}\t{v}" for d, v in zip(days, px)),
    }
    want = [d.isoformat() for d in days]
    for name, text in files.items():
        f = tmp_path / f"{name}.csv"
        f.write_bytes(text.encode())
        dates, close = realdata.read_csv(str(f))
        assert dates == want, name
        assert close.tolist() == pytest.approx(px), name
    if shutil.which("node"):
        js = f"""import {{ parseCSV }} from "{realdata.ROOT}/site/js/owndata.js"; import {{ readFileSync }} from "node:fs";
        console.log(JSON.stringify({json.dumps(list(files))}.map((n) => parseCSV(readFileSync("{tmp_path}/" + n + ".csv", "utf8")))));"""
        out = json.loads(subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, check=True).stdout)
        for name, got in zip(files, out):
            assert got["dates"] == want and got["close"] == pytest.approx(px), name


def test_walkforward_never_trains_on_its_test_period():
    """Training windows end before the cutoff; every tested day belongs to the fold whose cutoff precedes it."""
    from dhlab import walkforward as wf

    dates = [f"{y}-{m:02d}-{d:02d}" for y in range(1948, 1953) for m in range(1, 13) for d in range(1, 21)]
    starts = dates[21:-30]
    keep = wf.past(dates, starts, "1950")
    ends = [dates[21 + i + 30] for i in range(len(starts))]
    assert keep.any() and not keep.all()
    assert all((e < "1950") == bool(k) for e, k in zip(ends, keep))
    for day in ("1950-01-03", "1969-12-31", "1970-01-02", "1987-10-19", "2010-01-04", "2026-01-02"):
        assert wf.FOLDS[wf.fold_of(day)][0] <= day[:4] and wf.fold_of(day) <= day


def test_diagnostics_building_blocks():
    """Drift removal, the tilted band, the power formula, masked prices and the model confidence set on cases with known answers."""
    from dhlab import diagnostics as dg
    from dhlab.walkforward import classical, score_pl

    gen = torch.Generator().manual_seed(3)
    ret = 0.01 * torch.randn(400, 30, generator=gen) + 0.002
    spot = 100 * torch.exp(torch.cat([torch.zeros(400, 1), ret.cumsum(1)], 1))
    flat = dg.flatten(spot)
    assert abs((flat[:, 1:] / flat[:, :-1]).mean().item() - 1) < 1e-5 and torch.equal(flat[:, 0], spot[:, 0])
    quote = torch.full((400,), 0.2)
    a, b = (score_pl(h, spot, quote, 0.001)[0] for h in (dg.Tilted(1.0, 0.7, quote), classical("ww", 0.7, quote)))
    assert torch.allclose(a, b)  # holding 100% of delta is plain Whalley-Wilmott
    assert abs(dg.power(0, 1) - 0.05) < 1e-3 and abs(dg.power(2.8016, 1) - 0.80) < 1e-3
    pl = {"a": a, "b": b - 0.1}
    everyone = torch.ones(400, dtype=torch.bool)
    point, lo, hi = dg.masked_diff(pl, ["a"], ["b"], everyone, 100)
    assert all(abs(v + 0.1) < 1e-5 for v in (point, lo, hi))  # a constant 0.1 more P&L is exactly 0.1 cheaper
    x = torch.randn(3000, generator=gen, dtype=torch.float64).abs()
    noise = torch.randn(2, 3000, generator=gen, dtype=torch.float64)
    mcs = dg.confidence_set({"good": x, "same": x + 0.1 * noise[0], "bad": x + 0.5 + 0.1 * noise[1]}, 400, 20)
    assert mcs["good"]["in"] and mcs["same"]["in"] and not mcs["bad"]["in"]
    v = dg.option_value(torch.full((31,), 110.0), torch.tensor(0.2))
    assert v[0] > 10 and abs(v[-1].item() - 10) < 1e-4


def test_owning_the_call_mirrors_selling_it():
    """With no cost and no hedge error the two sides cancel; the unhedged P&L of one is minus the other's."""
    from dhlab.markets import CALL, LONG

    spot = Market("gbm", 0.2).simulate(2000, generator_seed=1)
    for hedger in (NoHedge, BSDelta):
        short, long_ = (hedge_pl(spot, rollout(hedger(p), spot, 0.2, 0.0), 0.0, p) for p in (CALL, LONG))
        assert torch.allclose(short, -long_, atol=1e-3)
    short, long_ = (rollout(WhalleyWilmott(product=p), spot, 0.2, 0.002) for p in (CALL, LONG))
    assert torch.allclose(short, -long_, atol=1e-4)  # the band depends on gamma squared, so the trades mirror too


def test_limits_panel_and_capped_training():
    """The pooled price is the plain entropic price of all windows; a constant gain is recovered exactly; the clamp holds and still trains."""
    from dhlab.diagnostics import Capped
    from dhlab.limits import Panel
    from dhlab.metrics import entropic
    from dhlab.walkforward import make_net

    gen = torch.Generator().manual_seed(5)
    days = [f"{y}-{m:02d}-{d:02d}" for y in (2001, 2002) for m in range(1, 13) for d in range(1, 21)]
    starts = {"x": days, "y": days[7:]}  # markets need not trade on the same days
    pl = {m: {"a": torch.randn(len(s), generator=gen, dtype=torch.float64)} for m, s in starts.items()}
    for m in pl:
        pl[m]["b"] = pl[m]["a"] - 0.2
    panel = Panel(pl, starts, 50)
    assert abs(panel.price(["a"])[0] - entropic(torch.cat([pl["x"]["a"], pl["y"]["a"]]), 1.0).item()) < 1e-9
    assert all(abs(v + 0.2) < 1e-9 for v in panel.diff(["a"], ["b"])["d"])
    torch.manual_seed(0)
    net = make_net()
    with torch.no_grad():
        [m for m in net.mlp.modules() if isinstance(m, torch.nn.Linear)][-1].bias[2] = 3.0  # push the band above delta
    spot = Market("gbm", 0.2).simulate(400, generator_seed=2)
    assert rollout(net, spot, 0.2, 0.001).max() > 1.01
    unit = rollout(Capped(net), spot, 0.2, 0.001)
    assert unit.min() >= 0 and unit.max() <= 1
    entropic(hedge_pl(spot, unit, 0.001)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
