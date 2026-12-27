import sys
from pathlib import Path

import numpy as np
import torch

from dhlab.hedgers import BSDelta, rollout
from dhlab.jump_variance import ratio, targets
from dhlab.markets import Market
from dhlab.metrics import hedge_pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from b3_options import implied, ledger, sample, signals, valid
from cvar_eval import es, paired
from cvar_fx import financed_loss


def test_es_ceil_and_paired_resampling():
    assert es(np.arange(21)) == 19.5
    x = np.arange(90).reshape(3, 30)
    assert np.allclose(paired(x + 7, x, 10), [7] * 3)


def test_projection_matches_independent_one_step_monte_carlo():
    m = Market("merton")
    s = (
        Market("merton", n_steps=1)
        .simulate(500000, generator_seed=718104)
        .double()[:, 1]
    )
    x = s - 100
    h = ratio(torch.tensor([100.0]), 1, m).item()
    assert 0 < h < 1
    residual = x.relu() - h * x
    assert (
        abs(float(((residual - residual.mean()) * x).mean() / x.square().mean()))
        < 0.018
    )


def test_projection_grid_and_no_lookahead():
    s = torch.tensor(
        [[97.123, 103.0, 110.0], [97.123, 88.0, 72.0]], dtype=torch.float64
    )
    v = targets(s)
    assert v[0, 0] == v[1, 0]
    assert torch.allclose(v[:, 0], ratio(s[:, 0], 2, Market("merton")), atol=2e-6)


def test_financed_zero_rate_matches_and_lag():
    s = Market("gbm").simulate(32, generator_seed=13)
    u = rollout(BSDelta(), s, 0.2, 0.001)
    assert torch.allclose(
        financed_loss(s, u, 0, 0, 0.001, 0), -hedge_pl(s, u, 0.001).double(), atol=1e-5
    )
    lag = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-2], u[:, -3:-2]], 1)
    assert torch.allclose(
        financed_loss(s, u, 0, 0, 0.001, 1),
        -hedge_pl(s, lag, 0.001).double(),
        atol=1e-5,
    )
    flat = torch.full_like(s, 100.0)
    assert financed_loss(flat, torch.ones_like(u), 0.05, 0.02, 0, 0).min() > 0
    assert financed_loss(flat, torch.ones_like(u), 0.02, 0.05, 0, 0).max() < 0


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


def test_ledger_unwind_funding_and_no_post_exit_cost():
    mid = np.array([[100.0, 105.0, 200.0]])
    ones = np.ones_like(mid)
    # Hold one share for a session. Cash after purchase = -98.
    p = ledger(
        ones[:, :2],
        mid,
        ones,
        ones * 0.01,
        np.array([3.0]),
        np.array([4.0]),
        np.array([0.0]),
        np.array([1]),
    )
    assert np.allclose(sum(p.values()), -4 + 2 + 0.98)
    assert p["etf"][0] == 2
    assert not valid(0, 1) and not valid(2, 1)


def test_missing_close_delays_without_removal():
    from datetime import date, timedelta

    days = [date(2025, 1, 1) + timedelta(days=i) for i in range(56)]
    spot = {d: (100.0, 99.0, 101.0) for d in days}
    key = (b"BOVA", days[52], 100.0)
    quotes = {days[i]: {key: (1.0, 1.1, 12)} for i in (21, 22, 29)}
    rows = sample(spot, quotes, {})[1]
    assert rows[0][-1] == 7
    del quotes[days[29]]
    assert sample(spot, quotes, {})[1][0][-1] == 30


def test_iv_recovers_and_falls_back():
    x = torch.ones(2, dtype=torch.float64)
    iv, ok = implied(100 * x, 100 * x, x, 0 * x, torch.tensor([7.965567, 0.0]), 0.3 * x)
    assert ok.tolist() == [True, False]
    assert torch.allclose(iv, torch.tensor([0.2, 0.3], dtype=x.dtype), atol=1e-6)


def test_signal_no_future_change():
    x = torch.ones(2)
    f = [(m, x, 0.2 * x, 0.2 * x, 0.3 * x) for m in (0 * x, torch.tensor([0.0, 0.2]))]
    u = signals(BSDelta(), f)
    assert u[0, 0] == u[1, 0] and u[0, 1] != u[1, 1]


def test_adaptive_nests_constant():
    from challenge import adaptive, band

    t = torch.tensor([[0.4, 0.6, 0.55], [0.2, 0.3, 0.7]])
    assert torch.allclose(adaptive(t, [0.075, 0.075, 0.0, 0.0]), band(t, 0.075))


def test_friday_to_monday_and_missing_etf():
    from b3_options import remaining, suspend

    dates = np.array([5, 8, 10])
    assert remaining(dates, 2, 0) == 5 / 365
    assert remaining(dates, 2, 1) == 2 / 365
    assert np.array_equal(
        suspend(np.array([[1.0, 2.0, 3.0]]), np.array([[False, True, False]])),
        [[0.0, 2.0, 2.0]],
    )


def test_ratio_draws_resample_both_scores():
    from tour_ratios import relative

    ref = torch.tensor([2.0, 4.0])
    assert torch.allclose(relative(ref, ref - 1), torch.tensor([0.5, 0.25]))


def test_matched_rule_gradients_and_range():
    from challenge import adaptive

    params = torch.tensor([0.1, 0.05, 0.5, 0.25], requires_grad=True)
    u = adaptive(torch.tensor([[0.5, 0.95, 0.1, 0.4]]), params)
    u.sum().backward()
    assert torch.isfinite(params.grad).all()
    assert ((u >= 0) & (u <= 1)).all()
    assert u[0, -1] == u[0, -2]


def test_fallback_spread_only_changes_forced_unwind():
    mid = np.array([[100.0, 105.0, 200.0]])
    u = np.ones((1, 2))
    zero = np.zeros_like(mid)

    def loss(bp):
        fees = np.array([[0.0, 105 * bp / 10000, 0.0]])
        return sum(
            ledger(
                u,
                mid,
                fees,
                zero + 0.001,
                np.array([3.0]),
                np.array([4.0]),
                np.array([0.0]),
                np.array([1]),
            ).values()
        )

    assert np.allclose(loss(200) - loss(25), 105 * 0.0175)


def test_transfer_stress_design_and_export():
    import json

    from transfer_stress import CASES, SEEDS

    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "results/transfer_stress.json").read_text())
    assert data["fits"] == list(SEEDS)
    rows = data["rows"]
    assert [(r["model"], r["vol"], r["rate"]) for r in rows] == CASES
    assert len(rows) * data["paths_per_case"] == 120000
    assert data == json.loads((root / "site/data/followup.json").read_text())["stress"]
    for row in rows:
        assert np.isclose(row["wide"] - row["special"], row["saving"][0])


def test_classical_transfer_rules():
    from transfer_stress import references

    for model, keys in [
        ("merton", {"delta", "ww", "projection"}),
        ("rbergomi", {"delta", "ww", "rv_delta", "rv_ww"}),
    ]:
        market = Market(model, n_steps=3)
        s = market.simulate(8, generator_seed=21)
        rules = dict(references(s, market, [0.075, 0.075, 0.0, 0.0]))
        assert set(rules) == keys
        for u in rules.values():
            assert u.shape == s.shape and torch.isfinite(u).all()
            assert torch.equal(u[:, -1], u[:, -2])


def test_risk_profile_cost_sd_and_independent_tail_sizes():
    from risk_profile import summarize

    losses = np.arange(100, dtype=float)[::-1]
    score = summarize(losses, np.full(100, 0.25))
    assert score["cost"] == 0.25
    assert score["mean"] == 49.5
    assert np.isclose(score["sd"], np.sqrt(9999 / 12))
    assert score["cvar95"] == 97
    assert score["cvar99"] == 99
    assert summarize(losses[:3], np.zeros(3))["cvar99"] == 99


def test_risk_profile_pairs_paths_and_ranks_each_tail():
    from risk_profile import paired_intervals

    x = np.arange(200.0)
    ci = paired_intervals(
        {"ww": x + 3, "projection": x - 2, "special": x, "wide": x[::-1]}, draws=50
    )
    for metric in ("mean", "cvar99"):
        assert np.allclose(ci["ww"]["special"][metric], [3] * 3)
        assert np.allclose(ci["projection"]["special"][metric], [-2] * 3)
    assert ci["ww"]["wide"]["cvar99"][0] == 3


def test_liquidity_cutoffs_include_exact_midpoint_boundaries(monkeypatch):
    import b3_options as b

    monkeypatch.setattr(b, "date_intervals", lambda dates, losses, k: {})
    quotes = [(0.95, 1.05), (0.90, 1.10), (0.85, 1.15), (0.84, 1.16)]
    losses = {"ensemble": np.arange(4.0)}
    panel = b.liquidity_panel(
        quotes, np.array([0, 0, 1, 2]), losses, {"20": {}},
        {"ensemble": {"mark": losses["ensemble"]}},
    )
    for cap, n in zip(("all", "30", "20", "10"), (4, 3, 2, 1)):
        assert panel[cap]["entries"] == n
        assert panel[cap]["scores"]["ensemble"] == n - 1
    assert panel["20"]["dates"] == 1


def test_filtered_tails_rank_total_loss_separately(monkeypatch):
    import b3_options as b

    monkeypatch.setattr(b, "date_intervals", lambda dates, losses, k: {"size": k})
    losses = {"ensemble": np.array([9., 4., 100.]), "delta": np.array([2., 8., 99.])}
    costs = np.array([1., 3., 4.])
    parts = {k: {"option": costs, "mark": v - costs} for k, v in losses.items()}
    quotes = [(1., 1.), (1., 1.), (1., 2.)]
    row = b.liquidity_panel(quotes, np.arange(3), losses, {"20": {}}, parts)["10"]
    assert row["tails"]["ensemble"]["parts"] == {"mark": 8., "option": 1.}
    assert row["tails"]["delta"]["parts"] == {"mark": 5., "option": 3.}
    assert row["intervals"] == {"size": 20}
    assert [v["size"] for v in row["blocks"].values()] == [5, 10, 20, 40, 60]


def test_buyback_reorders_tail_and_preserves_settlement(monkeypatch):
    import b3_options as b

    monkeypatch.setattr(b, "date_intervals", lambda dates, losses: {})
    losses = {"ensemble": np.array([10., 8.]), "delta": np.array([4., 9.])}
    original = {"scores": {"ensemble": 10., "delta": 9.}, "intervals": {}}
    grid = b.buyback_grid(np.arange(2), losses, np.array([3., 0.]), original)
    assert grid["ask"] == original
    assert grid["half"]["scores"] == {"ensemble": 8.5, "delta": 9.}
    assert grid["mid"]["scores"] == {"ensemble": 8., "delta": 9.}
    assert losses["ensemble"][0] == 10.


def test_documented_checkpoint_inventory():
    from dhlab.train import MODEL_DIR, model_path

    expected = set()
    for queue, count in (("all", 135), ("iter7", 63)):
        path = MODEL_DIR.parent / "scripts" / f"jobs_{queue}.txt"
        lines = [s.split() for s in path.read_text().splitlines() if s.strip() and not s.startswith("#")]
        assert len(lines) == count
        for variant, product, market, seed, *extra in lines:
            horizon = extra[0] if extra else "30d"
            steps = int(extra[1]) if len(extra) > 1 else 2000
            expected.add(model_path(market, int(seed), variant, product, horizon, steps))
    assert len(expected) == 198
    original = set(MODEL_DIR.glob("bandnet_*.pt"))
    assert expected <= original and len(original) == 246
    directory = MODEL_DIR / "cvar"
    assert len(list(directory.glob("*.pt"))) == 85
    for kind, count in [("wide", 40), ("1990", 20), ("2010", 20), ("special", 5)]:
        assert all((directory / f"{kind}_{seed}.pt").exists() for seed in range(100, 100 + count))


def test_midpoint_batches_and_extended_samples(monkeypatch):
    import b3_options as b

    calls = []

    def fake_draws(dates, pair, block, draws, rng):
        calls.append((block, draws))
        assert set(pair) == {"iv", "ensemble"}
        if block == 20:
            return {"iv": np.repeat(np.arange(20), 2000).tolist()}
        return {"iv": [float(draws)] * draws}

    monkeypatch.setattr(b, "date_draws", fake_draws)
    result = b.midpoint_check([], {"iv": [], "ensemble": [], "ww": []})
    assert result["batches"] == [[i, i] for i in range(20)]
    assert result["extended"]["20"] == [0, 19]
    assert calls[0] == (20, 40000)
    for k in (5, 10, 40, 60):
        assert result["review"][str(k)] == [5000, 5000]
        assert result["extended"][str(k)] == [5000, 35000]
        assert sum(n for block, n in calls if block == k) == 40000


def test_paired_date_draws_preserve_constant_loss_gap():
    from b3_options import date_draws

    x = np.arange(120.0)
    draws = date_draws(np.repeat(np.arange(60), 2), {"iv": x - 1, "ensemble": x},
                       20, 50, np.random.default_rng(820030))
    assert np.allclose(draws["iv"], -1)


def test_expiry_diagnostics_removes_all_strikes_and_reranks_each_hedge():
    from b3_options import expiry_diagnostics

    dates = np.array(["A", "A"] + ["B"] * 19)
    strikes = np.array([99, 100] + [100] * 19)
    x = np.arange(21.0)
    result = expiry_diagnostics(dates, strikes, {"ensemble": -x, "delta": x})
    assert result["strike_expiry_pairs"] == 3
    a, b = result["rows"].values()
    assert a["tail_counts"] == {"ensemble": 2, "delta": 0}
    assert b["tail_counts"] == {"ensemble": 0, "delta": 2}
    assert a["removed"] == 2 and a["retained_tail"] == 1
    assert a["scores"] == {"ensemble": -2, "delta": 20}
    assert b["scores"] == {"ensemble": 0, "delta": 1}
