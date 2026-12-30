import json
from pathlib import Path

import numpy as np
import pytest

native = pytest.importorskip(
    "dhlab.desk._native", reason="Run python scripts/build_desk.py first"
)
from dhlab.desk.execution import realized, replay, sweep
from dhlab.desk.market import bs, calibrate, diagnostics, numpy_paths, shocks
from dhlab.desk.study import MODELS, frontier, select


@pytest.mark.parametrize("model", MODELS)
def test_native_paths(model):
    z = shocks(1000, 221)
    x = native.evolve(z, model, 1)
    np.testing.assert_array_equal(native.evolve(z, model, 4), x)
    np.testing.assert_allclose(x, numpy_paths(z, model), rtol=1e-12, atol=1e-12)
    assert (x[:, :, 0] > 0).all()
    assert abs(x[:, -1, 0].mean() - 100) < 0.6


def test_parity_and_greeks():
    def call(s, v=0.2):
        return bs(s, 95, 0.25, v, 1)

    c = call(100)
    p = bs(100, 95, 0.25, 0.2, -1)
    np.testing.assert_allclose(c - p, [5, 1, 0, 0], atol=1e-10)
    np.testing.assert_allclose(
        (call(100.001) - call(99.999))[:2] / 0.002, c[1:3], rtol=1e-6
    )
    assert (call(100, 0.20001)[0] - call(100, 0.19999)[0]) / 0.00002 == pytest.approx(
        c[3]
    )


def test_svi_grid():
    params, quotes, fit = calibrate()
    assert not any(diagnostics(params).values())
    assert np.max(abs(fit - quotes)) < 0.001


def test_book_fifo_cancel_partial_and_limit():
    b = native.Book()
    a = b.submit(False, 5, 101, False)[0]
    c = b.submit(False, 6, 101, False)[0]
    d = b.submit(False, 3, 100, False)[0]
    assert b.submit(True, 6, 99)[1] == 6
    assert b.submit(True, 10)[2] == [(d, 100, 3), (a, 101, 5), (c, 101, 2)]
    assert b.cancel(c) and not b.cancel(c)
    assert b.submit(True, 4)[1] == 4
    with pytest.raises(ValueError):
        b.submit(True, -3)


@pytest.mark.parametrize("qty", [-120.0, -14.0, 0.0, 0.2, 50.0, 201.1])
def test_batch_cost_equals_price_time_matching(qty):
    fills = replay(qty, 10)
    assert sum(abs(r["offset"]) * r["size"] / 100 for r in fills) == pytest.approx(
        sweep(qty, 10)
    )


def test_netting_keeps_directional_gain_and_reduces_cost():
    s = np.array([[100, 105, 99.0]])
    u = np.array([[[10.0, -8.0], [7.0, -2.0]]])
    g, c, t = realized(s, u, 10)
    gn, cn, tn = realized(s, u.sum(2, keepdims=True), 10)
    assert g == gn and g == -20 and cn < c and tn < t
    assert tn == 10


def test_selection_and_exports():
    data = json.loads((Path(__file__).parents[1] / "site/data/desk.json").read_text())
    assert len(data["cases"]) == 6
    for case in data["cases"].values():
        for r in case.values():
            assert frontier(r["validation"]) == r["frontier"]
            for budget, pick in r["choices"].items():
                assert pick == select(r["validation"], float(budget))
            assert r["test"]["Separate"]["cost"] >= r["test"]["Net delta"]["cost"]
            assert r["test"]["Unhedged"]["cost"] == 0
            for row in r["test"].values():
                assert row["mean"] <= row["risk"]


def test_passive_cost_conservation_and_seed():
    from dhlab.desk.execution import passive_experiment

    a = passive_experiment(40, 3, n=80)
    assert a == passive_experiment(40, 3, n=80)
    assert a["complete"] <= a["fill_fraction"] <= 1 - a["zero"]
    assert a["mean_cost"] == pytest.approx(0.25 * (1 - 2 * a["fill_fraction"]))


def test_surface_marking_uses_current_information_only():
    from dhlab.desk.market import mark

    z = shocks(15, 81)
    paths = native.evolve(z, "Heston", 1)
    p = calibrate()[0]
    before = mark(paths, p)
    paths[:, 6:, 0] *= 1.1
    np.testing.assert_array_equal(before[:, :6], mark(paths, p)[:, :6])


def test_partial_bid_carry_and_terminal_mark():
    from dhlab.desk.execution import option_fills

    # Buy 3, only two can be sold at $0.01, then no buyer at the close.
    mid = np.array([[0.10, 0.04, 0.02], [0.1, 0.03, 0.05]])
    held, fee, partial, end = option_fills(mid, np.array([[3.0, 0.0], [3.0, 0.0]]), 2)
    np.testing.assert_allclose(held, [[3, 1], [3, 3]])
    np.testing.assert_allclose(fee, [0.16, 0.20])
    assert partial.all()
    np.testing.assert_allclose(end, [1, 0])


def test_smile_delta_and_strike_control():
    from dhlab.desk.study import dataset

    p = calibrate()[0]
    fixed = dataset("GBM", 10, 5, p, "strike")
    moving = dataset("GBM", 10, 5, p)
    np.testing.assert_allclose(fixed["smile"], fixed["book"][:, :-1, 1], atol=0.0001)
    assert abs(moving["smile"][0, 0] - fixed["smile"][0, 0]) > 0.1


def test_paired_tail_shift_and_band():
    from dhlab.desk.study import linear, paired

    loss = np.arange(100.0)
    result = paired({"Joint net": loss, "offset": loss + 2}, 9, 39)
    np.testing.assert_allclose(result["offset"], [2, 2, 2])
    book = np.zeros((1, 4, 4))
    book[0, :3, 1] = [-10, -9, -1]
    book[0, :3, 2] = 2  # Keep the full width throughout this projection test.
    np.testing.assert_allclose(linear({"book": book}, 1, 0, 2).ravel(), [8, 8, 3])


def test_extended_snapshot():
    root = Path(__file__).parents[1] / "site/data"
    data = json.loads((root / "desk.json").read_text())
    assert len(set(map(tuple, data["seeds"]))) == len(data["weights"]) == 20
    for rows in data["cases"].values():
        for r in rows.values():
            assert len(r["test"]) == 19 and len(r["fits"]) == 20
            assert r["params"]["Linear band"][2] > 0
            assert r["training"]["mean"] == pytest.approx(np.mean(r["fits"]))
            for k, (v, lo, hi) in r["ci"].items():
                assert lo <= hi and v == pytest.approx(
                    r["test"][k]["risk"] - r["test"]["Joint net"]["risk"]
                )
            order = r["test"]["Delta + vega"]
            assert 0 <= order["residual"] <= order["partial"]
    for books in data["transfer"].values():
        assert set(books) == set(data["books"]) and len(books) == 6
    b3 = json.loads((root / "b3_svi.json").read_text())
    assert sum(s["weekly"] for s in b3["snapshots"]) >= 100
    for snap in b3["snapshots"]:
        if not snap["slices"]:
            continue
        assert not any(snap["after"].values())
        for sl in snap["slices"]:
            assert sl["hold"] >= 3 and sl["rmse"] >= 0


def test_b3_inversion_and_rejection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from desk_b3 import call, implied

    price = call(100, 98, 0.25, 0.1, 0.27)
    assert implied(price, 100, 98, 0.25, 0.1) == pytest.approx(0.27)
    assert implied(0, 100, 98, 0.25, 0.1) is None


@pytest.mark.parametrize("general", [False, True])
def test_zero_exposure_closes_inventory(general):
    import torch

    from dhlab.desk.study import Joint, linear

    x = torch.ones(2, 5, 6)
    x[:, 1:, 2:5] = 0
    model = Joint(general=general)
    assert torch.all(model(x)[:, 1:] == 0)
    x[:, :, 2:5] = 0
    assert torch.all(model(x) == 0)
    assert not linear({"book": np.zeros((2, 6, 4))}, 0.95, -10, 1).any()


def test_cancelling_options_and_scaling():
    from dhlab.desk.market import LEGS
    from dhlab.desk.study import dataset, linear

    params = calibrate()[0]
    same = np.array([LEGS[0], LEGS[0], LEGS[-1]])
    same[1, 3] *= -1
    zero = dataset("Merton", 30, 71, params, legs=same)
    assert not zero["book"].any()
    assert not linear(zero, 1, -8).any()
    for q in (2, -1):
        a = dataset("GBM", 30, 21, params)
        b = dataset("GBM", 30, 21, params, legs=LEGS * [1, 1, 1, q])
        np.testing.assert_allclose(b["book"], q * a["book"])
        np.testing.assert_allclose(linear(b, 1, 0), q * linear(a, 1, 0))


def test_b3_prices_convex_and_calendar_ordered():
    from dhlab.desk.market import svi

    snaps = json.loads(
        (Path(__file__).parents[1] / "site/data/b3_svi.json").read_text()
    )["snapshots"]
    k = np.linspace(0.6, 1.6, 4001)
    for s in snaps:
        previous = np.zeros_like(k)
        for sl in s["slices"]:
            v = svi(np.log(k), sl["params"])
            assert np.all(v >= previous - 1e-12)
            prices = bs(1, k, 1, np.sqrt(v), 1)[..., 0]
            assert np.diff(prices, 2).min() >= -1e-12
            assert np.diff(prices).max() <= 1e-12
            previous = v


def test_generalist_export_and_audit():
    data = json.loads(
        (Path(__file__).parents[1] / "site/data/transfer_books.json").read_text()
    )
    assert len(data["weights"]) == 20
    for m in MODELS:
        rows = data["markets"][m]
        assert len(rows) == 6
        for name, tests in rows.items():
            if name in ("Calendar", "Butterfly"):
                assert tests["audit"]["intervals"]["Unhedged"][2] < 0
            t = tests["fresh"]
            for k in ["Net delta", "Unhedged"]:
                assert t["intervals"]["againstGeneral"][k][0] == pytest.approx(
                    t["risk"][k] - t["risk"]["General"]
                )


def test_continuity_when_inventory_is_nonzero():
    import torch

    from dhlab.desk.study import Joint, linear

    # The second decision must shed prior inventory even at tiny nonzero risk.
    x = torch.ones(2, 2, 6)
    x[:, 1, 2:5] = torch.tensor([[1e-9] * 3, [-1e-9] * 3])
    for broad in (False, True):
        net = Joint(general=broad)
        with torch.no_grad():
            net.net[-1].bias.fill_(3.0)
        pos = net(x)
        assert (pos[:, 0].abs() > 1).all()
        assert (pos[:, 1].abs() < 2e-6).all()
    book = np.zeros((2, 3, 4))
    book[:, 0, 1] = 100
    book[:, 1, 1] = [1e-9, -1e-9]
    for width in (0, 12):
        assert np.abs(linear({"book": book}, 1, -10, width)[:, 1]).max() < 1e-7


def test_isotonic_weighted_projection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from desk_b3 import isotonic

    values = np.array([[4.0, 0.0, 5.0], [2.0, 2.0, 3.0], [7.0, 4.0, 1.0]])
    out = isotonic(values, [1, 3, 1], np.array([0.0, 1.0, 0.0]))
    np.testing.assert_allclose(out, [[2.5, 1, 3], [2.5, 2, 3], [7, 4, 3]])
    np.testing.assert_allclose(isotonic([0.04, 0.02], [1, 1], 0), [0.03, 0.03])
    with pytest.raises(ValueError):
        isotonic([1, 2], [1, 0], 0)


def test_matched_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from desk_ablation import design

    from dhlab.desk.market import LEGS

    for seed in range(340, 344):
        fixed, mixed = design(seed, False), design(seed, True)
        assert len(fixed) == len(mixed) == 22
        np.testing.assert_array_equal(fixed[0], mixed[0])
        assert all(np.array_equal(legs, LEGS) for legs in fixed[1:])
        assert all(np.any(legs[:-1, 3]) for legs in mixed[1:])


def test_sign_reversal_execution_cost_and_study_exports():
    mid = np.array([[100.0, 102.0, 98.0]])
    u = np.array([[[13.0], [-2.0]]])
    gain, cost, _ = realized(mid, u, 10)
    reverse, fees, _ = realized(mid, -u, 10)
    np.testing.assert_allclose(gain, -reverse)
    np.testing.assert_allclose(cost, fees)
    folder = Path(__file__).parents[1] / "site/data"
    ab = json.loads((folder / "ablation.json").read_text())
    tr = json.loads((folder / "transfer_books.json").read_text())
    assert ab["seeds"] == tr["seeds"]
    for m, rows in tr["markets"].items():
        for name, tests in rows.items():
            assert len(ab["markets"][m][name]) == 4
            for key in ["fresh", "inverse"]:
                t = tests[key]
                assert t["cost"]["Unhedged"] == 0
                assert set(t["cost"]) == set(t["risk"])
                assert min(t["cost"].values()) >= 0
                assert t["intervals"]["againstGeneral"]["Net delta"][
                    0
                ] == pytest.approx(t["risk"]["Net delta"] - t["risk"]["General"])


def test_block_cash_and_selection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from desk_history import cash_loss, choose

    low = ("A", 15, 100)
    high = ("B", 15, 103)
    chain = {low: (1, 1.1, 8), high: (0.5, 0.6, 7)}
    assert choose(chain, 100, {15: 15}, 0) == (low, high)
    assert choose({**chain, low: (1, 1.1, 4)}, 100, {15: 15}, 0) is None
    # Initial credit funds two shares at 101. Sale at 99 costs four over the roundtrip.
    quotes = [(100, 99, 101)] * 11
    assert cash_loss([2] * 10, quotes, [1.0] * 11, 202, 202) == pytest.approx((4, 4))
    quotes[1] = (100, 0, 0)
    assert cash_loss([2, 4] + [2] * 8, quotes, [1.0] * 11, 202, 202) == pytest.approx(
        (4, 4)
    )
    assert cash_loss([0] * 10, quotes, [1.01] + [1.0] * 10, 100, 101) == pytest.approx(
        (0, 0)
    )


def test_conditional_bootstrap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from dhlab.desk.inference import contrast, draws

    series = np.arange(1, 101, dtype=float)
    b = draws({"a": series, "b": series * 0.75}, 12, 35)
    np.testing.assert_allclose(contrast({"a": 100, "b": 75}, b, "a", "b"), [25] * 3)


def test_generalist_and_scaled_exports():
    root = Path(__file__).parents[1] / "site/data"
    scaled = json.loads((root / "scaled.json").read_text())
    for market in MODELS:
        for row in scaled[market].values():
            for sample in ("standard", "inverse"):
                v = row[sample]
                assert 0.5 <= v["a"] <= 1.5
                scores = v["scores"]
                assert v["gap"][0] == pytest.approx(
                    scores["Scaled"]["risk"] - scores["General"]["risk"]
                )
    hist = json.loads((root / "desk_history.json").read_text())
    assert hist["selected"] == hist["entries"] + hist["missing"]
    assert hist["tailCount"] == (hist["entries"] + 19) // 20
    for r in hist["blocks"].values():
        assert r["Delta"]["gap"][0] == pytest.approx(
            r["Delta"]["risk"] - r["General"]["risk"]
        )


def test_effect_sizes():
    root = Path(__file__).parents[1] / "site/data"
    effects = json.loads((root / "effects.json").read_text())
    scores = json.loads((root / "ablation.json").read_text())["markets"]
    for key, (a, b) in effects["pairs"].items():
        values = [
            100 * (1 - r[b]["risk"] / r[a]["risk"])
            for books in scores.values()
            for r in books.values()
        ]
        summary = effects["summary"][key]
        assert summary["median"][0] == pytest.approx(np.median(values))
        assert summary["worst"] == pytest.approx(min(values))


def test_flex_surface_and_reference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from desk_b3 import components
    from desk_pipeline import reference

    x = np.linspace(-0.2, 0.2, 4001)
    snapshots = json.loads(
        (Path(__file__).parents[1] / "site/data/b3_svi.json").read_text()
    )["snapshots"]
    for date in snapshots:
        previous = np.zeros_like(x)
        for sl in date["slices"]:
            a = date["alpha"]
            v, d, dd = (1 - a) * components(sl["params"], x) + a * components(
                sl["rawParams"], x
            )
            assert (v >= previous - 1e-10).all()
            assert (
                np.min((1 - x * d / (2 * v)) ** 2 - d * d * (1 / v + 0.25) / 4 + dd / 2)
                >= -1e-10
            )
            previous = v
    for side in (-1, 1):
        args = (
            np.array([90.0, 100.0, 105.0]),
            100,
            0.2,
            np.array([0.2, 0.25, 0.3]),
            side,
        )
        np.testing.assert_allclose(reference(*args), bs(*args), atol=1e-10)


def test_b3_actual_feedback_and_purge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from desk_history import band, feedback, pick

    class Add:
        def step(self, x, held):
            return held + x[:, 0]

    quotes = [(100, 99, 101), (100, 0, 0), (100, 99, 101)]
    signals = [[1.4], [10.0], [1.4]]
    assert feedback(signals, [Add()], quotes) == pytest.approx([1.4, 1.4, 2.8])
    assert feedback(signals, [Add()], quotes, whole=True) == [1, 1, 2]
    assert band([2, 10, 4], quotes, 1, 1) == [1, 1, 3]
    grid = [(1, 0), (1, 1)]
    past = {"end": 9, "candidates": {grid[0]: (1,), grid[1]: (0,)}}
    late = {"end": 10, "candidates": {grid[0]: (0,), grid[1]: (100,)}}
    assert pick([past] * 59 + [late], 10, grid) == grid[0]
    assert pick([past] * 60 + [late], 10, grid) == grid[1]
    assert pick([past] * 60 + [late], 11, grid) == grid[0]


def test_research_samples():
    root = Path(__file__).parents[1] / "site/data"
    hist = json.loads((root / "desk_history.json").read_text())
    d = hist["diagnostics"]
    assert sum(v["General"] for v in d["expiries"].values()) == hist["tailCount"]
    assert d["timelyN"] + hist["delayed"] == hist["entries"]
    assert hist["walk"]["n"] <= hist["entries"] - 60
    for r in hist["walk"]["blocks"].values():
        for item in r.values():
            assert item["gap"][0] == pytest.approx(item["risk"] - r["General"]["risk"])
    runs = json.loads((root / "retrain.json").read_text())
    caps = json.loads((root / "budget.json").read_text())
    for m in MODELS:
        for name, row in runs[m].items():
            assert len(row["gaps"]) == 6
            assert row["joint"][0] == pytest.approx(np.mean(row["gaps"]))
            for side in ("standard", "inverse"):
                for level in ("50", "75", "100"):
                    x = caps[m][name][side][level]
                    assert (
                        max(x[k]["validation"] for k in ("Delta", "General"))
                        <= x["cap"]
                    )
                    assert x["gap"][0] == pytest.approx(
                        x["Delta"]["risk"] - x["General"]["risk"]
                    )
                    assert x["Band"]["validation"] <= x["cap"]
                    assert x["bandGap"][0] == pytest.approx(
                        x["Band"]["risk"] - x["General"]["risk"]
                    )
                    assert x["bandGap"][1] <= x["bandGap"][2]
    for level, wins in [("50", 5), ("75", 22), ("100", 19)]:
        assert (
            sum(
                side[level]["bandGap"][0] > 0
                for books in caps.values()
                for signs in books.values()
                for side in signs.values()
            )
            == wins
        )
    common = hist["minimum"]["200"]
    for panel in hist["rolling"].values():
        assert (panel["n"], panel["first"]) == (common["n"], common["first"])
        for b, stats in panel["blocks"].items():
            for k in ("Delta", "General"):
                assert stats[k] == common["blocks"][b][k]


def test_exact_tail_mass():
    from dhlab.desk.inference import tail_conventions

    assert tail_conventions([2] * 20 + [23]) == pytest.approx(
        {"floor": 23, "ceil": 12.5, "fractional": 22}
    )
    assert set(tail_conventions(range(20)).values()) == {19}
    assert set(tail_conventions([5]).values()) == {5}


def test_window_uses_only_eligible_history():
    from dhlab.desk.calibration import pick

    keys = [(1, 0), (1, 1)]
    rows = [
        {"end": end, "candidates": {keys[0]: (a,), keys[1]: (b,)}}
        for end, a, b in [(1, 0, 8), (5, 0, 10), (3, 3, 0)]
    ]
    assert pick(rows, 5, keys, 1) == keys[1]
    assert pick(rows, 5, keys, 2) == keys[0]
    with pytest.raises(ValueError):
        pick(rows, 5, keys, 3)


def test_budget_constraint():
    from dhlab.desk.budget import select

    assert select(
        {
            (1, 0): {"cost": 3, "risk": 1},
            (1, 2): {"cost": 2, "risk": 2},
            (0, 0): {"cost": 0, "risk": 3},
        },
        2,
    ) == (1, 2)


@pytest.mark.parametrize(
    "level,widths,expected,changes",
    [
        ("50", 27, [(31, 26, 7, 4, 25), (30, 27, 8, 6, 22)], 3),
        ("75", 25, [(14, 10, 4, 11, 21), (17, 13, 5, 9, 22)], 3),
        ("100", 9, [(17, 5, 1, 14, 21), (15, 3, 1, 16, 19)], 4),
    ],
)
def test_frozen_budget_retest(level, widths, expected, changes):
    root = Path(__file__).parents[1] / "site/data"
    original = json.loads((root / "budget.json").read_text())
    new = json.loads((root / "retest.json").read_text())
    assert new["paths"] == 20000 and len(set(new["seeds"].values())) == 3
    keys = [(m, b, s) for m in original for b in original[m] for s in original[m][b]]
    assert len(keys) == 36
    width = np.array([original[m][b][s][level]["Band"]["width"] for m, b, s in keys])
    assert (width > 0).sum() == widths
    wins = []
    for group, counts in zip((original, new["markets"]), expected, strict=True):
        rows = [group[m][b][s][level] for m, b, s in keys]
        risk, cost = [
            np.array([r["Band"][k] - r["General"][k] for r in rows])
            for k in ("risk", "cost")
        ]
        wins.append(risk < 0)
        assert (
            (risk < 0).sum(),
            ((width > 0) & (risk < 0)).sum(),
            ((risk < 0) & (cost < 0)).sum(),
            ((risk > 0) & (cost > 0)).sum(),
            (risk * cost < 0).sum(),
        ) == counts
        for r in rows:
            if r.get("Band", {}).get("width") == 0:
                assert r["Band"]["risk"] == pytest.approx(r["Delta"]["risk"])
    assert (wins[0] != wins[1]).sum() == changes


@pytest.mark.parametrize(
    "level,positive,medians,uncertain,changes",
    [
        ("50", 27, (0.50, 1.00), 5, 3),
        ("75", 25, (0.75, 1.00), 4, 3),
        ("100", 9, (1.00, 1.10), 4, 4),
    ],
)
def test_budget_targets_and_ranking_changes(
    level, positive, medians, uncertain, changes
):
    root = Path(__file__).parents[1] / "site/data"
    original = json.loads((root / "budget.json").read_text())
    fresh = json.loads((root / "retest.json").read_text())["markets"]
    sizes = []
    intervals = []
    flips = []
    for market, books in original.items():
        for book, signs in books.items():
            for sign, levels in signs.items():
                row = levels[level]
                test = fresh[market][book][sign][level]
                if row["Band"]["width"] > 0:
                    sizes.append((row["Delta"]["a"], row["Band"]["a"]))
                gap, lo, hi = row["bandGap"]
                assert gap == pytest.approx(
                    row["Band"]["risk"] - row["General"]["risk"]
                )
                intervals.append(lo <= 0 <= hi)
                flips.append(gap * (test["Band"]["risk"] - test["General"]["risk"]) < 0)
    assert len(sizes) == positive and all(b > a for a, b in sizes)
    assert np.median(sizes, axis=0) == pytest.approx(medians)
    assert len(intervals) == 36 and sum(intervals) == uncertain
    assert sum(flips) == changes and not np.any(
        np.asarray(flips) & ~np.asarray(intervals)
    )


@pytest.fixture
def budget_groups():
    root = Path(__file__).parents[1] / "site/data"
    original = json.loads((root / "budget.json").read_text())
    fresh = json.loads((root / "retest.json").read_text())["markets"]
    groups = {}
    for market, books in original.items():
        for book, signs in books.items():
            for sign, levels in signs.items():
                for cap, row in levels.items():
                    rule = row["Band"]
                    key = (
                        market,
                        book,
                        sign,
                        rule["a"],
                        rule["width"],
                        row["General"]["a"],
                    )
                    groups.setdefault(key, set()).add(cap)
    return original, fresh, groups


def test_repeated_budget_settings(budget_groups):
    original, fresh, groups = budget_groups
    assert len(groups) == 104
    assert sum(map(len, groups.values())) == 108
    repeated = {key for key, caps in groups.items() if len(caps) > 1}
    assert repeated == {
        ("Merton", "Iron condor", "standard", 0.90, 1, 0.85),
        ("Merton", "Butterfly", "standard", 1.10, 1, 0.90),
        ("Merton", "Half size", "standard", 0.75, 0, 0.85),
        ("Merton", "Double size", "standard", 0.75, 0, 0.80),
    }
    for key in repeated:
        assert groups[key] == {"75", "100"}
        market, book, sign = key[:3]
        for sample in (original, fresh):
            pair = sample[market][book][sign]
            for policy in ("Band", "General"):
                for metric in ("risk", "cost"):
                    assert pair["75"][policy][metric] == pair["100"][policy][metric]


@pytest.mark.parametrize(
    "unique,expected",
    [
        (False, [(46, 29, 12, 67), (46, 31, 14, 63)]),
        (True, [(42, 27, 12, 65), (42, 29, 14, 61)]),
    ],
)
def test_budget_sensitivity(budget_groups, unique, expected):
    """Count each optional-band matchup once or keep every budget scenario."""
    original, fresh, groups = budget_groups
    cases = [
        (key[:3], cap)
        for key, caps in groups.items()
        for cap in ([min(caps, key=int)] if unique else caps)
    ]
    winners = []
    for sample, counts in zip((original, fresh), expected, strict=True):
        rows = [sample[m][b][s][cap] for (m, b, s), cap in cases]
        risk, cost = [
            np.array([r["Band"][metric] - r["General"][metric] for r in rows])
            for metric in ("risk", "cost")
        ]
        winners.append(risk > 0)
        assert (
            (risk > 0).sum(),
            ((risk > 0) & (cost > 0)).sum(),
            ((risk < 0) & (cost < 0)).sum(),
            (risk * cost < 0).sum(),
        ) == counts
        assert (risk < 0).sum() == 62
    assert np.count_nonzero(winners[0] != winners[1]) == 10
