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
