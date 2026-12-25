"""The browser engine (site/js/engine.js) must agree with the Python study."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from dhlab.export import net_to_dict
from dhlab.hedgers import BandNet, BSDelta, Leland, WhalleyWilmott, rollout
from dhlab.markets import MATURITY, MODELS, Market
from dhlab.metrics import hedge_pl, summarize

ROOT = Path(__file__).resolve().parents[1]
ENGINE = (ROOT / "site" / "js" / "engine.js").as_uri()
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run_node(script: str, payload: dict) -> dict:
    code = f"import * as E from '{ENGINE}';\nconst P = {json.dumps(payload)};\n{script}"
    out = subprocess.run(["node", "--input-type=module", "-"], input=code, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_exported_band_matches_torch():
    torch.manual_seed(1)
    net = BandNet()
    with torch.no_grad():  # make the outputs non-trivial
        for p in net.parameters():
            p.add_(0.3 * torch.randn_like(p))
    lm = torch.linspace(-0.15, 0.15, 13).double()
    tau = torch.linspace(0.004, MATURITY, 13).double()
    vol = torch.linspace(0.15, 0.35, 13).double()
    cost = torch.linspace(0.0, 0.003, 13).double()
    with torch.no_grad():
        lo, hi = net.double().band(lm, tau, vol, cost)
    js = run_node(
        "console.log(JSON.stringify(P.x.map(([a,b,c,d]) => E.nnBand(P.net, a, b, c, d))));",
        {"net": net_to_dict(net.float()), "x": torch.stack([lm, tau, vol, cost], 1).tolist()},
    )
    js = torch.tensor(js, dtype=torch.float64)
    assert torch.allclose(js[:, 0], lo, atol=2e-5)
    assert torch.allclose(js[:, 1], hi, atol=2e-5)


@pytest.mark.parametrize("model", MODELS)
def test_js_simulator_matches_pfhedge_moments(model):
    n = 40_000
    js = run_node(
        """const n = P.n, T = 31, s = E.simulate(P.model, 0.25, n, 11);
let m = 0, v = 0, q = 0; const r = [];
for (let i = 0; i < n; i++) { const x = Math.log(s[i*T+30]/100); r.push(x); m += s[i*T+30]; }
m /= n; const mu = r.reduce((a,b)=>a+b,0)/n; for (const x of r) { v += (x-mu)**2; q += (x-mu)**4; }
v /= n; q /= n;
console.log(JSON.stringify({mean: m, vol: Math.sqrt(v/(30/250)), kurt: q/(v*v)}));""",
        {"n": n, "model": model},
    )
    spot = Market(model, 0.25).simulate(n, generator_seed=11)
    r = (spot[:, -1] / 100).log()
    py_vol = r.std().item() / math.sqrt(MATURITY)
    py_kurt = (((r - r.mean()) ** 4).mean() / r.var(unbiased=False) ** 2).item()
    assert js["mean"] == pytest.approx(spot[:, -1].mean().item(), abs=0.15)
    assert js["vol"] == pytest.approx(py_vol, rel=0.03)
    assert js["kurt"] == pytest.approx(py_kurt, rel=0.15)


def test_js_hedgers_match_python_metrics():
    n, cost = 40_000, 0.001
    js = run_node(
        """const s = E.simulate('gbm', 0.2, P.n, 5); const out = {};
for (const k of ['delta','leland','ww']) { const r = E.runHedger(E.HEDGERS[k](), s, P.n, 0.2, P.cost); out[k] = E.summarize(r.pl, r.turnover); }
console.log(JSON.stringify(out));""",
        {"n": n, "cost": cost},
    )
    spot = Market("gbm", 0.2).simulate(n, generator_seed=5)
    for name, h in {"delta": BSDelta(), "leland": Leland(), "ww": WhalleyWilmott()}.items():
        u = rollout(h, spot, 0.2, cost)
        py = summarize(hedge_pl(spot, u, cost), u, spot, cost)
        assert js[name]["price"] == pytest.approx(py["price"], rel=0.02)
        assert js[name]["std"] == pytest.approx(py["std"], rel=0.04)
        assert js[name]["turnover"] == pytest.approx(py["turnover"], rel=0.02)


@pytest.mark.parametrize("use_rv,shift,product", [(True, True, "call"), (False, True, "call"), (False, False, "spread")])
def test_js_runs_extension_networks_path_by_path(use_rv, shift, product):
    """Same spot paths in, same positions and P&L out, for the rv / shifted / spread networks."""
    from dhlab.markets import PRODUCTS

    torch.manual_seed(4)
    net = BandNet(use_rv=use_rv, shift=shift, product=PRODUCTS[product])
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.3 * torch.randn_like(p))
    spot = Market("merton", 0.25).simulate(300, generator_seed=8).double()
    cost, quote = 0.002, 0.2
    with torch.no_grad():
        u = rollout(net.double(), spot, quote, cost)
        pl = hedge_pl(spot, u, cost, PRODUCTS[product])
    js = run_node(
        """const T = 31, n = P.spot.length, s = new Float64Array(n * T);
P.spot.forEach((row, i) => row.forEach((v, t) => (s[i * T + t] = v)));
const r = E.runHedger(E.HEDGERS.nn(P.net), s, n, P.quote, P.cost, E.PRODUCTS[P.net.product]);
console.log(JSON.stringify({ pl: Array.from(r.pl), unit: Array.from(r.unit) }));""",
        {"net": net_to_dict(net.float()), "spot": spot.tolist(), "quote": quote, "cost": cost},
    )
    assert torch.allclose(torch.tensor(js["unit"], dtype=torch.float64).view(300, 31), u, atol=5e-5)
    assert torch.allclose(torch.tensor(js["pl"], dtype=torch.float64), pl, atol=5e-4)


def test_js_distilled_rule_matches_python():
    from dhlab.hedgers import DistilledBand

    rule = {"up": [-1.236, 0.852, -0.564], "lo": [-1.482, 0.858, 0.582]}
    spot = Market("gbm", 0.2).simulate(300, generator_seed=9).double()
    cost = 0.002
    with torch.no_grad():
        u = rollout(DistilledBand(rule["up"], rule["lo"]), spot, 0.2, cost)
        pl = hedge_pl(spot, u, cost)
    js = run_node(
        """const T = 31, n = P.spot.length, s = new Float64Array(n * T);
P.spot.forEach((row, i) => row.forEach((v, t) => (s[i * T + t] = v)));
const r = E.runHedger(E.HEDGERS.rule(P.rule), s, n, 0.2, P.cost);
console.log(JSON.stringify({ pl: Array.from(r.pl), unit: Array.from(r.unit) }));""",
        {"rule": rule, "spot": spot.tolist(), "cost": cost},
    )
    assert torch.allclose(torch.tensor(js["unit"], dtype=torch.float64).view(300, 31), u, atol=5e-5)
    assert torch.allclose(torch.tensor(js["pl"], dtype=torch.float64), pl, atol=5e-4)


def test_own_prices_panel_matches_the_walkforward_scoring():
    """The site's price-file panel gives the same numbers as dhlab.walkforward on the same prices."""
    from dhlab import realdata, walkforward as wf
    from dhlab.diagnostics import Capped
    from dhlab.metrics import _STATS, entropic  # the study's CVaR: the worst floor(5% of n) windows

    gen = torch.Generator().manual_seed(3)
    vol = 0.012 * torch.exp(0.8 * torch.sin(torch.arange(400) / 40))  # quotes on both sides of the 5% floor and in the middle
    vol[:60] = 0.001
    close = (100 * torch.exp(torch.cumsum(vol * torch.randn(400, generator=gen), 0))).double()
    dates = [f"{2000 + i // 336}-{1 + i % 336 // 28:02d}-{1 + i % 28:02d}" for i in range(400)]
    spot, quote, _ = realdata.windows(dates, close)
    quote = quote.clamp(*wf.VOL_WIDE)
    picks = [("delta", 0.0), ("delta_rv", 0.0), ("ww", 0.7), ("ww_rv", 1.4)]
    hedgers = [wf.classical(*c, quote) for c in picks] + [wf.load("wide", 0), wf.load("hist", 0, "2010"), Capped(wf.load("limit", 0, "2010"))]
    js = run_node(
        f"""const O = await import('{(ROOT / "site" / "js" / "owndata.js").as_uri()}');
        const w = O.windowsOf(P), make = [...P.picks.map(O.classical), ...P.nets.map((n, i) => () => (i === 2 ? E.HEDGERS.limited(n) : E.HEDGERS.nn(n)))];
        console.log(JSON.stringify(make.map((m) => O.runWindows(w, m, 0.001))));""",
        {"dates": dates, "close": close.tolist(), "picks": picks, "nets": [net_to_dict(getattr(h, "inner", h)) for h in hedgers[4:]]},
    )
    for h, got in zip(hedgers, js):
        with torch.no_grad():
            pl, tv = wf.score_pl(h, spot, quote, 0.001)
        assert got["price"] == pytest.approx(entropic(pl).item(), abs=2e-3)
        assert got["cvar95"] == pytest.approx(_STATS["cvar95"](pl).item(), abs=5e-3)
        assert got["turnover"] == pytest.approx(tv.mean().item(), abs=2e-3)
