// Renders the research note from results.json (written by `python -m dhlab.study`).
import { drawChart, legend } from "./charts.js";
import { bsDelta, bsPrice, nnBand, wwWidth, DT } from "./engine.js";

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const f = (x, d = 2) => (x >= 0 ? "" : "−") + Math.abs(x).toFixed(d);
const bp = (c) => Math.round(c * 1e4);
const MODEL = { gbm: "GBM", merton: "Merton jumps", heston: "Heston" };
// "saved" = WW price − NN price (positive: the network is cheaper / less risky)
const saved = (d) => ({ v: -d[0], lo: -d[2], hi: -d[1] });
const sig = (s) => (s.lo > 0 ? 1 : s.hi < 0 ? -1 : 0);
const ciTxt = (s, d = 2) => `${f(s.v, d)} [${f(s.lo, d)}, ${f(s.hi, d)}]`;

export function renderNote(el, R, nets) {
  const im = R.in_model, cross = R.cross, wv = R.wrong_vol;
  const at = (m, c) => im.find((r) => r.model === m && Math.abs(r.cost - c) < 1e-9);
  const cx = (t, e) => cross.find((r) => r.train === t && r.eval === e);
  const wvAt = (m, v) => wv.find((r) => r.model === m && Math.abs(r.true_vol - v) < 1e-9);
  const costs = R.config.costs, n = R.config.n_paths.toLocaleString("en-US");

  const winsIn = im.filter((r) => r.cost > 0 && sig(saved(r.diff.nn_minus_ww_entropic)) === 1).length;
  const totalIn = im.filter((r) => r.cost > 0).length;
  const g10 = at("gbm", 0.001), h10 = at("heston", 0.001), m10 = at("merton", 0.001);
  const pct = (r) => (100 * (r.hedgers.ww.price - r.hedgers.nn.price)) / r.hedgers.ww.price;
  const mg = cx("merton", "gbm"), gm = cx("gbm", "merton"), gh = cx("gbm", "heston"), hm = cx("heston", "merton"), hg = cx("heston", "gbm");
  const wvg = wvAt("gbm", 0.3), wvh = wvAt("heston", 0.3);
  const seedAgree = (row) => row.seeds.filter((s) => sig(saved(s.minus_ww_entropic)) === sig(saved(row.minus_ww_entropic))).length;
  const worse = saved(mg.minus_ww_entropic);

  el.innerHTML = `
  <p>Each number below compares hedgers on the same ${n} simulated paths, so differences are paired.
  Brackets are 95% bootstrap intervals (${R.config.n_boot} resamples). The headline metric is the <em>indifference price</em>:
  the premium a dealer with exponential utility (risk aversion 1) would need to sell the call, i.e. the entropic risk of the
  hedged P&amp;L. It counts the average loss, transaction costs and tail risk together. Lower is better.</p>

  <div class="finding"><strong>1 · In its own world, the network beats both classical hedges.</strong>
  <p>With costs, the neural band is cheaper than Whalley-Wilmott in ${winsIn} of ${totalIn} (model, cost) cells, with intervals that exclude zero.
  At 10 bp it saves ${pct(g10).toFixed(1)}% of the price under GBM and ${pct(h10).toFixed(1)}% under Heston. Under jumps the saving looks huge
  (${pct(m10).toFixed(0)}%), but that figure is driven by crash paths. On CVaR 95, which is less tail-dominated, it is a still-solid
  ${f(m10.hedgers.ww.cvar95 - m10.hedgers.nn.cvar95)} (${(100 * (m10.hedgers.ww.cvar95 - m10.hedgers.nn.cvar95) / m10.hedgers.ww.cvar95).toFixed(0)}%).
  With no costs and GBM it matches the delta hedge (${f(at("gbm", 0).hedgers.nn.price, 3)} vs ${f(at("gbm", 0).hedgers.delta.price, 3)}), as theory says it should.</p></div>

  <div class="finding"><strong>2 · Trained on GBM, it carries over to stochastic vol but not to jumps. Trained on Heston, it is the most robust.</strong>
  <p>The GBM-trained network still beats WW on Heston paths (saves ${ciTxt(saved(gh.minus_ww_entropic), 3)}). On jump paths its edge is no longer
  distinguishable from zero (${ciTxt(saved(gm.minus_ww_entropic), 2)}), and it is ${f(gm.minus_oracle_entropic[0], 2)} more expensive than a network trained on jumps.
  The Heston-trained network is the best compromise. It beats WW on jumps (${ciTxt(saved(hm.minus_ww_entropic), 2)}) and gives up only
  ${f(-saved(hg.minus_ww_entropic).v, 3)} on GBM paths.</p></div>

  <div class="finding"><strong>3 · Trained on jumps, it breaks in calm markets.</strong>
  <p>This is where the network fails. The jump-trained network on GBM paths is <em>worse</em> than WW by ${f(-worse.v, 3)}
  [${f(-worse.hi, 3)}, ${f(-worse.lo, 3)}] in price and by ${f(mg.minus_ww_cvar95[0], 2)} in CVaR 95.
  It trades less than the GBM-trained network on the same paths (turnover ${f(mg.nn.turnover)} vs ${f(cx("gbm", "gbm").nn.turnover)} shares)
  and, in the money, holds up to about 0.2 shares <em>less</em> than delta (see the band chart below). With jumps skewed downward, that under-hedge is cheap crash insurance; in a calm market it is pure tracking error. ${seedAgree(mg)} of ${mg.seeds.length} training seeds show it.</p></div>

  <div class="finding"><strong>4 · A wrong vol level hurts every hedger, and the network stays ahead.</strong>
  <p>When all hedgers think vol is 20% but it is really 30%, the network keeps beating WW (by ${ciTxt(saved(wvg.nn_minus_ww_entropic))} under GBM,
  ${ciTxt(saved(wvh.nn_minus_ww_entropic))} under Heston). Misspecifying the level costs it ${f(wvg.hedgers.nn.price - wvg.hedgers.nn_informed.price)}
  compared with being told the true vol, but that costs WW even more.</p></div>

  <h3>Price vs transaction cost</h3>
  <figure>
    <div class="seg" id="f1-model" role="group" aria-label="Model for figure 1" style="max-width:360px;margin-bottom:10px">
      <button data-v="gbm" aria-pressed="true">GBM</button><button data-v="merton" aria-pressed="false">Jumps</button><button data-v="heston" aria-pressed="false">Heston</button>
    </div>
    <canvas id="f1"></canvas><div class="legend" id="f1-legend"></div>
    <figcaption>Indifference price (entropic, a = 1) of a 30-day ATM call, S = K = 100, vol level 20%, with 95% CIs. Same paths at every cost level.
    The Black-Scholes price is ${f(bsPrice(0.2), 3)}; everything above it is the price of hedging error, costs and risk.</figcaption>
  </figure>

  <h3>How much the network saves</h3>
  <figure>
    <div class="small-multiples">
      <div><p class="chart-title">GBM</p><canvas id="f2-gbm"></canvas></div>
      <div><p class="chart-title">Heston</p><canvas id="f2-heston"></canvas></div>
      <div><p class="chart-title">Merton jumps</p><canvas id="f2-merton"></canvas></div>
    </div>
    <figcaption>WW price minus network price (y) against transaction cost in bp (x), with paired 95% CIs. Above zero, the network is better.
    Note the different scales. The jump model is far noisier because entropic risk there is driven by a handful of crash paths.</figcaption>
  </figure>
  <div class="scroll"><table id="t1"></table></div>

  <h3>Misspecification: train on one world, hedge in another</h3>
  <p>Each network is evaluated on paths from every model at 10 bp. Cells show the price saved against Whalley-Wilmott, which needs no training,
  so it is equally (mis)specified everywhere. Green: the network is significantly better. Red: significantly worse. Grey: can't tell.</p>
  <div class="scroll"><table class="matrix" id="t2"></table></div>
  <figcaption style="margin-bottom:24px">Rows: model the network was trained on. Columns: model generating the test paths. Below each cell: 95% CI, and how many of
  ${R.config.seeds.length} independently trained seeds point the same way (same significance and sign).</figcaption>

  <h3>Misspecified vol level</h3>
  <figure>
    <canvas id="f3"></canvas><div class="legend" id="f3-legend"></div>
    <figcaption>Every hedger uses 20% vol while the true level varies (10 bp cost). Solid with CIs: WW price minus the network's price.
    Dashed: how much cheaper the network would be if it were told the true vol.</figcaption>
  </figure>

  <h3>What the network learned</h3>
  <figure>
    <canvas id="f4"></canvas><div class="legend" id="f4-legend"></div>
    <figcaption>No-trade band edges relative to the BS delta, 15 trading days to expiry, 10 bp cost, 20% vol, computed in your browser from the exported weights.
    Whalley-Wilmott's band is symmetric by construction. The learned bands are not. Out of the money they only allow holding <em>more</em> than delta, and in the money only <em>less</em>. The jump-trained network (dashed red) pushes the in-the-money under-hedge furthest.</figcaption>
  </figure>

  <h2 id="method">Method</h2>
  <ul>
    <li><strong>Contract.</strong> The dealer is short one European call, S₀ = K = 100, 30 trading days (dt = 1/250), and rebalances daily.
    P&amp;L = Σ δₜ(Sₜ₊₁ − Sₜ) − c Σ |δₜ − δₜ₋₁| Sₜ − (S_T − K)⁺, the convention of <code>pfhedge.nn.functional.pl</code>.</li>
    <li><strong>Markets</strong> (pfhedge generators), all with the same 20% total vol: GBM; Merton jump-diffusion with 8 jumps a year,
    log-jump size N(−2%, 4%²) and diffusive vol set so total variance matches; Heston with v₀ = θ = 0.04, κ = 1.5, ξ = 0.5, ρ = −0.7 (Andersen QE).</li>
    <li><strong>Hedgers</strong> see only spot, time to maturity, a quoted vol and the cost rate. Nobody observes the Heston variance or the jumps.
    BS delta rebalances every day. Whalley-Wilmott keeps the position inside delta ± (3cΓ²S/2a)^⅓.
    The network is a no-transaction band network (Imaki et al., 2021): a 3×32 ReLU MLP outputs the lower and upper distance of a band around delta.</li>
    <li><strong>Training.</strong> One network per market model, conditioned on (cost, vol) so a single network covers the sliders:
    each step draws 8 conditions (cost 0 with probability 0.15, else uniform up to 30 bp; vol uniform 15–35%) with 1,024 paths each,
    and minimises the mean entropic risk with Adam (2,000 steps, cosine schedule). Three seeds per model.</li>
    <li><strong>Evaluation.</strong> ${n} fresh paths per scenario, with seeds disjoint from training. Paired percentile bootstrap for differences.
    Seed robustness is reported for the network's results.</li>
  </ul>

  <h2 id="limits">Limitations</h2>
  <ul>
    <li>One contract (ATM, 30 days), daily rebalancing, a single risk aversion. A larger risk aversion makes the tails, and so jumps, matter more.</li>
    <li>Entropic risk under jumps is dominated by a few extreme paths. Its CIs are wide and skewed, so read the CVaR columns alongside it.</li>
    <li>WW is an asymptotic small-cost result for exponential utility under GBM. At 30 bp it is well outside the regime it was derived for.</li>
    <li>The browser lab uses a JavaScript port of pfhedge's samplers with a different RNG. Its numbers match the Python study statistically
    (tested), not path for path.</li>
    <li>All dynamics are simulated. Nothing here is calibrated to a real market.</li>
  </ul>

  <h2 id="reproduce">Reproduce</h2>
  <pre>python -m venv .venv &amp;&amp; .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m dhlab.train      # 3 models × 3 seeds
.venv/bin/python -m dhlab.study      # writes results/results.json
.venv/bin/python -m dhlab.export     # weights + results → site/data
.venv/bin/pytest                     # incl. JS-vs-Python parity tests (needs node)</pre>
  `;

  const draw = () => {
    const C = { delta: css("--delta"), ww: css("--ww"), nn: css("--nn"), gbm: css("--accent"), merton: css("--bad"), heston: css("--nn") };
    const x = costs.map(bp);
    const m = el.querySelector("#f1-model [aria-pressed=true]").dataset.v;
    const rows = costs.map((c) => at(m, c));
    const off = { delta: -0.5, ww: 0, nn: 0.5 };
    drawChart(el.querySelector("#f1"), {
      series: ["delta", "ww", "nn"].map((k) => ({ x: x.map((v) => v + off[k]), y: rows.map((r) => r.hedgers[k].price), color: C[k], width: 1.5 })),
      errors: ["delta", "ww", "nn"].map((k) => ({ x: x.map((v) => v + off[k]), y: rows.map((r) => r.hedgers[k].price), lo: rows.map((r) => r.hedgers[k].price_ci[0]), hi: rows.map((r) => r.hedgers[k].price_ci[1]), color: C[k] })),
      xLabel: "transaction cost (bp)", yLabel: "indifference price", xTicks: x, xPad: 0.04, yFmt: (v) => v.toFixed(1),
    });
    legend(el.querySelector("#f1-legend"), [{ label: "BS delta", color: C.delta }, { label: "Whalley-Wilmott", color: C.ww }, { label: "Neural band", color: C.nn }]);

    for (const mm of ["gbm", "heston", "merton"]) {
      const sv = costs.map((c) => saved(at(mm, c).diff.nn_minus_ww_entropic));
      drawChart(el.querySelector("#f2-" + mm), {
        errors: [{ x, y: sv.map((q) => q.v), lo: sv.map((q) => q.lo), hi: sv.map((q) => q.hi), color: C[mm] }],
        series: [{ x, y: sv.map((q) => q.v), color: C[mm], width: 1, dash: [3, 3] }],
        xTicks: x, zeroLine: true, xPad: 0.06, height: 190, yFmt: (v) => (Math.abs(v) < 1 ? v.toFixed(2) : v.toFixed(1)),
      });
    }

    const vols = R.config.true_vols, pv = vols.map((v) => Math.round(v * 100));
    const sh = (mm) => (mm === "gbm" ? -0.3 : 0.3);
    drawChart(el.querySelector("#f3"), {
      errors: ["gbm", "heston"].map((mm) => {
        const s = vols.map((v) => saved(wvAt(mm, v).nn_minus_ww_entropic));
        return { x: pv.map((p) => p + sh(mm)), y: s.map((q) => q.v), lo: s.map((q) => q.lo), hi: s.map((q) => q.hi), color: C[mm] };
      }),
      series: ["gbm", "heston"].flatMap((mm) => [
        { x: pv.map((p) => p + sh(mm)), y: vols.map((v) => saved(wvAt(mm, v).nn_minus_ww_entropic).v), color: C[mm], width: 1.5 },
        { x: pv, y: vols.map((v) => wvAt(mm, v).hedgers.nn.price - wvAt(mm, v).hedgers.nn_informed.price), color: C[mm], width: 1.5, dash: [5, 4] },
      ]),
      xLabel: "true vol (%), hedgers assume 20%", yLabel: "price difference", xTicks: pv, xPad: 0.04, zeroLine: true, yFmt: (v) => v.toFixed(1),
      vlines: [{ x: 20, color: css("--muted") }],
    });
    legend(el.querySelector("#f3-legend"), [
      { label: "GBM: saved vs WW", color: C.gbm }, { label: "Heston: saved vs WW", color: C.heston },
      { label: "dashed: cost of not knowing vol", color: css("--muted"), dash: true },
    ]);

    const tau = 15 * DT, cost = 0.001, vol = 0.2, mny = Array.from({ length: 61 }, (_, i) => 0.88 + i * 0.004);
    const ww = mny.map((s) => wwWidth(Math.log(s), tau, vol, cost));
    const series = [{ x: mny, y: ww, color: C.ww, width: 2.2 }, { x: mny, y: ww.map((w) => -w), color: C.ww, width: 2.2 }];
    for (const mm of ["gbm", "merton", "heston"]) {
      const b = mny.map((s) => { const lm = Math.log(s), d = bsDelta(lm, tau, vol), [lo, hi] = nnBand(nets[mm], lm, tau, vol, cost); return [hi - d, lo - d]; });
      const dash = mm === "gbm" ? [] : mm === "merton" ? [6, 3] : [2, 2];
      series.push({ x: mny, y: b.map((q) => q[0]), color: C[mm], width: 1.6, dash }, { x: mny, y: b.map((q) => q[1]), color: C[mm], width: 1.6, dash });
    }
    drawChart(el.querySelector("#f4"), { series, xLabel: "moneyness S/K", yLabel: "band edge − delta", zeroLine: true, yFmt: (v) => v.toFixed(2), xFmt: (v) => v.toFixed(2) });
    legend(el.querySelector("#f4-legend"), [{ label: "Whalley-Wilmott", color: C.ww }, ...["gbm", "merton", "heston"].map((mm) => ({ label: `Network (${MODEL[mm]})`, color: C[mm] }))]);
  };

  const keys = [["delta", "BS delta"], ["ww", "Whalley-Wilmott"], ["nn", "Neural band"]];
  el.querySelector("#t1").innerHTML = `<thead><tr><th>Model (10 bp, vol 20%)</th><th>Hedger</th><th>Price</th><th>Std</th><th>CVaR 95</th><th>Turnover</th></tr></thead><tbody>` +
    ["gbm", "heston", "merton"].flatMap((mm) => keys.map(([k, name], i) => {
      const h = at(mm, 0.001).hedgers[k];
      return `<tr${i === 0 ? ' class="grp"' : ""}><td>${i === 0 ? MODEL[mm] : ""}</td><td style="text-align:left">${name}</td><td class="num">${f(h.price, 3)}</td><td class="num">${f(h.std, 3)}</td><td class="num">${f(h.cvar95, 3)}</td><td class="num">${f(h.turnover, 2)}</td></tr>`;
    })).join("") + `</tbody>`;

  const ms = ["gbm", "heston", "merton"];
  const cell = (row) => {
    const s = saved(row.minus_ww_entropic), k = sig(s);
    const bg = k === 1 ? "color-mix(in srgb, var(--good) 18%, transparent)" : k === -1 ? "color-mix(in srgb, var(--bad) 18%, transparent)" : "transparent";
    return `<td style="background:${bg}">${f(s.v, 3)}<span class="cell-ci">[${f(s.lo, 3)}, ${f(s.hi, 3)}] · ${seedAgree(row)}/${row.seeds.length}</span></td>`;
  };
  el.querySelector("#t2").innerHTML = `<thead><tr><th>trained ↓ / tested →</th>${ms.map((mm) => `<th>${MODEL[mm]}</th>`).join("")}</tr></thead><tbody>` +
    ms.map((t) => `<tr><td>${MODEL[t]}</td>${ms.map((e) => cell(cx(t, e))).join("")}</tr>`).join("") + `</tbody>`;

  el.querySelector("#f1-model").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    el.querySelectorAll("#f1-model button").forEach((q) => q.setAttribute("aria-pressed", q === b)); draw();
  });
  window.addEventListener("redraw-note", draw);
  draw();
}
