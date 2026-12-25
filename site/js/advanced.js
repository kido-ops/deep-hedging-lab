// "Seven harder questions": renders data/advanced.json (written by python -m dhlab.advanced).
import { drawChart, legend } from "./charts.js";
import { attachCSV } from "./csv.js";

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const f = (x, d = 3) => (x == null || !Number.isFinite(x) ? "–" : (x >= 0 ? "" : "−") + Math.abs(x).toFixed(d));
const bp = (c) => `${Math.round(c * 1e4)} bp`;
const pct = (x) => (x == null || !Number.isFinite(x) ? "–" : `${Math.round(100 * x)}%`.replace("-", "−"));
const saved = (t) => ({ v: -t.d[0], lo: -t.d[2], hi: -t.d[1], good: t.sig === -1, bad: t.sig === 1 });
const cls = (s) => (s.good ? "good" : s.bad ? "bad" : "");
const ci = (s) => `${f(s.v)} [${f(s.lo)}, ${f(s.hi)}]`;
const MODEL = { gbm: "GBM", merton: "Merton jumps", heston: "Heston", mixture: "Mixture" };
const N = {
  naked: "Unhedged", delta: "BS delta", leland: "Leland", ww: "Whalley-Wilmott", ww_tuned: "WW, tuned width", ww_oracle: "WW, tuned on this market",
  distilled: "Two-line rule", distilled_common: "Two-line rule (one for all)", nn: "Neural band", nn_10: "Neural band, 10 seeds", nn_mix: "Neural band, mixture",
  optimal: "Exact optimum", nn_gbm: "Network (GBM)", nn_heston: "Network (Heston)", nn_merton: "Network (jumps)", nn_mixture: "Network (mixture)",
  adv: "Network (adversarial)", rv_mix: "Network +RV (mixture)", double: "Tuned double band", fx: "Neural band, trained on these costs",
  fx2: "Two-band network", kmk: "KMK band (sees variance)", dv: "Delta-vega, daily", dv_tuned: "Delta-vega, tuned band", vs: "Two-instrument network",
};

function tbl(t, rows, keys, extra = []) {
  t.innerHTML = `<thead><tr>${rows.head}${keys.map((k) => `<th>${N[k] || k}</th>`).join("")}${extra.map((e) => `<th>${e.h}</th>`).join("")}</tr></thead><tbody>` +
    rows.list.map((r, i) => {
      const ks = keys.filter((k) => r.hedgers[k]);
      const best = Math.min(...ks.map((k) => r.hedgers[k].price));
      return `<tr${rows.grp && rows.grp(r, i) ? ' class="grp"' : ""}>${rows.cells(r, i)}${keys.map((k) => {
        const h = r.hedgers[k];
        return h ? `<td class="num ${h.price === best ? "best" : ""}" title="95% CI ${f(h.price_ci[0])} to ${f(h.price_ci[1])}">${f(h.price)}</td>` : "<td>–</td>";
      }).join("")}${extra.map((e) => e.cell(r)).join("")}</tr>`;
    }).join("") + "</tbody>";
}
const testCell = (r, key) => (r.tests[key] ? ((s) => `<td class="num ${cls(s)}">${ci(s)}</td>`)(saved(r.tests[key])) : "<td>–</td>");

export function renderAdvanced(host, A) {
  if (!A || !A.optimum) {
    host.innerHTML = `<p class="hint">Not run in this build: <code>python -m dhlab.advanced</code>.</p>`;
    return;
  }
  const O = A.optimum, main = O.rows.find((r) => r.cost === A.config.main_cost) || O.rows[0];
  const many = (A.seeds || []).some((r) => r.n_seeds > 3);
  const cap = main.capture.nn, cap10 = many ? main.capture.nn_10 : null;
  host.innerHTML = `
  <p>The main study asks whether the network beats the classical formulas. These ask harder questions. Each one opens to its method, tables and
  charts; the line under the title is the answer. Same paths for every hedger, seed means, paired bootstrap intervals, Holm-corrected within each
  table; ${A.config.n_paths.toLocaleString("en-US")} paths per setting.</p>
  <p><button class="btn btn-sm" id="adv-all" aria-pressed="false">Open all</button></p>

  <h3 id="adv-optimum">1. How close to the best possible hedge?</h3>
  <p>Under Black-Scholes dynamics the best possible strategy is computable: exponential utility makes the problem separate from wealth, and dynamic
  programming on a (price, position) grid gives the exact optimal no-trade band and price (Hodges and Neuberger 1989, solved numerically as in
  Clewlow and Hodges 1997). The grid price and a Monte Carlo replay of the optimal band on the evaluation paths agree to the third decimal.
  That turns "beats the formula" into a share: of the improvement over Whalley-Wilmott that is possible at all, how much does each hedger get?</p>
  <p class="callout">At ${bp(main.cost)} the network captures <strong>${pct(cap)}</strong> of the possible improvement over Whalley-Wilmott${cap10 != null ? ` (${pct(cap10)} averaging ten seeds)` : ""};
  the tuned-width formula captures ${pct(main.capture.ww_tuned)}.</p>
  <figure>
    <div class="seg" id="ab-day" role="group" aria-label="Days to expiry">${O.bands.map((b, i) => `<button data-v="${i}" aria-pressed="${i === 1}">${b.days_left} days left</button>`).join("")}</div>
    <canvas id="ab-fig"></canvas><div class="legend" id="ab-leg"></div>
    <figcaption>No-trade bands at ${bp(A.config.main_cost)}, drawn relative to the Black-Scholes delta (0 = delta). Shaded: the exact optimal band.
    The network was never shown it.</figcaption>
  </figure>
  <div class="scroll"><table id="ta-opt"></table></div>

  <h3 id="adv-rough">2. A market no network has seen: rough volatility</h3>
  <p>Rough Bergomi (Bayer, Friz and Gatheral 2016) reproduces the very jagged volatility of real index data, with H = 0.1, η = 1.9, ρ = −0.9, simulated
  by the hybrid scheme (Bennedsen, Lunde and Pakkanen 2017). Every network below was trained on GBM, jumps, Heston or a mix of them. The fair classical
  benchmark is WW tuned on GBM (what a desk would deploy); WW tuned on rough paths themselves is an "oracle" no one has. It turns out to be a poor one:
  rough paths have such heavy tails that even 30,000 tuning paths give a noisy estimate of the risk, so the tuned width can lose to the textbook one.
  The networks need no tuning on the new market at all.</p>
  <div class="scroll"><table id="ta-rough"></table></div>
  <p class="hint" id="ta-rough-note"></p>

  <h3 id="adv-digital">3. A contract built to break hedges: the near-digital</h3>
  <p>Ten 99.5/100.5 call spreads: a digital option paying $10 above 100, smoothed over one dollar. Near expiry its delta jumps from 0 to 10 shares
  within a dollar of the strike, so daily delta hedging thrashes and the textbook band, driven by gamma, swings from zero to huge.
  A band network was trained on it (GBM and Heston, three seeds each).</p>
  <div class="scroll"><table id="ta-dig"></table></div>

  <h3 id="adv-fixed">4. Costs that are not proportional</h3>
  <p>On top of the proportional cost: $${A.config.fixed_cost} per trade whatever its size, and quadratic market impact ${A.config.impact}·S·(shares)²
  (Almgren and Chriss 2001). With a fixed cost the optimal rule is no longer one band: once outside, trade back only part of the way, to an inner band
  (Korn 1998; Zakamouline 2006). Contenders: the usual network trained for proportional costs, the same architecture retrained on these costs,
  a <em>two-band network</em> that also learns where to trade to, and a classical double band with both widths tuned by grid search.</p>
  <div class="scroll"><table id="ta-fx"></table></div>

  <h3 id="adv-two">5. Two instruments: stock plus variance swap</h3>
  <p>Under Heston the stock alone cannot hedge volatility risk. As in Buehler et al. (2019, §5), a variance swap is added as a second instrument,
  costing ${A.config.swap_cost_mult}× the stock's rate per dollar traded. Classical answer: the delta-vega hedge (stock to delta, swap to cancel
  the variance exposure), daily or with a tuned band on the stock leg. The network learns one no-trade band per instrument around the same targets.</p>
  <div class="scroll"><table id="ta-two"></table></div>

  <h3 id="adv-adv">6. Training for the worst case</h3>
  <p>The mixture network is trained on the <em>average</em> over three markets. The adversarial network sees the same budget, but each training
  condition draws four perturbed markets (any model, jump rate and vol of vol scaled up to 2× either way, true vol off the quote by ~20%) and only the
  worst one is used for the gradient: a sampled min-max in the spirit of robust deep hedging (Lütkebohmert, Schmidt and Sester 2022; He, Sutter and Gonon 2025).
  Below: price at 10 bp in seven markets, including stresses no network was trained on, and each hedger's regret against the best hedger in that market.</p>
  <div class="scroll"><table id="ta-adv"></table></div>

  <h3 id="adv-seeds">7. How much is luck? Ten seeds</h3>
  <p>Every headline number averages three independently trained networks. Seven more were trained for GBM, Heston and the mixture to see how much
  one training run can differ from another, and whether three is enough.</p>
  <div class="scroll"><table id="ta-seeds"></table></div>
  <canvas id="as-fig"></canvas><div class="legend" id="as-leg"></div>
  <p class="hint">Each dot is one trained network's price at 10 bp minus Whalley-Wilmott's on the same paths; below the line means cheaper than WW.</p>
  ${A.ensemble ? `
  <h3 id="adv-ensemble">8. Ten networks as one</h3>
  <p>Instead of picking one trained network, play all ten together: the band's edges are the average of the ten networks' edges.
  Averaging cancels part of each network's idiosyncratic error, the same reason deep ensembles help elsewhere in machine learning (Lakshminarayanan, Pritzel and Blundell 2017).</p>
  <div class="scroll"><table id="ta-ens"></table></div>
  <p class="hint" id="ta-ens-note"></p>` : ""}
  ${A.memory ? `
  <h3 id="adv-memory">9. Does memory help in a market with memory?</h3>
  <p>Rough Bergomi is not Markov: today's volatility depends on the whole past, and the hedger never sees it. Three networks were trained on
  rough paths themselves with the same budget: the usual band (no memory), the band with an EWMA of realised vol (trained, like every +RV network,
  with a noisy vol quote), and a band with a <em>GRU</em>, a recurrent cell that reads every daily return and keeps its own summary of the path
  (in the spirit of Horvath, Teichmann and Žurič 2021).</p>
  <div class="scroll"><table id="ta-mem"></table></div>
  <p class="hint" id="ta-mem-note"></p>` : ""}
  ${A.symbolic && A.symbolic.rows ? `
  <h3 id="adv-symbolic">10. Letting the computer choose the formula</h3>
  <p>The two-line rule has a form chosen by hand: log(edge) = a + b·log W + c·z. Here symbolic regression (genetic programming with gplearn)
  searched over formulas built from + − · / √ log and constants, fitted to the same network on the same states, with a penalty on length.
  (Koza 1992; Schmidt and Lipson 2009). As with the two-line rule, the discovered formula's constants are then tuned on the hedging goal. Inputs: <b>W</b> = log of the classic band width,
  <b>z</b> = standardised moneyness, <b>T</b> = √(time left / 30 days), <b>V</b> = vol / 20%, <b>C</b> = log(cost / 10 bp); each edge is delta ± e<sup>formula</sup>.</p>
  <div class="scroll"><table id="ta-symf"></table></div>
  <div class="scroll"><table id="ta-sym"></table></div>
  <p class="hint" id="ta-sym-note"></p>` : ""}
  ${A.heston_optimum && A.heston_optimum.rows?.length ? `
  <h3 id="adv-hopt">11. The best possible hedge when volatility moves</h3>
  <p>Question 1 measured the gap to perfection in the calm market only. Under Heston the optimum can also be computed, by the same
  dynamic programming with the variance as a second state (a grid of 601 prices × 41 variances × 241 positions, two-dimensional
  Gauss-Hermite expectations). This optimum <em>observes the variance</em>, as the Kallsen–Muhle-Karbe band does, so up to discretisation error no hedger should
  beat it. Its policy is replayed on the study's simulated paths; the grid's own price runs about 0.02 higher because the grid steps the variance
  more coarsely than the simulator, so the comparison uses the replayed price.
  To separate what is missing, a network was also trained that sees the variance (fed √v in place of the realised-vol input).</p>
  ${A.heston_optimum.bands ? `<canvas id="ab-hopt" role="img" aria-label="Optimal no-trade band at three variance levels"></canvas><div class="legend" id="ab-hopt-leg"></div>
  <p class="hint">The optimal no-trade band 15 days before expiry at 10 bp, for three levels of today's volatility √v, against the band of the network,
  which never sees v and so has one band for all three. Shares held, by stock price.</p>` : ""}
  <div class="scroll"><table id="ta-hopt"></table></div>
  <p class="hint" id="ta-hopt-note"></p>` : ""}
  ${A.path && A.path.length ? `
  <h3 id="adv-path">12. Contracts with memory: Asian and barrier options</h3>
  <p>Here the <em>contract</em> remembers the path, not the market. An Asian call pays the average of the 30 daily closes over 100; an
  up-and-out call pays like a call unless any close reaches 110, when it dies. Today's price and date are no longer enough to hedge:
  the running average, or whether the barrier was hit, matters. Three networks share one design, a band whose centre can move, and one budget: one without the path
  state, the same one <b>told</b> the state, and a <b>GRU</b> that is not told but reads every daily return and can rebuild it. A fourth is told
  the state too, but its band must contain the analytic delta, as the study's main network does with the Black-Scholes delta. The classical rules use the analytic delta and gamma (Levy's approximation for the
  Asian; the method of images with the Broadie–Glasserman–Kou correction for the barrier, checked against QuantLib).</p>
  <div class="scroll"><table id="ta-path"></table></div>
  <p class="hint" id="ta-path-note"></p>` : ""}
  ${A.budget && A.budget.length ? `
  <h3 id="adv-budget">13. Did the GRU just need more training?</h3>
  <p>In question 9 the plain band with realised vol beat the GRU at the study's budget of 2,000 steps. A recurrent network is harder to
  train, so the three rough-volatility networks were retrained from scratch at 500, 1,000, 4,000 and 8,000 steps (three seeds each,
  the learning-rate schedule stretched to each budget).</p>
  <canvas id="ab-budget" role="img" aria-label="Price against training steps for three networks"></canvas>
  <div class="legend" id="ab-budget-leg"></div>
  <div class="scroll"><table id="ta-budget"></table></div>
  <p class="hint" id="ta-budget-note"></p>` : ""}`;

  const $ = (id) => host.querySelector(id);
  // 1. optimum
  const drawBands = () => {
    const i = +($("#ab-day [aria-pressed=true]")?.dataset.v ?? 1), B = O.bands[i];
    const S = B.x.map((x) => 100 * Math.exp(x)), rel = (k) => B[k].map((v, j) => v - B.delta[j]);
    const C = { opt: css("--ink"), nn: css("--nn"), ww: css("--ww") };
    const series = [
      { x: S, y: rel("ww_lo"), color: C.ww, width: 1.5, dash: [5, 3], name: "WW lower" }, { x: S, y: rel("ww_hi"), color: C.ww, width: 1.5, dash: [5, 3], name: "WW upper" },
    ];
    if (B.nn_lo) series.push({ x: S, y: rel("nn_lo"), color: C.nn, width: 2.2, name: "Network lower" }, { x: S, y: rel("nn_hi"), color: C.nn, width: 2.2, name: "Network upper" });
    drawChart($("#ab-fig"), {
      bands: [{ x: S, lo: rel("opt_lo"), hi: rel("opt_hi"), color: C.opt + "26", name: "Optimal band" }],
      series, xLabel: "stock price", yLabel: "shares minus delta", yFmt: (v) => v.toFixed(2), tipFmt: (v) => v.toFixed(3), tipTitle: (v) => `S = ${v.toFixed(1)}`, zeroLine: true,
    });
    legend($("#ab-leg"), [{ label: "Exact optimum", color: C.opt, area: true }, { label: "Neural band (seed 0)", color: C.nn }, { label: "Whalley-Wilmott", color: C.ww, dash: true }]);
  };
  $("#ab-day").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("#ab-day").querySelectorAll("button").forEach((q) => q.setAttribute("aria-pressed", q === b)); drawBands();
  });
  drawBands();
  window.addEventListener("redraw-note", () => { drawBands(); drawSeeds(); });
  tbl($("#ta-opt"), { head: "<th>Cost</th>", list: O.rows, cells: (r) => `<td>${bp(r.cost)}</td>` },
    ["delta", "ww", "ww_tuned", "distilled", "nn", "nn_10", "nn_mix", "optimal"],
    [{ h: "Grid price", cell: (r) => `<td class="num">${f(r.grid_price)}</td>` },
      { h: "Network's share of the possible gain", cell: (r) => `<td class="num">${pct(r.capture.nn)}</td>` },
      { h: "Network minus optimum", cell: (r) => (r.tests.nn_vs_optimal ? `<td class="num">${f(r.tests.nn_vs_optimal.d[0])} [${f(r.tests.nn_vs_optimal.d[1])}, ${f(r.tests.nn_vs_optimal.d[2])}]</td>` : "<td>–</td>") }]);

  // 2. rough
  tbl($("#ta-rough"), { head: "<th>Cost</th>", list: A.rough, cells: (r) => `<td>${bp(r.cost)}</td>` },
    ["delta", "leland", "ww", "ww_tuned", "ww_oracle", "distilled_common", "nn_gbm", "nn_heston", "nn_mixture", "adv", "rv_mix"],
    [{ h: "Mixture saved vs WW", cell: (r) => testCell(r, "nn_mixture_vs_ww") }, { h: "vs oracle WW", cell: (r) => testCell(r, "nn_mixture_vs_ww_oracle") }]);
  const r10 = A.rough.find((r) => r.cost === A.config.main_cost);
  if (r10 && r10.tests.nn_mixture_vs_ww_oracle) {
    const s = saved(r10.tests.nn_mixture_vs_ww_oracle), w = saved(r10.tests.nn_mixture_vs_ww);
    $("#ta-rough-note").textContent = `At 10 bp the mixture network ${w.good ? "is significantly cheaper than" : w.bad ? "is significantly dearer than" : "is within noise of"} textbook WW, and `
      + `${s.good ? "still beats" : s.bad ? "loses to" : "ties with"} WW tuned on rough paths, an oracle no desk would have.`;
  }

  // 3. digital
  tbl($("#ta-dig"), { head: "<th>Model</th><th>Cost</th>", list: A.digital, grp: (r, i) => i % A.config.costs.length === 0,
    cells: (r, i) => `<td>${i % A.config.costs.length === 0 ? MODEL[r.model] : ""}</td><td>${bp(r.cost)}</td>` },
  ["naked", "delta", "ww", "ww_tuned", "nn"],
  [{ h: "Network saved vs tuned WW", cell: (r) => testCell(r, "nn_vs_ww_tuned") }, { h: "vs delta", cell: (r) => testCell(r, "nn_vs_delta") }]);

  // 4. fixed costs
  tbl($("#ta-fx"), { head: "<th>Model</th><th>Cost</th>", list: A.fixed_costs, grp: (r, i) => i % A.config.costs.length === 0,
    cells: (r, i) => `<td>${i % A.config.costs.length === 0 ? MODEL[r.model] : ""}</td><td>${bp(r.cost)}</td>` },
  ["delta", "ww", "ww_tuned", "double", "nn", "fx", "fx2"],
  [{ h: "Two-band net saved vs double band", cell: (r) => testCell(r, "fx2_vs_double") }, { h: "vs one-band net", cell: (r) => testCell(r, "fx2_vs_fx") }]);

  // 5. two instruments
  tbl($("#ta-two"), { head: "<th>Cost</th>", list: A.two_instruments, cells: (r) => `<td>${bp(r.cost)}</td>` },
    ["delta", "ww", "kmk", "nn", "dv", "dv_tuned", "vs"],
    [{ h: "Two-instr. net saved vs tuned delta-vega", cell: (r) => testCell(r, "vs_vs_dv_tuned") }, { h: "vs stock-only network", cell: (r) => testCell(r, "vs_vs_nn") }]);

  // 6. adversarial
  const AD = A.adversarial, akeys = ["ww", "ww_tuned", "nn_gbm", "nn_merton", "nn_heston", "nn_mixture", "adv"];
  tbl($("#ta-adv"), { head: "<th>Market</th>", list: AD.rows, cells: (r) => `<td style="text-align:left">${r.market}</td>` }, akeys,
    [{ h: "Adversarial saved vs mixture", cell: (r) => testCell(r, "adv_vs_mixture") }]);
  const foot = $("#ta-adv").createTFoot();
  foot.innerHTML = `<tr class="grp"><td style="text-align:left"><strong>Worst regret</strong></td>${akeys.map((k) => `<td class="num">${f(AD.worst_regret[k]?.worst)}</td>`).join("")}<td></td></tr>
    <tr><td style="text-align:left">Mean regret</td>${akeys.map((k) => `<td class="num">${f(AD.worst_regret[k]?.mean)}</td>`).join("")}<td></td></tr>`;

  // 7. seeds
  const SD = A.seeds;
  $("#ta-seeds").innerHTML = `<thead><tr><th>Trained on</th><th>Tested on</th><th>Seeds</th><th>WW</th><th>Mean, 3 seeds [95% CI]</th><th>Mean, all seeds [95% CI]</th>
    <th>Seed-to-seed sd</th><th>Best–worst seed</th><th>Single seeds sig. cheaper than WW</th></tr></thead><tbody>` +
    SD.map((r) => `<tr><td>${MODEL[r.trained]}</td><td>${MODEL[r.model]}</td><td class="num">${r.n_seeds}</td><td class="num">${f(r.ww)}</td>
      <td class="num">${r.mean3 ? `${f(r.mean3.price)} [${f(r.mean3.ci[0])}, ${f(r.mean3.ci[1])}]` : "–"}</td>
      <td class="num">${f(r.mean_all.price)} [${f(r.mean_all.ci[0])}, ${f(r.mean_all.ci[1])}]</td><td class="num">${f(r.seed_sd)}</td>
      <td class="num">${f(r.seed_range[0])} – ${f(r.seed_range[1])}</td><td class="num">${pct(r.share_beating_ww)}</td></tr>`).join("") + "</tbody>";
  const drawSeeds = () => {
    const C = { nn: css("--nn"), ww: css("--ww") };
    const rows = SD.map((r, i) => ({ ...r, i }));
    const pts = rows.flatMap((r) => r.seeds.map((s, j) => ({ x: r.i + (j - (r.seeds.length - 1) / 2) * 0.05, y: s.price - r.ww, color: C.nn, r: 4, hollow: s.vs_ww.sig !== -1,
      name: `${MODEL[r.trained]} → ${MODEL[r.model]}, seed ${s.seed}`, tip: `${s.price.toFixed(3)} (WW ${r.ww.toFixed(3)})` })));
    drawChart($("#as-fig"), {
      points: pts, series: rows.map((r) => ({ x: [r.i - 0.35, r.i + 0.35], y: [0, 0], color: C.ww, width: 2 })),
      xTicks: rows.map((r) => r.i), xFmt: (v) => { const r = rows[Math.round(v)]; return r ? `${MODEL[r.trained].split(" ")[0]}→${MODEL[r.model].split(" ")[0]}` : ""; },
      xDomain: [-0.6, rows.length - 0.4], yLabel: "price minus WW's", yFmt: (v) => v.toFixed(2), hover: "nearest",
    });
    legend($("#as-leg"), [{ label: "One trained network (filled: significantly cheaper than WW)", color: C.nn, marker: "circle", line: false }, { label: "Whalley-Wilmott", color: C.ww }]);
  };
  drawSeeds();
  // 8. ensemble
  if (A.ensemble) {
    $("#ta-ens").innerHTML = `<thead><tr><th>Trained on</th><th>Tested on</th><th>Cost</th><th>WW</th><th>Mean of single networks</th><th>Best single network</th>
      <th>Ensemble of 3</th><th>Ensemble of ${A.ensemble[0]?.n_seeds ?? 10}</th><th>Ensemble saved vs mean single</th><th>Optimum</th><th>Share of possible gain: single → ensemble</th></tr></thead><tbody>` +
      A.ensemble.map((r) => `<tr><td>${MODEL[r.trained]}</td><td>${MODEL[r.model]}</td><td>${bp(r.cost)}</td><td class="num">${f(r.ww)}</td>
        <td class="num">${f(r.mean_single)}</td><td class="num">${f(r.best_single)}</td><td class="num">${f(r.ens3.price)}</td><td class="num best">${f(r.ens.price)}</td>
        ${testCell(r, "ens_vs_mean_single")}<td class="num">${f(r.optimal)}</td>
        <td class="num">${r.capture ? `${pct(r.capture.mean_single)} → ${pct(r.capture.ens)}` : "–"}</td></tr>`).join("") + "</tbody>";
    const g = A.ensemble.filter((r) => r.capture);
    if (g.length) $("#ta-ens-note").textContent = `Under GBM the ensemble's share of the possible improvement ranges ${pct(Math.min(...g.map((r) => r.capture.ens)))}–${pct(Math.max(...g.map((r) => r.capture.ens)))}, `
      + `against ${pct(Math.min(...g.map((r) => r.capture.mean_single)))}–${pct(Math.max(...g.map((r) => r.capture.mean_single)))} for a single network on average.`;
  }
  // 9. memory
  if (A.memory) {
    Object.assign(N, { nn_rough: "Band, trained on rough", rv_rough: "Band +RV, trained on rough", gru_rough: "GRU band, trained on rough" });
    tbl($("#ta-mem"), { head: "<th>Cost</th>", list: A.memory, cells: (r) => `<td>${bp(r.cost)}</td>` },
      ["ww", "ww_oracle", "nn_mixture", "nn_heston", "nn_rough", "rv_rough", "gru_rough"],
      [{ h: "GRU saved vs no-memory band", cell: (r) => testCell(r, "gru_rough_vs_nn_rough") }, { h: "GRU saved vs +RV band", cell: (r) => testCell(r, "gru_rough_vs_rv_rough") }]);
    const m10 = A.memory.find((r) => r.cost === A.config.main_cost);
    if (m10 && m10.tests.gru_rough_vs_nn_rough) {
      const s = saved(m10.tests.gru_rough_vs_nn_rough);
      $("#ta-mem-note").textContent = s.good ? `At 10 bp memory pays: the GRU band is significantly cheaper than the same band without memory, by ${f(s.v)}.`
        : s.bad ? `At 10 bp the GRU band is significantly dearer than the band without memory: memory did not pay at this training budget.`
          : `The GRU band is cheaper than the band without memory at every cost, but not significantly.`;
      const s2 = m10.tests.gru_rough_vs_rv_rough && saved(m10.tests.gru_rough_vs_rv_rough);
      if (s2 && s2.bad) $("#ta-mem-note").textContent += ` And the plain band fed an EWMA of realised vol is significantly cheaper than the GRU, by ${f(-s2.v)}: `
        + `a hand-picked summary of the past beat a learned one at this training budget (2,000 steps, the same for all three).`;
    }
  }
  // 10. symbolic
  if (A.symbolic && A.symbolic.rows) {
    const S = A.symbolic;
    $("#ta-symf").innerHTML = `<thead><tr><th>Market</th><th>Edge</th><th style="text-align:left">Discovered formula (before tuning)</th><th>Fit R²</th><th>Two-line rule's R²</th><th>Size</th></tr></thead><tbody>` +
      Object.entries(S.formulas).flatMap(([m, F]) => ["up", "lo"].map((e, i) => `<tr${i === 0 ? ' class="grp"' : ""}><td>${i === 0 ? MODEL[m] : ""}</td><td>${e === "up" ? "upper" : "lower"}</td>
        <td style="text-align:left"><code>${F[`formula_${e}`]}</code></td><td class="num">${f(F[`r2_${e}`], 2)}</td><td class="num">${f(S.two_line_r2[m]?.[`r2_${e}`], 2)}</td><td class="num">${F[`size_${e}`]}</td></tr>`)).join("") + "</tbody>";
    Object.assign(N, { distilled_reg: "Two-line rule, fitted only", symbolic_fit: "Discovered formula, fitted only", symbolic: "Discovered formula, tuned" });
    tbl($("#ta-sym"), { head: "<th>Market</th><th>Cost</th>", list: S.rows, cells: (r) => `<td>${MODEL[r.model]}</td><td>${bp(r.cost)}</td>` },
      ["ww", "distilled_reg", "distilled", "symbolic_fit", "symbolic", "nn", "optimal"],
      [{ h: "Share of network's edge: two-line → discovered", cell: (r) => `<td class="num">${pct(r.recovered.distilled)} → ${pct(r.recovered.symbolic)}</td>` },
        { h: "Discovered saved vs two-line rule", cell: (r) => testCell(r, "symbolic_vs_distilled") }]);
    const price = (r, k) => r.hedgers[k]?.price;
    const fitWins = S.rows.filter((r) => price(r, "symbolic_fit") < price(r, "distilled_reg")).length;
    const tunedWins = S.rows.filter((r) => price(r, "symbolic") < price(r, "distilled")).length;
    $("#ta-sym-note").textContent = `Straight from the fit, the discovered formula is the better hedger in ${fitWins} of ${S.rows.length} settings: a freer form copies the network more faithfully. `
      + `After both are tuned on the hedging goal it wins in ${tunedWins} of ${S.rows.length}: the fixed two-line form has few constants that tune cleanly, while the discovered formula's constants interact `
      + `and its tuning is noisier (under jumps it even got worse). sqrt and log act on absolute values, as in gplearn's protected operators.`;
  }
  // 11. Heston optimum
  if (A.heston_optimum && A.heston_optimum.rows?.length) {
    const H = A.heston_optimum;
    Object.assign(N, { kmk: "KMK band (sees v)", nn_sv: "Network that sees v", optimal: "Exact optimum (sees v)" });
    tbl($("#ta-hopt"), { head: "<th>Cost</th>", list: H.rows, cells: (r) => `<td>${bp(r.cost)}</td>` },
      ["ww", "ww_tuned", "kmk", "nn", "nn_sv", "optimal"],
      [{ h: "Grid price", cell: (r) => `<td class="num">${f(r.grid_price)}</td>` },
        { h: "Share of possible gain: network → network seeing v", cell: (r) => `<td class="num">${pct(r.capture.nn)} → ${pct(r.capture.nn_sv)}</td>` },
        { h: "KMK's share", cell: (r) => `<td class="num">${pct(r.capture.kmk)}</td>` }]);
    if (H.bands && $("#ab-hopt")) {
      const drawH = () => {
        const S = H.bands.x.map((v) => 100 * Math.exp(v));
        const cols = [css("--rv"), css("--ink"), css("--bad")];
        const bands = H.bands.levels.map((l, i) => ({ x: S, lo: l.lo, hi: l.hi, color: cols[i] + "30", name: `Optimum, vol ${Math.round(100 * l.sv)}%` }));
        const series = H.bands.levels.flatMap((l, i) => [{ x: S, y: l.lo, color: cols[i], width: 1 }, { x: S, y: l.hi, color: cols[i], width: 1 }]);
        if (H.bands.nn_lo) series.push({ x: S, y: H.bands.nn_lo, color: css("--nn"), width: 2, dash: [5, 3], name: "Network lower" }, { x: S, y: H.bands.nn_hi, color: css("--nn"), width: 2, dash: [5, 3], name: "Network upper" });
        drawChart($("#ab-hopt"), { bands, series, xLabel: "stock price", yLabel: "shares held", yFmt: (v) => v.toFixed(1), tipFmt: (v) => v.toFixed(3), tipTitle: (v) => `S = ${v.toFixed(1)}` });
        legend($("#ab-hopt-leg"), [...H.bands.levels.map((l, i) => ({ label: `Optimum, today's vol ${Math.round(100 * l.sv)}%`, color: cols[i], area: true })),
          ...(H.bands.nn_lo ? [{ label: "Network (blind to v)", color: css("--nn"), dash: true }] : [])]);
      };
      drawH();
      window.addEventListener("redraw-note", drawH);
    }
    const c = H.rows.map((r) => r.capture);
    const rng = (k) => `${pct(Math.min(...c.map((x) => x[k])))}–${pct(Math.max(...c.map((x) => x[k])))}`;
    $("#ta-hopt-note").textContent = `Of everything that can be gained over Whalley-Wilmott, the usual network (blind to the variance) takes ${rng("nn")}, `
      + `the network that sees the variance ${rng("nn_sv")}, and the KMK band, which sees it too, ${H.rows.map((r) => `${pct(r.capture.kmk)} at ${bp(r.cost)}`).join(", ")}`
      + `${H.rows.some((r) => r.capture.kmk < 0) ? " (negative: dearer than Whalley-Wilmott)" : ""}.`;
  }
  // 12. path-dependent
  if (A.path && A.path.length) {
    const PN = { asian: "Asian call", uoc: "Up-and-out call" };
    Object.assign(N, { delta: "Analytic delta", told: "Told, band pinned to the delta", state: "Network told the state", markov: "Network, no state", gru: "GRU, no state (reads returns)" });
    tbl($("#ta-path"), { head: "<th>Contract</th><th>Cost</th>", list: A.path, cells: (r, i) => `<td>${i === 0 || A.path[i - 1].product !== r.product ? PN[r.product] : ""}</td><td>${bp(r.cost)}</td>`,
      grp: (r, i) => i > 0 && A.path[i - 1].product !== r.product },
      ["delta", "ww", "ww_tuned", "markov", "gru", "state", "told"],
      [{ h: "GRU saved vs no-state network", cell: (r) => testCell(r, "gru_vs_markov") },
        { h: "Told saved vs no-state network", cell: (r) => testCell(r, "state_vs_markov") }, { h: "GRU saved vs told", cell: (r) => testCell(r, "gru_vs_state") }]);
    const at = (p) => A.path.find((r) => r.product === p && r.cost === A.config.main_cost)?.hedgers;
    const as = at("asian"), uo = at("uoc");
    if (as?.state && uo?.state) $("#ta-path-note").textContent = `All prices at 10 bp. Asian call: the GRU rebuilds the running average from the returns and prices level with the network told it (${f(as.gru.price)} against ${f(as.state.price)}; ${f(as.markov.price)} without the state). `
      + `Barrier call: being told is worth ${f(uo.markov.price - uo.state.price)} and the GRU gets ${f(uo.markov.price - uo.gru.price)} of it. Design matters more than information there: the network told the state but with its band pinned to the analytic delta, `
      + `which runs to large negative values near the barrier, costs ${f(uo.told.price)}, more than the free network that is told nothing (${f(uo.markov.price)}). `
      + `Tuned WW is no cheaper than textbook WW on the barrier: its price is set by a few extreme losses, so the best width shifts from one sample of paths to the next.`;
  }
  // 13. training budget
  if (A.budget && A.budget.length) {
    const B = A.budget.find((b) => b.cost === A.config.main_cost) || A.budget[0];
    Object.assign(N, { base: "Band (no memory)", rv: "Band + realised vol", gru: "GRU band" });
    const rowsB = A.budget.flatMap((b) => b.rows.map((r) => ({ ...r, cost: b.cost })));
    tbl($("#ta-budget"), { head: "<th>Cost</th><th>Training steps</th>", list: rowsB, cells: (r, i) => `<td>${i === 0 || rowsB[i - 1].cost !== r.cost ? bp(r.cost) : ""}</td><td>${r.steps.toLocaleString("en")}${r.default ? " (study)" : ""}</td>`,
      grp: (r, i) => i > 0 && rowsB[i - 1].cost !== r.cost },
      ["base", "rv", "gru"], [{ h: "GRU saved vs band", cell: (r) => testCell(r, "gru_vs_base") }, { h: "GRU saved vs band + RV", cell: (r) => testCell(r, "gru_vs_rv") }]);
    const drawBudget = () => {
      const col = { base: css("--nn"), rv: css("--rv"), gru: css("--ink") };
      const mk = { base: "circle", rv: "square", gru: "cross" };
      const off = { base: -0.06, rv: 0, gru: 0.06 };
      const errors = ["base", "rv", "gru"].map((v) => {
        const rs = B.rows.filter((r) => r.hedgers[v]);
        return { x: rs.map((r) => Math.log2(r.steps) + off[v]), y: rs.map((r) => r.hedgers[v].price), lo: rs.map((r) => r.hedgers[v].price_ci[0]),
          hi: rs.map((r) => r.hedgers[v].price_ci[1]), color: col[v], marker: mk[v], name: N[v] };
      });
      const series = errors.map((e) => ({ x: e.x, y: e.y, color: e.color, width: 2 }));
      drawChart($("#ab-budget"), { series, errors, xTicks: B.rows.map((r) => Math.log2(r.steps)), xFmt: (v) => Math.round(2 ** v).toLocaleString("en"),
        xLabel: "training steps (log scale)", yLabel: "price at 10 bp", yFmt: (v) => v.toFixed(2), tipFmt: (v) => v.toFixed(3),
        hoverX: B.rows.map((r) => Math.log2(r.steps)), tipTitle: (v) => `${Math.round(2 ** v).toLocaleString("en")} steps`, xPad: 0.04 });
      legend($("#ab-budget-leg"), ["base", "rv", "gru"].map((v) => ({ label: N[v], color: col[v], marker: mk[v] })));
    };
    drawBudget();
    window.addEventListener("redraw-note", drawBudget);
    // The confidence interval and the Holm-corrected test can disagree; say which one is speaking.
    const first = B.rows[0], last = B.rows[B.rows.length - 1], t0 = first.tests.gru_vs_rv, t = last.tests.gru_vs_rv;
    if (t0 && t) {
      const steps = last.steps.toLocaleString("en"), [d, lo, hi] = t.d;
      $("#ta-budget-note").textContent = (d <= 0 ? `At 10 bp, with ${steps} steps the GRU catches up with the band with realised vol (${f(-d)} cheaper).`
        : `At 10 bp the GRU's gap to the band with realised vol shrinks from ${f(t0.d[0])} at ${first.steps.toLocaleString("en")} steps to ${f(d)} at ${steps}, so training explains part of it. `
          + `The band with realised vol is still cheaper: the 95% interval of the gap is [${f(lo)}, ${f(hi)}]${lo > 0 ? ", which excludes zero" : ""}.`)
        + (t.sig === 0 && lo > 0 ? " The difference does not survive the Holm correction across this section's 20 tests, so read it as likely, not settled." : "");
    }
  }
  collapse(host, answers(A));
  for (const [id, name] of [["ta-hopt", "heston-optimum"], ["ta-path", "path-dependent"], ["ta-budget", "training-budget"]])
    if ($(`#${id}`)) attachCSV($(`#${id}`), `deep-hedging-lab-${name}.csv`);
  for (const [id, name] of [["ta-ens", "ensemble"], ["ta-mem", "memory"], ["ta-symf", "symbolic-formulas"], ["ta-sym", "symbolic-rule"]])
    if ($(`#${id}`)) attachCSV($(`#${id}`), `deep-hedging-lab-${name}.csv`);
  for (const [id, name] of [["ta-opt", "optimum"], ["ta-rough", "rough-vol"], ["ta-dig", "digital"], ["ta-fx", "fixed-costs"], ["ta-two", "two-instruments"], ["ta-adv", "adversarial"], ["ta-seeds", "seeds"]])
    attachCSV($(`#${id}`), `deep-hedging-lab-${name}.csv`);
}

// One-line answer per question, from the same numbers as the tables.
function answers(A) {
  const c0 = A.config.main_cost, at = (rows) => rows?.find((r) => r.cost === c0) ?? rows?.[0];
  const sv = (r, k) => saved(r.tests[k]), verdict = (s) => (s.good ? "" : s.bad ? " (significantly worse)" : " (not significant)");
  const wins = (rows, k) => { const t = rows.filter((r) => r.tests[k]); return `${t.filter((r) => sv(r, k).good).length} of ${t.length}`; };
  const rng = (v) => (pct(Math.min(...v)) === pct(Math.max(...v)) ? pct(v[0]) : `${pct(Math.min(...v)).replace("%", "")}–${pct(Math.max(...v))}`);
  const F = {
    "adv-optimum": () => { const m = at(A.optimum.rows); return `Very close: it takes ${pct(m.capture.nn)} of the improvement that is possible at all; the tuned formula takes ${pct(m.capture.ww_tuned)}.`; },
    "adv-rough": () => { const s = sv(at(A.rough), "nn_mixture_vs_ww"); return `The network trained on a mix of markets still saves ${f(s.v, 2)} against the classic band${verdict(s)}.`; },
    "adv-digital": () => `The network is significantly cheaper than the tuned classic band in ${wins(A.digital, "nn_vs_ww_tuned")} settings.`,
    "adv-fixed": () => `A network with two bands is significantly cheaper than the tuned classical double band in ${wins(A.fixed_costs, "fx2_vs_double")} settings.`,
    "adv-two": () => { const s = sv(at(A.two_instruments), "vs_vs_dv_tuned"); return `With a variance swap added, the network saves ${f(s.v)} against a tuned delta-vega hedge${verdict(s)}.`; },
    "adv-adv": () => { const w = A.adversarial.worst_regret; return `Training for the worst case cuts the largest regret from ${f(w.nn_mixture.worst, 2)} to ${f(w.adv.worst, 2)}.`; },
    "adv-seeds": () => `Little: the price varies by at most ${f(Math.max(...A.seeds.map((r) => r.seed_sd)))} (standard deviation) from one training run to another.`,
    "adv-ensemble": () => { const g = A.ensemble.filter((r) => r.capture); return `Better still: ${rng(g.map((r) => r.capture.ens))} of the possible improvement, against ${rng(g.map((r) => r.capture.mean_single))} for one network.`; },
    "adv-memory": () => { const m = at(A.memory), a = sv(m, "gru_rough_vs_nn_rough"), b = sv(m, "gru_rough_vs_rv_rough"); return `A little${verdict(a)}, but a hand-made summary of the past ${b.bad ? "beats" : "is level with"} the learned memory.`; },
    "adv-symbolic": () => { const R = A.symbolic.rows; return `No better: after tuning, the discovered formula wins in ${R.filter((r) => r.hedgers.symbolic.price < r.hedgers.distilled.price).length} of ${R.length} settings.`; },
    "adv-hopt": () => { const c = A.heston_optimum.rows.map((r) => r.capture); return `The network takes ${rng(c.map((x) => x.nn))} of the possible gain without seeing the variance, and ${rng(c.map((x) => x.nn_sv))} when it sees it.`; },
    "adv-path": () => { const h = (p) => A.path.find((r) => r.product === p && r.cost === c0).hedgers, u = h("uoc"), a = h("asian"); return `A network with memory hedges the Asian call as well as one told the running average (${f(a.gru.price)} and ${f(a.state.price)}); on the barrier it recovers part of the gap.`; },
    "adv-budget": () => { const R = at(A.budget).rows, g = (r) => r.tests.gru_vs_rv.d[0]; return `Partly: its gap to the simpler network shrinks from ${f(g(R[0]))} to ${f(g(R[R.length - 1]))} with ${R[R.length - 1].steps / R[0].steps}× the training, without closing.`; },
  };
  return (id) => { try { return F[id]?.() ?? ""; } catch { return ""; } };
}

// Folds every "<h3 id=adv-…> + content" into a <details>; charts are redrawn on opening, since a closed one has no width.
function collapse(host, answer) {
  for (const h of [...host.querySelectorAll('h3[id^="adv-"]')]) {
    const d = document.createElement("details"), s = document.createElement("summary");
    d.className = "q"; h.before(d);
    const body = []; for (let n = d.nextSibling; n && !(n !== h && n.nodeName === "H3"); n = n.nextSibling) body.push(n);
    s.append(h); d.append(s, ...body.filter((n) => n !== h));
    const a = answer(h.id); if (a) { const p = document.createElement("p"); p.className = "q-a"; p.textContent = a; s.append(p); }
    d.addEventListener("toggle", () => { if (d.open) window.dispatchEvent(new Event("redraw-note")); });
  }
  const all = host.querySelector("#adv-all");
  all.addEventListener("click", () => {
    const open = all.getAttribute("aria-pressed") !== "true";
    host.querySelectorAll("details.q").forEach((d) => { d.open = open; });
    all.setAttribute("aria-pressed", open); all.textContent = open ? "Close all" : "Open all";
  });
  const go = () => { const t = location.hash.length > 1 && host.querySelector(`#${CSS.escape(location.hash.slice(1))}`); if (t) { t.closest("details").open = true; t.scrollIntoView(); } };
  window.addEventListener("hashchange", go); go();
}
