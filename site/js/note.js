import { SCHEMA } from "./schema.js";
import { renderAdvanced } from "./advanced.js";
// Renders the research note from results.json (dhlab.study) and extensions.json (dhlab.extensions).
// Every number in the text is read from those files; nothing is typed in by hand.
import { drawChart, legend } from "./charts.js";
import { bsDelta, bsPrice, nnBand, ruleBand, wwWidth, DT } from "./engine.js";
import { fold, openAll, reveal } from "./fold.js";
import { renderCurrencies, currencyAnswer } from "./currencies.js";
import { FINDINGS } from "./findings.js";
import { renderQuotes } from "./quotes.js";
import { renderDiag } from "./diag.js";
import { attachCSV } from "./csv.js";
import { renderOwnData } from "./owndata.js";

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export const f = (x, d = 2) => (!Number.isFinite(x) ? "–" : (x >= 0 ? "" : "−") + Math.abs(x).toFixed(d));
const bp = (c) => Math.round(c * 1e4);
export const MODEL = { gbm: "GBM", merton: "Merton jumps", heston: "Heston", mixture: "Mixture" };
// A test is "a minus b" on price (lower is better). saved() flips it: positive = a is cheaper.
export const saved = (t) => ({ v: -t.d[0], lo: -t.d[2], hi: -t.d[1], good: t.sig === -1, bad: t.sig === 1, p: t.p_holm });
export const ciTxt = (s, d = 3) => `${f(s.v, d)} [${f(s.lo, d)}, ${f(s.hi, d)}]`;
const pTxt = (p) => (p < 0.001 ? "<0.001" : p.toFixed(3));
const seg = (id, opts, label) => `<div class="seg" id="${id}" role="group" aria-label="${label}">${opts.map(([v, t], i) => `<button data-v="${v}" aria-pressed="${i === 0}">${t}</button>`).join("")}</div>`;

// The line under each question of the study: from the findings, or computed here for the sections that have none.
function answers(D, F, Q) {
  const M3 = ["gbm", "heston", "merton"], part = { cost: "lower costs", hedge: "a smaller average loss", variance: "less variance", tail: "a thinner tail" };
  const top = (m) => { const h = D.at(m, 0.001).hedgers; return Object.keys(part).sort((a, b) => (h.ww.decomp[b] - h.nn.decomp[b]) - (h.ww.decomp[a] - h.nn.decomp[a]))[0]; };
  const own = {
    "fig-how": () => "It decides how far the position may drift before a trade is worth its cost. All hedgers face the same paths; the lower the price, the better.",
    "fig-decomp": () => `Mainly: ${M3.map((m) => `${part[top(m)]} under ${MODEL[m]}`).join(", ")}.`,
    "fig-grid": () => { const c = D.R.grid.cells; return `Significantly cheaper than Whalley-Wilmott in ${c.filter((x) => x.test.sig === -1).length} of ${c.length} combinations of market, cost and volatility.`; },
    "fig-quotes": () => { const r = Q.rows, g = r.find((x) => x.model === "gbm" && x.cost === 0.001).hedgers; return `Yes: its bid-ask gap is narrower than the tuned classical band's in ${r.filter((x) => x.tests.nn_vs_ww_tuned.sig === -1).length} of ${r.length} settings (${f(g.nn.spread)} against ${f(g.ww_tuned.spread)} under GBM at 10 bp).`; },
    "fig-vol": () => { const v = Math.max(...D.R.wrong_vol.map((r) => r.true_vol)), s = (m) => D.wv(m, v); return `Every hedger pays for it. With a true vol of ${Math.round(100 * v)}% and a 20% quote, the network still saves ${f(s("gbm").hedgers.ww.price - s("gbm").hedgers.nn.price)} against Whalley-Wilmott under GBM.`; },
    "fig-horizons": () => { const h = D.R.horizons, n = h.filter((r) => r.tests.nn_vs_ww_tuned.sig === -1).length; return `The network is significantly cheaper than the tuned band in ${n} of ${h.length} cases.`; },
  };
  return (id) => { try { return F[id]?.line ?? own[id]?.() ?? ""; } catch { return ""; } };
}

// Data access shared by the text (findings.js) and the figures.
export function dataset(R, E) {
  const at = (m, c) => R.in_model.find((r) => r.model === m && Math.abs(r.cost - c) < 1e-9);
  const cx = (t, e) => R.cross.find((r) => r.train === t && r.eval === e);
  const wv = (m, v) => R.wrong_vol.find((r) => r.model === m && Math.abs(r.true_vol - v) < 1e-9);
  const fr = (m, c) => R.frontier.find((r) => r.model === m && Math.abs(r.cost - c) < 1e-9);
  const obj = (m) => R.objectives.find((r) => r.model === m);
  const I = E && E.information;
  const info = I && {
    at: (m, c) => I.in_model.find((r) => r.model === m && Math.abs(r.cost - c) < 1e-9),
    wv: (m, v) => I.wrong_vol.find((r) => r.model === m && Math.abs(r.true_vol - v) < 1e-9),
    nq: (m) => I.noisy_quote.find((r) => r.model === m),
    cx: (t, e) => I.cross.find((r) => r.train === t && r.eval === e),
  };
  const sp = E && ((m, c) => E.spread.find((r) => r.model === m && Math.abs(r.cost - c) < 1e-9));
  // share of the network's edge over textbook WW that a hedger recovers
  const recovered = (row, k) => (row.hedgers.ww.price - row.hedgers[k].price) / (row.hedgers.ww.price - row.hedgers.nn.price);
  const regret = (t) => Math.max(...["gbm", "heston", "merton"].map((e) => cx(t, e).nn.price - cx(t, e).oracle_price));
  return { R, E, at, cx, wv, fr, obj, info, sp, recovered, regret, costs: R.config.costs };
}

export function renderNote(el, R, nets, E, RD, A, WF, DG, Q, L) {
  const D = dataset(R, E);
  D.RD = RD; D.nets = nets; D.WF = WF; D.DG = DG; D.L = L;
  const n = R.config.n_paths.toLocaleString("en-US");
  const hasExt = !!E, F = FINDINGS(D, { f, saved, ciTxt, MODEL, bp });

  el.innerHTML = `
  <h2 id="study">The study</h2>
  <p>Each question opens to its method, charts and tables. The line under it is the answer. <button class="btn btn-sm" id="study-all" aria-pressed="false">Open all</button></p>

  <h3 id="fig-how">How does the neural hedger work, and how is it judged?</h3>
  <p>Every comparison runs all hedgers on the same ${n} fresh simulated paths, so differences are paired. Network results are the
  <strong>mean over three independently trained seeds</strong>. Brackets are 95% intervals from a paired percentile bootstrap of that seed mean
  (${R.config.n_boot.toLocaleString("en-US")} resamples). Each table or figure is one family of tests; p-values come from the bootstrap standard error, and a difference is called
  significant only after a Holm (1979) correction for the number of tests in that family. We estimate entropic risk on a finite sample. With less than one share before a lognormal final move, a short call can have infinite population exponential loss. Interpret these scores alongside the mean loss in the worst 5% (CVaR 95). It counts the average loss,
  transaction costs and tail risk together. Lower is better. In the tables, bold is the best value in its row or group and a star (*) marks a difference that is significant after the correction.</p>

  <figure class="wide"><div class="scroll">${SCHEMA}</div>
    <figcaption>How the neural hedger works. The network does not choose the position; it chooses how far the position may drift from the Black-Scholes delta before a trade is worth its cost.
    Solid arrows: one trading day. Dashed: what one day passes to the next. Dotted: training.</figcaption></figure>

  <h3 id="fig-price">Does the network beat the classical formulas?</h3>
  ${F["fig-price"]?.text ?? ""}
  <figure>
    ${seg("f1-model", [["gbm", "GBM"], ["merton", "Jumps"], ["heston", "Heston"]], "Market model for the price chart")}
    <canvas id="f1"></canvas><div class="legend" id="f1-legend"></div>
    <figcaption>Finite-sample entropic score (entropic, a = 1) of a 30-day ATM call, S = K = 100, vol 20%, with 95% CIs; same paths at every cost.
    The Black-Scholes price is ${f(bsPrice(0.2), 3)}; everything above it is the price of hedging error, costs and risk.
    “Deep hedger” is the plain architecture of Buehler et al. (2019): it outputs the position directly from the state and the previous position, with the same features, size and training budget as the band network.</figcaption>
  </figure>
  <div class="scroll"><table id="t1"></table></div>

  <h3 id="fig-dh">Is it the network, or its shape?</h3>
  ${F["fig-dh"].text}

  <h3 id="fig-frontier">Where does the edge come from?</h3>
  ${F["fig-frontier"]?.text ?? ""}
  <figure>
    <div class="ctl-row">${seg("f5-model", [["gbm", "GBM"], ["merton", "Jumps"], ["heston", "Heston"]], "Market model for the frontier")}
    ${seg("f5-cost", R.config.frontier_costs.map((c) => [c, `${bp(c)} bp`]), "Cost for the frontier")}</div>
    <canvas id="f5"></canvas><div class="legend" id="f5-legend"></div>
    <figcaption>Each hedger is a point: average transaction cost paid (x) against the standard deviation of its hedging error before costs (y).
    The orange curve is the Whalley-Wilmott family as its band width is scaled from 0 (daily delta hedging: most cost, least risk, bottom right) to wider bands (up and to the left; the widest run off the top).
    A hedger <em>below</em> that curve gets less risk for the same cost: something no choice of width can buy. Hover a point for its numbers.</figcaption>
  </figure>

  <h3 id="fig-decomp">What is the saving made of?</h3>
  ${F["fig-decomp"]?.text ?? ""}
  <figure>
    ${seg("f6-cost", [[0.001, "10 bp"], [0.003, "30 bp"]], "Cost for the decomposition")}
    <div class="decomp" id="f6"></div>
    <figcaption>The finite-sample entropic score splits exactly into four parts: expected transaction cost + expected hedging loss + a variance term
    (aσ²/2, the whole risk premium if P&amp;L were Gaussian) + a tail term (the rest: skew, fat tails). Bars show how much each part of
    the <em>network's</em> price is below Whalley-Wilmott's (right = saving); each market has its own scale. Seed means.</figcaption>
  </figure>

  <h3 id="fig-grid">Where does the network win?</h3>
  ${F["fig-grid"]?.text ?? ""}
  <p>The network's saving against textbook Whalley-Wilmott, in % of WW's price, over the whole range it was trained on (seed means, ${R.grid.n_paths.toLocaleString("en-US")} paths per cell).
  Hatched cells are not significant after Holm correction across the grid.</p>
  <div class="grid3" id="f9"></div>
  <div class="hm-legend" id="f9-legend"></div>

  <h3 id="fig-distill">Can it be written as a formula?</h3>
  ${F["fig-distill"]?.text ?? ""}
  <p>Can the network be replaced by a formula? We regress the log distance of each band edge from delta, on the states the network visits,
  on the log of the textbook Whalley-Wilmott half-width W and the standardised moneyness z = log(S/K)/(σ√τ):</p>
  <p class="formula">upper = Δ + e<sup>u₀</sup> W<sup>u₁</sup> e<sup>u₂ z</sup> &nbsp;&nbsp; lower = Δ − e<sup>l₀</sup> W<sup>l₁</sup> e<sup>l₂ z</sup></p>
  <p>Six numbers per market. A pure regression copies the network's shape; it can be off where it matters. So the six numbers are then
  tuned directly on the hedging objective (300 Adam steps on fresh paths, starting from the regression). The table shows how much of the network's
  edge over textbook WW each version recovers. The rule runs in the lab above as “Two-line rule”.</p>
  <div class="scroll"><table id="t-distill"></table></div>
  <figure>
    ${seg("f4-model", [["gbm", "GBM"], ["merton", "Jumps"], ["heston", "Heston"]], "Market model for the band shape")}
    <canvas id="f4"></canvas><div class="legend" id="f4-legend"></div>
    <figcaption>No-trade band edges relative to BS delta, 15 trading days to expiry, 10 bp, vol 20%, computed in your browser from the exported weights.
    Whalley-Wilmott's band is symmetric by construction; the learned band and the rule are not.</figcaption>
  </figure>

  <h3 id="fig-objectives">Does the best hedge depend on who is hedging?</h3>
  ${F["fig-objectives"]?.text ?? ""}
  <p>The same network trained for different dealers: entropic risk with aversion a = 0.5, 1, 2 and 5, and expected shortfall (CVaR 95).
  Every network is scored under every criterion on the same paths (10 bp, vol 20%). Whalley-Wilmott gets the matching aversion in its width formula.
  Lower is better; the best value in each column is bold, and the network trained for that column is outlined.</p>
  ${seg("t3-model", [["gbm", "GBM"], ["merton", "Jumps"]], "Market model for the objectives table")}
  <div class="scroll"><table class="obj" id="t3"></table></div>
  <p class="hint" id="t3-note"></p>

  ${Q ? `<h3 id="fig-quotes">Does it also give a better quote, to buy and to sell?</h3><div id="quotes-sec"></div>` : ""}

  <h3 id="fig-cross">What if it is trained on the wrong market?</h3>
  ${F["fig-cross"]?.text ?? ""}
  <p>Each network is evaluated on paths from every model at 10 bp. Cells show the price saved against Whalley-Wilmott, which needs no training,
  so it is equally (mis)specified everywhere. Green: the network is significantly better after Holm correction. Red: significantly worse. Grey: can't tell.
  The last column is the worst-case <em>regret</em>: how much more expensive the network is than the network trained on the right model.</p>
  <div class="scroll"><table class="matrix" id="t2"></table></div>
  <figcaption style="margin-bottom:24px">Rows: training model. Columns: model generating the test paths. Below each cell: 95% CI, and how many of the three
  training seeds point the same way on their own.</figcaption>

  <h3 id="fig-vol">What if the volatility quote is wrong?</h3>
  ${F["fig-vol"]?.text ?? ""}
  <figure>
    <canvas id="f3"></canvas><div class="legend" id="f3-legend"></div>
    <figcaption>Every hedger uses 20% vol while the true level varies (10 bp). Solid with CIs: WW price minus the network's price.
    Dashed: how much cheaper the network would be if it were told the true vol.</figcaption>
  </figure>

  ${hasExt ? `
  <h3 id="fig-info">What is realised volatility worth, and who earns it?</h3>
  ${F["fig-info"]?.text ?? ""}
  <p>A network that also watches the path's realised volatility (an EWMA of squared returns, λ = 0.9) can correct a wrong quote. To tell apart the
  value of that <em>information</em> from the value of <em>learning</em>, the classical hedgers get the same input: BS delta and Whalley-Wilmott
  recomputed every day at the realised vol instead of the quote (“+RV”), and a tuned-width version of the latter. The fair comparison for the
  realised-vol network is WW +RV, tuned.</p>
  <figure>
    ${seg("f7-model", [["gbm", "GBM"], ["heston", "Heston"], ["merton", "Jumps"]], "Market model for the information chart")}
    <canvas id="f7"></canvas><div class="legend" id="f7-legend"></div>
    <figcaption>Quote stuck at 20% while the true vol varies (10 bp). y: each hedger's price minus the price of the base network <em>told</em> the true vol,
    i.e. the cost of the wrong quote. The “robust” and “+RV” networks were trained with a noisy quote and a movable band centre.</figcaption>
  </figure>
  <div class="scroll"><table id="t4"></table></div>

  <h3 id="fig-spread">What about a payoff the formulas were not built for?</h3>
  ${F["fig-spread"]?.text ?? ""}
  <p>Short the 100 call, long the 105 call. The payoff is capped, and gamma changes sign near 103, so the textbook band (driven by Γ²) collapses to
  zero width exactly where the hedge flips. A band network trained on the spread is compared with delta, textbook and tuned WW.</p>
  <figure>
    ${seg("f8-model", [["gbm", "GBM"], ["merton", "Jumps"], ["heston", "Heston"]], "Market model for the spread chart")}
    <canvas id="f8"></canvas><div class="legend" id="f8-legend"></div>
    <figcaption>Finite-sample entropic score of the short 100/105 call spread vs cost, 95% CIs, seed means.</figcaption>
  </figure>` : ""}

  <h3 id="fig-horizons">Do longer contracts and finer rebalancing change it?</h3>
  ${F["fig-horizons"]?.text ?? ""}
  <p>Does the edge survive a different contract? Separate networks were trained for a 60-day option rebalanced daily and for the 30-day option
  rebalanced twice a day (same budget, 3 seeds each), and compared with the classical hedgers at 10 bp. Leland's adjustment uses the actual rebalancing interval.</p>
  <div class="scroll"><table id="t5"></table></div>

  <h2 id="fig-real">Real markets</h2>
  <div id="real-body"></div>

  <h2 id="hard">Thirteen harder questions</h2>
  <div id="adv-body"></div>

  <h2 id="method">Method</h2>
  <ul>
    <li><strong>Contract.</strong> The dealer is short one European call (or a 100/105 call spread), S₀ = K = 100, 30 trading days (dt = 1/250), and rebalances daily.
    P&amp;L = Σ δₜ(Sₜ₊₁ − Sₜ) − c Σ |δₜ − δₜ₋₁| Sₜ − payoff, the convention of <code>pfhedge.nn.functional.pl</code>.</li>
    <li><strong>Markets</strong> (pfhedge generators), all with the same total vol: GBM; Merton jump-diffusion with 8 jumps a year,
    log-jump size N(−2%, 4%²) and diffusive vol set so total variance matches; Heston (Andersen QE) with v₀ = θ = vol² and the S&amp;P 500 estimates of
    Aït-Sahalia and Kimmel (2007): κ = 5.07, ξ = 0.48, ρ = −0.767. These are physical-measure dynamics, which is what a hedger faces.</li>
    <li><strong>Classical hedgers</strong> see only spot, time to maturity, a quoted vol and the cost rate; nobody observes the jumps. The one exception is the
    Kallsen–Muhle-Karbe band under Heston, which is given the current variance and the Heston parameters: Black-Scholes at the expected average variance,
    centred on the minimum-variance hedge, with the small-cost band width of Kallsen and Muhle-Karbe (2015). With no vol-of-vol it reduces exactly to WW.
    BS delta rebalances every day. Leland (1985) rebalances every day to the delta at a cost-adjusted vol, σ²(1 + √(2/π)·2c/(σ√dt)).
    Whalley-Wilmott (1997) keeps the position inside delta ± (3cΓ²S/2a)^⅓. “Tuned” multiplies that half-width by a factor k ∈ [0.25, 3]
    chosen on ${R.config.tune_paths.toLocaleString("en-US")} separate tuning paths. “+RV” variants use the running realised vol in place of the quote.</li>
    <li><strong>Networks.</strong> The no-transaction band network (Imaki et al., 2021): a 3×32 ReLU MLP outputs the lower and upper distance of a band
    around delta, and the position is clipped into it. The deep-hedger ablation has the same MLP but outputs the position itself, from the same features
    plus the previous position. Optional extras: realised vol as a fifth input, and a third output that shifts the band centre.</li>
    <li><strong>Training.</strong> One network per market model, conditioned on (cost, vol) so a single network covers the sliders: each Adam step draws
    8 conditions (cost 0 with probability 0.15, else uniform up to 30 bp; vol uniform 15–35%) with 1,024 paths each; 2,000 steps, cosine schedule,
    gradient clipping. Objective: entropic risk (a = 1 unless stated) or CVaR 95. The original training queue uses three seeds per configuration, with seven additional seeds for the base GBM, Heston and mixture calls. The mixture network draws the market
    model at random for each condition. “Robust” and “+RV” networks see a quote with lognormal noise (sd 25%).</li>
    <li><strong>Evaluation.</strong> ${n} fresh paths per scenario, seeds disjoint from training and tuning. Seed-mean results, paired percentile bootstrap CIs,
    two-sided p-values from the bootstrap standard error, Holm correction within each family. Exact decomposition: price = E[cost] + E[−hedging error] + a·Var/2 + tail.</li>
  </ul>

  <h2 id="limits">Limitations</h2>
  <ul>
    <li>Mostly one contract (30 days, daily); the horizon study covers 60 days and twice-daily rebalancing for GBM and Heston only. Proportional costs except in the fixed-cost study.</li>
    <li>Dynamic programming gives numerical benchmarks on finite grids under GBM and Heston. Grid size, quadrature and the range of prices matter.
    The variance swap is marked with the physical Heston dynamics (no variance risk premium), and its 5× cost rate is an assumption.</li>
    <li>For a short call hedged with less than one share, the exact entropic risk is infinite under lognormal prices: the loss grows with the price and its exponential has no mean. Every finite number here comes from a finite sample or grid; at 20% vol over 30 days the region that matters lies far beyond any simulated path, but it is one more reason to read CVaR too.</li>
    <li>Entropic risk under jumps is dominated by a few extreme paths. Its CIs are wide and skewed, so read CVaR alongside it.</li>
    <li>WW is an asymptotic small-cost result for exponential utility under GBM. At 30 bp it is well outside the regime it was derived for, which is why a tuned width is also reported.</li>
    <li>The Heston parameters are published S&amp;P 500 estimates, but nothing here is fitted to option prices. ${D.RD ? "The real-data tests cover US stocks and thirteen exchange rates against the dollar, which move together, with one vol quote (trailing realised vol, no implied vol) and overlapping windows of a single history each. The US results of the first test were known when the second was designed." : "The study is run on simulated data; the real-data test is optional and was not run for this build."}</li>
    <li>The baseline networks do not see the Heston variance while the KMK band does, so KMK has an information advantage. Its band uses small-cost asymptotics and a frozen-v̄ approximation, not the exact Heston solution.</li>
    <li>The browser lab uses a JavaScript port of pfhedge's samplers with a different RNG. Its numbers match the Python study statistically (tested), not path for path; the hedgers themselves match path by path.</li>
  </ul>

  <h2 id="related">Related work</h2>
  <p>Hedging under proportional costs as a utility-indifference problem goes back to Hodges and Neuberger (1989); its optimal policy is a no-trade band,
  for which Hoggard, Whalley and Wilmott (1994) and Whalley and Wilmott (1997) give the small-cost asymptotics used here, generalised by Kallsen and Muhle-Karbe (2015).
  Leland (1985) is the classic adjusted-volatility shortcut, and Zakamouline (2006) solves the band numerically. Deep hedging (Buehler, Gonon, Teichmann and Wood, 2019)
  replaces the hedge with a network trained on simulated paths; the no-transaction band network (Imaki et al., 2021), which pfhedge implements, makes that network output
  the band itself. Related work hedges with reinforcement learning (Cao, Chen, Hull and Poulos, 2021) and under rough volatility (Horvath, Teichmann and Žurič, 2021).
  On robustness, Lütkebohmert, Schmidt and Sester (2022) train over parameter uncertainty, and He, Sutter and Gonon (2025) use distributional adversarial training.
  Ruf and Wang survey the field (2020) and show that simple regressions often match neural hedgers on real data (2022), which is why this study tunes its classical baselines
  and tries to distil the network into a formula.</p>

  <h2 id="refs">References</h2>
  <ol class="refs">
    <li>Aït-Sahalia, Y. and Kimmel, R. (2007). Maximum likelihood estimation of stochastic volatility models. <em>Journal of Financial Economics</em> 83(2), 413–452.</li>
    <li>Almgren, R. and Chriss, N. (2001). Optimal execution of portfolio transactions. <em>Journal of Risk</em> 3(2), 5–39.</li>
    <li>Andersen, L. (2008). Simple and efficient simulation of the Heston stochastic volatility model. <em>J. Computational Finance</em> 11(3), 1–42.</li>
    <li>Bayer, C., Friz, P. and Gatheral, J. (2016). Pricing under rough volatility. <em>Quantitative Finance</em> 16(6), 887–904.</li>
    <li>Bennedsen, M., Lunde, A. and Pakkanen, M. S. (2017). Hybrid scheme for Brownian semistationary processes. <em>Finance and Stochastics</em> 21(4), 931–965. <a href="https://arxiv.org/abs/1507.03004">arXiv:1507.03004</a></li>
    <li>Buehler, H., Gonon, L., Teichmann, J. and Wood, B. (2019). Deep hedging. <em>Quantitative Finance</em> 19(8), 1271–1291. <a href="https://arxiv.org/abs/1802.03042">arXiv:1802.03042</a></li>
    <li>Buehler, H., Murray, P., Pakkanen, M. S. and Wood, B. (2021). Deep hedging: learning to remove the drift under trading frictions with minimal equivalent near-martingale measures. <a href="https://arxiv.org/abs/2111.07844">arXiv:2111.07844</a></li>
    <li>Cao, J., Chen, J., Hull, J. and Poulos, Z. (2021). Deep hedging of derivatives using reinforcement learning. <em>J. Financial Data Science</em> 3(1), 10–27. <a href="https://arxiv.org/abs/2103.16409">arXiv:2103.16409</a></li>
    <li>Broadie, M., Glasserman, P. and Kou, S. (1997). A continuity correction for discrete barrier options. <em>Mathematical Finance</em> 7(4), 325–349.</li>
    <li>Carbonneau, A. and Godin, F. (2021). Equal risk pricing of derivatives with deep hedging. <em>Quantitative Finance</em> 21(4), 593–608. <a href="https://arxiv.org/abs/2002.08492">arXiv:2002.08492</a></li>
    <li>Chen, J., Cheng, I.-H., Hull, J., Li, L., Poulos, Z., Shi, J., Veneris, A. and Wang, Z. (2026). Risk-sensitive reinforcement learning for an options market maker: an empirical study with real S&amp;P 500 options. <a href="https://arxiv.org/abs/2611.10956">arXiv:2611.10956</a></li>
    <li>Clewlow, L. and Hodges, S. (1997). Optimal delta-hedging under transactions costs. <em>J. Economic Dynamics and Control</em> 21(8–9), 1353–1376.</li>
    <li>Davis, M. H. A., Panas, V. G. and Zariphopoulou, T. (1993). European option pricing with transaction costs. <em>SIAM J. Control and Optimization</em> 31(2), 470–493.</li>
    <li>Gatheral, J., Jaisson, T. and Rosenbaum, M. (2018). Volatility is rough. <em>Quantitative Finance</em> 18(6), 933–949. <a href="https://arxiv.org/abs/1410.3394">arXiv:1410.3394</a></li>
    <li>Hansen, P. R., Lunde, A. and Nason, J. M. (2011). The model confidence set. <em>Econometrica</em> 79(2), 453–497.</li>
    <li>He, G., Sutter, T. and Gonon, L. (2025). Distributional adversarial attacks and training in deep hedging. NeurIPS 2025. <a href="https://arxiv.org/abs/2508.14757">arXiv:2508.14757</a></li>
    <li>Heston, S. L. (1993). A closed-form solution for options with stochastic volatility. <em>Review of Financial Studies</em> 6(2), 327–343.</li>
    <li>Hodges, S. D. and Neuberger, A. (1989). Optimal replication of contingent claims under transaction costs. <em>Review of Futures Markets</em> 8, 222–239.</li>
    <li>Hoggard, T., Whalley, A. E. and Wilmott, P. (1994). Hedging option portfolios in the presence of transaction costs. <em>Advances in Futures and Options Research</em> 7, 21–35.</li>
    <li>Holm, S. (1979). A simple sequentially rejective multiple test procedure. <em>Scandinavian Journal of Statistics</em> 6(2), 65–70.</li>
    <li>Horvath, B., Teichmann, J. and Žurič, Ž. (2021). Deep hedging under rough volatility. <em>Risks</em> 9(7), 138. <a href="https://arxiv.org/abs/2102.01962">arXiv:2102.01962</a></li>
    <li>Imaki, S., Imajo, K., Ito, K., Minami, K. and Nakagawa, K. (2021). No-transaction band network: a neural network architecture for efficient deep hedging. <a href="https://arxiv.org/abs/2103.01775">arXiv:2103.01775</a></li>
    <li>Kallsen, J. and Muhle-Karbe, J. (2015). Option pricing and hedging with small transaction costs. <em>Mathematical Finance</em> 25(4), 702–723. <a href="https://arxiv.org/abs/1209.2555">arXiv:1209.2555</a></li>
    <li>Koza, J. R. (1992). <em>Genetic Programming: On the Programming of Computers by Means of Natural Selection</em>. MIT Press.</li>
    <li>Korn, R. (1998). Portfolio optimisation with strictly positive transaction costs and impulse control. <em>Finance and Stochastics</em> 2(2), 85–114.</li>
    <li>Leland, H. E. (1985). Option pricing and replication with transactions costs. <em>Journal of Finance</em> 40(5), 1283–1301.</li>
    <li>Lakshminarayanan, B., Pritzel, A. and Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. <em>NeurIPS</em> 30. <a href="https://arxiv.org/abs/1612.01474">arXiv:1612.01474</a></li>
    <li>Levy, E. (1992). Pricing European average rate currency options. <em>J. International Money and Finance</em> 11(5), 474–491.</li>
    <li>Lütkebohmert, E., Schmidt, T. and Sester, J. (2022). Robust deep hedging. <em>Quantitative Finance</em> 22(8), 1465–1480. <a href="https://arxiv.org/abs/2106.10024">arXiv:2106.10024</a></li>
    <li>McCrickerd, R. and Pakkanen, M. S. (2018). Turbocharging Monte Carlo pricing for the rough Bergomi model. <em>Quantitative Finance</em> 18(11), 1877–1886. <a href="https://arxiv.org/abs/1708.02563">arXiv:1708.02563</a></li>
    <li>Merton, R. C. (1976). Option pricing when underlying stock returns are discontinuous. <em>J. Financial Economics</em> 3, 125–144.</li>
    <li>Ruf, J. and Wang, W. (2020). Neural networks for option pricing and hedging: a literature review. <em>J. Computational Finance</em> 24(1). <a href="https://arxiv.org/abs/1911.05620">arXiv:1911.05620</a></li>
    <li>Ruf, J. and Wang, W. (2022). Hedging with linear regressions and neural networks. <em>J. Business &amp; Economic Statistics</em> 40(4), 1442–1454. <a href="https://arxiv.org/abs/2004.08891">arXiv:2004.08891</a></li>
    <li>Schmidt, M. and Lipson, H. (2009). Distilling free-form natural laws from experimental data. <em>Science</em> 324(5923), 81–85.</li>
    <li>Whalley, A. E. and Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. <em>Mathematical Finance</em> 7(3), 307–324.</li>
    <li>Zakamouline, V. (2006). European option pricing and hedging with both fixed and proportional transaction costs. <em>J. Economic Dynamics and Control</em> 30(1), 1–25.</li>
    <li>Zernikov, K. (2026). What does deep hedging actually learn? Delta corrections, regime fragility, and symbolic distillation. <a href="https://arxiv.org/abs/2605.21696">arXiv:2605.21696</a></li>
  </ol>

  <h2 id="reproduce">Reproduce</h2>
  <p>The original pipeline trains 246 neural checkpoints. The CVaR extension has 85 more, including fine-tunes. Only 20 networks trade together in the registered test.</p>
  <p>Follow the <a href="https://github.com/kido-ops/deep-hedging-lab#reproduce">setup and inventory</a>. For CVaR and B3, first <a href="https://github.com/kido-ops/deep-hedging-lab/blob/main/FOLLOWUP.md#reproduction">download the inputs</a> and set INPUTS. Choose one run. Retraining overwrites weights.</p>
  <pre># Original study
scripts/reproduce.sh
# CVaR and B3 with saved weights
scripts/run_followup.sh "$INPUTS"
# CVaR and B3 with retraining
TRAIN=1 scripts/run_followup.sh "$INPUTS"</pre>
  `;

  const pick = (id) => el.querySelector(`#${id} [aria-pressed=true]`).dataset.v;
  const draw = () => {
    const C = palette();
    drawPriceVsCost(el.querySelector("#f1"), el.querySelector("#f1-legend"), D.costs.map((c) => D.at(pick("f1-model"), c)), PRICE_KEYS, C);
    drawFrontier(el.querySelector("#f5"), el.querySelector("#f5-legend"), D.fr(pick("f5-model"), +pick("f5-cost")), C);
    drawDecomp(el.querySelector("#f6"), D, +pick("f6-cost"), C);
    drawBandShape(el.querySelector("#f4"), el.querySelector("#f4-legend"), nets, R.distilled, pick("f4-model"), C);
    drawWrongVol(el.querySelector("#f3"), el.querySelector("#f3-legend"), D, C);
    drawGrid(el.querySelector("#f9"), el.querySelector("#f9-legend"), D);
    if (hasExt) {
      drawInfo(el.querySelector("#f7"), el.querySelector("#f7-legend"), D, pick("f7-model"), C);
      drawPriceVsCost(el.querySelector("#f8"), el.querySelector("#f8-legend"), D.costs.map((c) => D.sp(pick("f8-model"), c)), SPREAD_KEYS, C);
    }
  };
  const tables = () => {
    tableMain(el.querySelector("#t1"), D);
    tableDistill(el.querySelector("#t-distill"), D);
    tableObjectives(el.querySelector("#t3"), el.querySelector("#t3-note"), D, pick("t3-model"));
    tableCross(el.querySelector("#t2"), D);
    tableHorizons(el.querySelector("#t5"), D);
    if (!el.querySelector("#real-body").childElementCount) renderReal(el.querySelector("#real-body"), D);
    if (!el.querySelector("#adv-body").childElementCount) renderAdvanced(el.querySelector("#adv-body"), A);
    if (hasExt) tableInfo(el.querySelector("#t4"), D);
  };
  el.querySelectorAll(".seg").forEach((g) => g.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    g.querySelectorAll("button").forEach((q) => q.setAttribute("aria-pressed", q === b));
    draw(); tables();
  }));
  window.addEventListener("redraw-note", draw);
  draw(); tables();
  if (Q) renderQuotes(el.querySelector("#quotes-sec"), Q);
  fold(["method", "limits", "related", "refs", "reproduce"].map((k) => el.querySelector(`#${k}`)), (k) => ({ limits: "What these results do not show.", method: "Contract, markets, hedgers, training and statistics.", related: "Where these ideas come from.", refs: "Papers cited on this page.", reproduce: "Commands to run everything again." }[k]));
  fold([...el.querySelectorAll("#study ~ h3[id^=fig-]")].filter((h) => !h.closest("details")), answers(D, F, Q));
  openAll(el.querySelector("#study-all"), el);
  const go = () => reveal(decodeURIComponent(location.hash.slice(1)));
  window.addEventListener("hashchange", go); go();
  let figs = 0; el.querySelectorAll("figure > figcaption").forEach((c) => c.insertAdjacentHTML("afterbegin", `<b class="fig-n">Figure ${++figs}.</b>`));
  // mark tables that have more to the right, so the edge shows a shadow
  const edge = (b) => b.classList.toggle("more", b.scrollWidth - b.clientWidth - b.scrollLeft > 4);
  el.querySelectorAll(".scroll td.num").forEach((c) => { if (c.textContent.includes("[")) c.classList.add("ci"); });  // interval may wrap under its value
  const boxes = [...el.querySelectorAll(".scroll")], seen = new ResizeObserver((es) => es.forEach((e) => edge(e.target.closest(".scroll"))));
  boxes.forEach((b) => { b.addEventListener("scroll", () => edge(b), { passive: true }); seen.observe(b); if (b.firstElementChild) seen.observe(b.firstElementChild); });
  for (const [id, name] of [["t1", "in-model-10bp"], ["t-distill", "distilled-rule"], ["t3", "objectives"], ["t2", "cross-model"], ["t4", "information"], ["t5", "horizons"], ["t6", "real-data"]])
    attachCSV(el.querySelector(`#${id}`), `deep-hedging-lab-${name}.csv`);
}

// ---------- palette: colour follows the entity everywhere on the page ----------
function palette() {
  return {
    delta: css("--delta"), leland: css("--leland"), ww: css("--ww"), ww_tuned: css("--ww"), nn: css("--nn"), nn_mix: css("--ink"),
    dh: css("--ink"), distilled: css("--nn"), distilled_reg: css("--nn"), distilled_common: css("--nn"), rv: css("--rv"), robust: css("--nn"), kmk: css("--ww"),
    ww_rv: css("--rv"), ww_rv_tuned: css("--rv"), delta_rv: css("--rv"),
    gbm: css("--accent"), merton: css("--bad"), heston: css("--nn"), muted: css("--muted"), ink: css("--ink"),
  };
}
const NAME = {
  naked: "Unhedged", delta: "BS delta", leland: "Leland", ww: "Whalley-Wilmott", ww_tuned: "WW, tuned width", nn: "Neural band",
  nn_mix: "Neural band, mixture", dh: "Deep hedger (no band)", distilled: "Two-line rule", distilled_reg: "Two-line rule, regression only",
  delta_rv: "BS delta +RV", ww_rv: "WW +RV", ww_rv_tuned: "WW +RV, tuned", robust: "Neural, robust", rv: "Neural +RV", informed: "Neural, told true vol",
  kmk: "KMK band (sees variance)", distilled_common: "Two-line rule, one for all markets",
  nn_gbm: "Network (GBM-trained)", nn_heston: "Network (Heston-trained)", nn_merton: "Network (jump-trained)", nn_mixture: "Network (mixture)",
  rv_gbm: "Network +RV (GBM)", rv_heston: "Network +RV (Heston)", rv_mixture: "Network +RV (mixture)",
};
const DASH = { leland: [5, 3], ww_tuned: [5, 3], dh: [2, 3], distilled: [2, 2], ww_rv_tuned: [5, 3], robust: [5, 3], kmk: [6, 2, 2, 2] };
// one marker per method, the same in every figure; open = tuned or distilled variants
const MARK = { delta: "square", leland: "square", ww: "triangle", ww_tuned: "triangle", dh: "diamond", nn: "circle", nn_mix: "circle", distilled: "down", kmk: "cross", ww_rv_tuned: "triangle", robust: "diamond", rv: "square" };
const OPEN = new Set(["leland", "ww_tuned", "nn_mix", "distilled", "ww_rv_tuned", "robust"]);
const look = (k, C) => ({ color: C[k], marker: MARK[k] || "circle", open: OPEN.has(k) });
const PRICE_KEYS = ["delta", "leland", "ww", "ww_tuned", "dh", "nn"];
const SPREAD_KEYS = ["delta", "ww", "ww_tuned", "nn"];
const tipFmt = (v) => v.toFixed(3);

function drawPriceVsCost(canvas, leg, rows, keys, C) {
  const x = rows.map((r) => bp(r.cost));
  const off = Object.fromEntries(keys.map((k, i) => [k, (i - (keys.length - 1) / 2) * 0.35]));
  drawChart(canvas, {
    series: keys.map((k) => ({ x: x.map((v) => v + off[k]), y: rows.map((r) => r.hedgers[k].price), color: C[k], width: 1.5, dash: DASH[k] || [] })),
    errors: keys.map((k) => ({ x: x.map((v) => v + off[k]), y: rows.map((r) => r.hedgers[k].price), lo: rows.map((r) => r.hedgers[k].price_ci[0]), hi: rows.map((r) => r.hedgers[k].price_ci[1]), ...look(k, C), name: NAME[k] })),
    xLabel: "transaction cost (bp)", yLabel: "finite-sample entropic score", xTicks: x, xPad: 0.05, yFmt: (v) => v.toFixed(1),
    hoverX: x, tipTitle: (v) => `${v} bp`, tipFmt,
  });
  legend(leg, keys.map((k) => ({ label: NAME[k], dash: DASH[k], ...look(k, C) })));
}

function drawFrontier(canvas, leg, F, C) {
  const ww = F.points.filter((p) => p.name === "ww");
  const pt = (p, extra) => ({
    x: p.cost_paid, y: p.he_std, color: C[p.name === "nn_seed" ? "nn" : p.name] || C.ww,
    marker: MARK[p.name === "nn_seed" ? "nn" : p.name], name: p.name === "ww" ? (p.k === 0 ? "BS delta (WW × 0)" : `WW × ${p.k}`) : p.name === "nn_seed" ? "Neural band, one seed" : NAME[p.name],
    tip: [["cost paid", p.cost_paid.toFixed(3)], ["hedging-error sd", p.he_std.toFixed(3)], ["price", p.price.toFixed(3)]], ...extra,
  });
  const special = { nn: { r: 6, text: "Neural band", textPos: "below" }, dh: { r: 5, hollow: true }, distilled: { r: 5, hollow: true },
    leland: { r: 4.5 }, ww_tuned: { r: 5, hollow: true }, nn_mix: { r: 4.5, hollow: true }, nn_seed: { r: 3, hollow: true } };
  const points = [
    ...ww.map((p) => pt(p, { r: p.k === 1 ? 5 : 3.5, textPos: p.k === 0 ? "below" : undefined, text: p.k === 0 ? "daily delta" : p.k === 1 ? "WW" : "" })),
    ...F.points.filter((p) => p.name !== "ww").map((p) => pt(p, special[p.name] || {})),
  ];
  // frame the interesting region: very wide WW bands shoot up in risk and would flatten everything else
  const inFrame = points.filter((p, i) => i >= ww.length || ww[i].k <= 1.4);
  const ys = inFrame.map((p) => p.y), xs = points.map((p) => p.x);
  const yPad = (Math.max(...ys) - Math.min(...ys)) * 0.08;
  drawChart(canvas, {
    series: [{ x: ww.map((p) => p.cost_paid), y: ww.map((p) => p.he_std), color: C.ww, width: 2 }],
    points, hover: "nearest", yDomain: [Math.min(...ys) - yPad, Math.max(...ys) + yPad], xDomain: [Math.min(...xs), Math.max(...xs)], xLabel: "average transaction cost paid", yLabel: "sd of hedging error", xPad: 0.04,
    xFmt: (v) => v.toFixed(2), yFmt: (v) => v.toFixed(2), height: 340,
  });
  legend(leg, [
    { label: "Whalley-Wilmott, width scaled × 0 … 4.5", color: C.ww, marker: "triangle" }, { label: "Neural band (seed mean; small: each seed)", color: C.nn, marker: "circle", line: false },
    { label: "Deep hedger", color: C.dh, marker: "diamond", open: true, line: false }, { label: "Two-line rule", color: C.distilled, marker: "down", open: true, line: false }, { label: "Leland", color: C.leland, marker: "square", line: false },
  ]);
}

function drawDecomp(host, D, cost, C) {
  const parts = [["cost", "Transaction costs"], ["hedge", "Expected hedging loss"], ["variance", "Variance (aσ²/2)"], ["tail", "Tail (beyond Gaussian)"]];
  const models = ["gbm", "heston", "merton"];
  const rows = models.map((m) => {
    const h = D.at(m, cost).hedgers;
    const s = parts.map(([k]) => h.ww.decomp[k] - h.nn.decomp[k]);
    return { m, s, total: h.ww.price - h.nn.price, ww_price: h.ww.price, ww: h.ww.decomp, nn: h.nn.decomp };
  });
  const bar = (v, max) => {
    const w = (50 * Math.abs(v)) / max;
    return `<span class="dc-bar ${v >= 0 ? "pos" : "neg"}" style="${v >= 0 ? `left:50%` : `left:${50 - w}%`};width:${w}%"></span>`;
  };
  const cellHtml = (r, k, lbl, i) => `<div class="dc-cell" title="${MODEL[r.m]} · ${lbl}: WW ${r.ww[k].toFixed(3)}, network ${r.nn[k].toFixed(3)}, saving ${f(r.s[i], 3)}">
      <span class="dc-track"><span class="dc-zero"></span>${bar(r.s[i], Math.max(...r.s.map(Math.abs)) || 1)}</span><span class="dc-val">${f(r.s[i], 3)}</span></div>`;
  host.innerHTML = `<div class="dc-head"></div>${rows.map((r) => `<div class="dc-head">${MODEL[r.m]}</div>`).join("")}` +
    parts.map(([k, lbl], i) => `<div class="dc-lbl">${lbl}</div>${rows.map((r) => cellHtml(r, k, lbl, i)).join("")}`).join("") +
    `<div class="dc-lbl dc-total">Total saving</div>${rows.map((r) => `<div class="dc-cell dc-total"><span class="dc-val">${f(r.total, 3)}</span>
      <span class="dc-sub">${Math.round((100 * r.total) / r.ww_price)}% of WW's price</span></div>`).join("")}`;
}

function drawBandShape(canvas, leg, nets, distilled, m, C) {
  const tau = 15 * DT, cost = 0.001, vol = 0.2, mny = Array.from({ length: 61 }, (_, i) => 0.88 + i * 0.004);
  const ww = mny.map((s) => wwWidth(Math.log(s), tau, vol, cost));
  const net = mny.map((s) => { const lm = Math.log(s), d = bsDelta(lm, tau, vol), [lo, hi] = nnBand(nets[m], lm, tau, vol, cost); return [hi - d, lo - d]; });
  const series = [
    { x: mny, y: ww, color: C.ww, width: 2.2, name: "WW upper" }, { x: mny, y: ww.map((w) => -w), color: C.ww, width: 2.2, name: "WW lower" },
    { x: mny, y: net.map((q) => q[0]), color: C.nn, width: 2.2, name: "Network upper" }, { x: mny, y: net.map((q) => q[1]), color: C.nn, width: 2.2, name: "Network lower" },
  ];
  const rule = distilled && distilled[m];
  if (rule) {
    const b = mny.map((s) => { const lm = Math.log(s), d = bsDelta(lm, tau, vol), [lo, hi] = ruleBand(rule.refined, lm, tau, vol, cost); return [hi - d, lo - d]; });
    series.push({ x: mny, y: b.map((q) => q[0]), color: C.nn, width: 1.8, dash: [2, 2], name: "Rule upper" }, { x: mny, y: b.map((q) => q[1]), color: C.nn, width: 1.8, dash: [2, 2], name: "Rule lower" });
  }
  drawChart(canvas, { series, xLabel: "moneyness S/K", yLabel: "band edge − delta", zeroLine: true, yFmt: (v) => v.toFixed(2), xFmt: (v) => v.toFixed(2), tipTitle: (v) => `S/K = ${v.toFixed(3)}`, tipFmt });
  legend(leg, [{ label: "Whalley-Wilmott", color: C.ww }, { label: `Network (${MODEL[m]})`, color: C.nn }, ...(rule ? [{ label: "Two-line rule", color: C.nn, dash: true }] : [])]);
}

function drawWrongVol(canvas, leg, D, C) {
  const vols = D.R.config.true_vols, pv = vols.map((v) => Math.round(v * 100));
  const sh = { gbm: -0.3, heston: 0.3 };
  drawChart(canvas, {
    errors: ["gbm", "heston"].map((mm) => {
      const s = vols.map((v) => saved(D.wv(mm, v).tests.nn_vs_ww));
      return { x: pv.map((p) => p + sh[mm]), y: s.map((q) => q.v), lo: s.map((q) => q.lo), hi: s.map((q) => q.hi), color: C[mm], marker: mm === "gbm" ? "circle" : "square", name: `${MODEL[mm]}: saved vs WW` };
    }),
    series: ["gbm", "heston"].flatMap((mm) => [
      { x: pv.map((p) => p + sh[mm]), y: vols.map((v) => saved(D.wv(mm, v).tests.nn_vs_ww).v), color: C[mm], width: 1.5 },
      { x: pv, y: vols.map((v) => D.wv(mm, v).hedgers.nn.price - D.wv(mm, v).hedgers.nn_informed.price), color: C[mm], width: 1.5, dash: [5, 4], name: `${MODEL[mm]}: cost of wrong vol` },
    ]),
    xLabel: "true vol (%), hedgers assume 20%", yLabel: "price difference", xTicks: pv, xPad: 0.04, zeroLine: true, yFmt: (v) => v.toFixed(1),
    vlines: [{ x: 20, color: C.muted }], hoverX: pv, tipTitle: (v) => `true vol ${v}%`, tipFmt,
  });
  legend(leg, [{ label: "GBM: saved vs WW", color: C.gbm, marker: "circle" }, { label: "Heston: saved vs WW", color: C.heston, marker: "square" }, { label: "dashed: cost of not knowing vol", color: C.muted, dash: true }]);
}

const INFO_KEYS = ["ww_tuned", "ww_rv_tuned", "nn", "robust", "rv"];
function drawInfo(canvas, leg, D, m, C) {
  const vols = D.R.config.true_vols, pv = vols.map((v) => Math.round(v * 100));
  const rows = vols.map((v) => D.info.wv(m, v));
  drawChart(canvas, {
    series: INFO_KEYS.map((k) => ({ x: pv, y: rows.map((r) => r.hedgers[k].price - r.hedgers.informed.price), color: C[k], width: k === "rv" || k === "nn" ? 2.2 : 1.6, dash: DASH[k] || [], name: NAME[k], dots: true, ...look(k, C) })),
    xLabel: "true vol (%), quote stuck at 20%", yLabel: "price − informed network", xTicks: pv, xPad: 0.04, zeroLine: true, yFmt: (v) => v.toFixed(2),
    vlines: [{ x: 20, color: C.muted }], tipTitle: (v) => `true vol ${v}%`, tipFmt,
  });
  legend(leg, INFO_KEYS.map((k) => ({ label: NAME[k], dash: DASH[k], ...look(k, C) })));
}

// ---------- tables ----------
const cls = (s) => (s.good ? "good" : s.bad ? "bad" : "");
function tableMain(t, D) {
  const all = ["delta", "leland", "ww", "ww_tuned", "kmk", "dh", "nn", "nn_mix", "distilled", "distilled_common"];
  t.innerHTML = `<thead><tr><th>Model (10 bp)</th><th>Hedger</th><th>Price</th><th>95% CI</th><th>CVaR 95</th><th>Cost paid</th><th>Turnover</th></tr></thead><tbody>` +
    ["gbm", "heston", "merton"].flatMap((mm) => {
      const row = D.at(mm, 0.001), keys = all.filter((k) => row.hedgers[k]), best = Math.min(...keys.map((k) => row.hedgers[k].price));
      return keys.map((k, i) => {
        const h = row.hedgers[k];
        return `<tr${i === 0 ? ' class="grp"' : ""}><td>${i === 0 ? MODEL[mm] : ""}</td><td style="text-align:left">${NAME[k]}</td>
        <td class="num ${h.price === best ? "best" : ""}">${f(h.price, 3)}</td><td class="num muted">[${f(h.price_ci[0], 3)}, ${f(h.price_ci[1], 3)}]</td>
        <td class="num">${f(h.cvar95, 3)}</td><td class="num">${f(h.cost_paid, 3)}</td><td class="num">${f(h.turnover, 2)}</td></tr>`;
      });
    }).join("") + `</tbody>`;
}

function tableDistill(t, D) {
  const ms = ["gbm", "heston", "merton"];
  const cell = (m, c, k) => { const r = D.at(m, c); return `${f(r.hedgers[k].price, 3)} <span class="cell-ci">${Math.round(100 * D.recovered(r, k))}% of edge</span>`; };
  t.innerHTML = `<thead><tr><th>Model</th><th>Regression R² (upper / lower)</th><th>Refined coefficients u / l</th>
    <th>10 bp: WW → network</th><th>10 bp: regression rule</th><th>10 bp: refined rule</th><th>10 bp: one rule for all</th><th>30 bp: regression</th><th>30 bp: refined</th><th>30 bp: one rule for all</th></tr></thead><tbody>` +
    ms.map((m) => {
      const r = D.R.distilled[m], a = D.at(m, 0.001), b = D.at(m, 0.003);
      return `<tr><td>${MODEL[m]}</td><td class="num">${r.regression.r2_up.toFixed(2)} / ${r.regression.r2_lo.toFixed(2)}</td>
      <td class="num small">(${r.refined.up.map((v) => v.toFixed(2)).join(", ")})<br>(${r.refined.lo.map((v) => v.toFixed(2)).join(", ")})</td>
      <td class="num">${f(a.hedgers.ww.price, 3)} → ${f(a.hedgers.nn.price, 3)}</td>
      <td class="num">${cell(m, 0.001, "distilled_reg")}</td><td class="num">${cell(m, 0.001, "distilled")}</td><td class="num">${cell(m, 0.001, "distilled_common")}</td>
      <td class="num">${cell(m, 0.003, "distilled_reg")}</td><td class="num">${cell(m, 0.003, "distilled")}</td><td class="num">${cell(m, 0.003, "distilled_common")}</td></tr>`;
    }).join("") + (D.R.distilled.mixture ? `<tr class="grp"><td>One rule for all</td><td class="num">${D.R.distilled.mixture.regression.r2_up.toFixed(2)} / ${D.R.distilled.mixture.regression.r2_lo.toFixed(2)}</td>
      <td class="num small">(${D.R.distilled.mixture.refined.up.map((v) => v.toFixed(2)).join(", ")})<br>(${D.R.distilled.mixture.refined.lo.map((v) => v.toFixed(2)).join(", ")})</td>
      <td colspan="7" class="muted" style="text-align:left">Fitted to the mixture-trained network and tuned on paths from all three markets; its results are the “one rule for all” columns above.</td></tr>` : "") + `</tbody>`;
}

const OBJ_ROWS = [["a0.5", "Neural, a = 0.5"], ["base", "Neural, a = 1"], ["a2", "Neural, a = 2"], ["a5", "Neural, a = 5"], ["cvar", "Neural, CVaR 95"],
  ["ww_a0.5", "WW, a = 0.5"], ["ww_a1.0", "WW, a = 1"], ["ww_a2.0", "WW, a = 2"], ["ww_a5.0", "WW, a = 5"], ["delta", "BS delta"]];
const OBJ_COLS = [["ent0.5", "Entropic a=0.5", "a0.5"], ["entropic", "Entropic a=1", "base"], ["ent2", "Entropic a=2", "a2"], ["ent5", "Entropic a=5", "a5"], ["cvar95", "CVaR 95", "cvar"]];
function tableObjectives(t, note, D, m) {
  const O = D.obj(m), T = O.table;
  t.innerHTML = `<thead><tr><th>Hedger ↓ / scored by →</th>${OBJ_COLS.map(([, l]) => `<th>${l}</th>`).join("")}<th>Cost paid</th><th>Turnover</th></tr></thead><tbody>` +
    OBJ_ROWS.map(([k, l], i) => `<tr${i === 5 || i === 9 ? ' class="grp"' : ""}><td>${l}</td>${OBJ_COLS.map(([st, , own]) => {
      const best = Math.min(...OBJ_ROWS.map(([kk]) => T[kk][st]));
      return `<td class="num ${T[k][st] === best ? "best" : ""} ${k === own ? "own" : ""}">${f(T[k][st], 3)}</td>`;
    }).join("")}<td class="num">${f(T[k].cost_paid, 3)}</td><td class="num">${f(T[k].turnover, 2)}</td></tr>`).join("") + `</tbody>`;
  // does each specialist beat every other network on its own criterion (Holm-adjusted)?
  const wins = OBJ_COLS.map(([st, l, own]) => {
    const tests = Object.entries(O.tests).filter(([name]) => name.startsWith(`${own}_vs_`) && name.endsWith(`@${st}`) && !name.includes("ww_"));
    return [l, tests.filter(([, x]) => x.sig === -1).length, tests.length];
  });
  note.textContent = "Specialist significantly beats the other networks on its own criterion: " + wins.map(([l, w, n]) => `${l} ${w}/${n}`).join(" · ") + ".";
}

function tableCross(t, D) {
  const ms = ["gbm", "heston", "merton"], TRAIN = ["gbm", "heston", "merton", "mixture"];
  const agree = (row) => { const s = saved(row.tests.vs_ww); return row.seed_vs_ww.filter((d) => (s.good ? d[2] < 0 : s.bad ? d[1] > 0 : d[1] <= 0 && d[2] >= 0)).length; };
  const cell = (row) => {
    const s = saved(row.tests.vs_ww), k = s.good ? 1 : s.bad ? -1 : 0;
    const bg = k === 1 ? "color-mix(in srgb, var(--good) 18%, transparent)" : k === -1 ? "color-mix(in srgb, var(--bad) 18%, transparent)" : "transparent";
    return `<td style="background:${bg}" title="Holm-adjusted p = ${pTxt(s.p)}">${f(s.v, 3)}<span class="cell-ci">[${f(s.lo, 3)}, ${f(s.hi, 3)}] · ${agree(row)}/${row.seed_vs_ww.length}</span></td>`;
  };
  t.innerHTML = `<thead><tr><th>trained ↓ / tested →</th>${ms.map((mm) => `<th>${MODEL[mm]}</th>`).join("")}<th>Worst regret</th></tr></thead><tbody>` +
    TRAIN.map((tr) => `<tr${tr === "mixture" ? ' class="grp"' : ""}><td>${MODEL[tr]}</td>${ms.map((e) => cell(D.cx(tr, e))).join("")}<td>${f(D.regret(tr), 3)}</td></tr>`).join("") + `</tbody>`;
}

function tableInfo(t, D) {
  const keys = ["delta", "delta_rv", "ww_tuned", "ww_rv_tuned", "nn", "robust", "rv"];
  const scen = [
    ...["gbm", "heston", "merton"].map((m) => [`${MODEL[m]}, true vol 30%`, D.info.wv(m, 0.3)]),
    ...["gbm", "heston", "merton"].map((m) => [`${MODEL[m]}, true vol 15%`, D.info.wv(m, 0.15)]),
    ...["gbm", "heston", "merton"].map((m) => [`${MODEL[m]}, noisy quote`, D.info.nq(m)]),
    ...["gbm", "heston", "merton"].map((m) => [`${MODEL[m]}, true vol quoted`, D.info.at(m, 0.001)]),
  ];
  t.innerHTML = `<thead><tr><th>Scenario (10 bp)</th>${keys.map((k) => `<th>${NAME[k]}</th>`).join("")}<th>Learning: +RV net vs WW +RV tuned</th></tr></thead><tbody>` +
    scen.map(([l, r], i) => {
      const best = Math.min(...keys.map((k) => r.hedgers[k].price)), s = saved(r.tests.rv_vs_ww_rv_tuned);
      return `<tr${i % 3 === 0 ? ' class="grp"' : ""}><td>${l}</td>${keys.map((k) => `<td class="num ${r.hedgers[k].price === best ? "best" : ""}">${f(r.hedgers[k].price, 3)}</td>`).join("")}
      <td class="num ${cls(s)}">${ciTxt(s)}</td></tr>`;
    }).join("") + `</tbody>`;
}

// ---------- sensitivity grid: three small heatmaps, cost (rows) × vol (columns) ----------
function drawGrid(host, leg, D) {
  const G = D.R.grid, max = Math.max(...G.cells.map((c) => Math.abs(c.saving_pct))) || 1;
  // diverging: teal (network saves) / red (network costs more), grey near zero; text stays in ink tokens
  const col = (v) => `color-mix(in srgb, ${v >= 0 ? "var(--nn)" : "var(--bad)"} ${Math.round(8 + 72 * Math.sqrt(Math.abs(v) / max))}%, var(--panel))`;
  host.innerHTML = ["gbm", "heston", "merton"].map((m) => {
    const cells = G.cells.filter((c) => c.model === m);
    const head = `<div></div>${G.vols.map((v) => `<div class="g-h">${Math.round(v * 100)}%</div>`).join("")}`;
    const rows = G.costs.map((c) => `<div class="g-r">${Math.round(c * 1e4)} bp</div>` + G.vols.map((v) => {
      const x = cells.find((q) => q.cost === c && q.vol === v), sig = x.test.sig !== 0;
      return `<div class="g-c ${sig ? "" : "ns"}" style="background:${col(x.saving_pct)}" title="${MODEL[m]} · cost ${Math.round(c * 1e4)} bp · vol ${Math.round(v * 100)}%&#10;WW ${x.ww.toFixed(3)} → network ${x.nn.toFixed(3)}&#10;saving ${x.saving_pct.toFixed(2)}% ${sig ? "(significant)" : "(not significant)"}">${x.saving_pct.toFixed(1)}</div>`;
    }).join("")).join("");
    return `<div><p class="chart-title">${MODEL[m]}</p><div class="g-grid">${head}${rows}</div></div>`;
  }).join("");
  leg.innerHTML = `<span>Cells: saving in % of WW's price. Rows: cost; columns: true vol (quoted correctly).</span>
    <span class="g-key"><i style="background:${col(-max)}"></i>network costs more <i style="background:${col(0)}"></i>≈ 0 <i style="background:${col(max)}"></i>network saves <i class="ns-key"></i>not significant</span>`;
}

function tableHorizons(t, D) {
  const H = D.R.horizons, LBL = { "30d": "30 days, daily", "60d": "60 days, daily", "30d2x": "30 days, twice a day" };
  const keys = ["delta", "leland", "ww", "ww_tuned", "nn"];
  t.innerHTML = `<thead><tr><th>Model</th><th>Contract</th>${keys.map((k) => `<th>${NAME[k]}</th>`).join("")}<th>Network saved vs WW</th><th>vs tuned WW</th></tr></thead><tbody>` +
    H.map((r, i) => {
      const best = Math.min(...keys.map((k) => r.hedgers[k].price));
      const a = saved(r.tests.nn_vs_ww), b = saved(r.tests.nn_vs_ww_tuned);
      return `<tr${i % 3 === 0 ? ' class="grp"' : ""}><td>${i % 3 === 0 ? MODEL[r.model] : ""}</td><td style="text-align:left">${LBL[r.horizon]}</td>
      ${keys.map((k) => `<td class="num ${r.hedgers[k].price === best ? "best" : ""}">${f(r.hedgers[k].price, 3)}</td>`).join("")}
      <td class="num ${cls(a)}">${ciTxt(a)}</td><td class="num ${cls(b)}">${ciTxt(b)}</td></tr>`;
    }).join("") + `</tbody>`;
}

// The walk-forward test (dhlab.walkforward): networks trained for real markets against the selected classical rule chosen on the past.
const pp = (x, d = 1) => f(100 * x, d);  // scores are fractions of the option premium, shown in percent
function walkAnswer(W) {
  const s = (m) => saved(W.rows.find((r) => r.market === m && r.sample === "all" && r.cost === W.main_cost).tests.hist_vs_classical), us = s("us"), br = s("brl");
  return `${us.good || br.good ? "In part" : "Not reliably"}: trained on the past and tested on what came after, it saves ${pp(us.v)}% of the premium on US stocks and ${pp(br.v)}% on dollar/real${us.good || us.bad || br.good || br.bad ? "" : ", neither distinguishable from zero"}.`;
}
function renderWalk(host, W) {
  const row = (m, s, c = W.main_cost) => W.rows.find((r) => r.market === m && r.sample === s && r.cost === c);
  const us = row("us", "all"), br = row("brl", "all"), ct = W.control.find((c) => c.cost === W.main_cost);
  const S = (r) => saved(r.tests.hist_vs_classical), a = S(us), b = S(br), sim = { v: -ct.test.d[0], lo: -ct.test.d[2], hi: -ct.test.d[1] };
  const ci = (s) => `${pp(s.v)} [${pp(s.lo)}, ${pp(s.hi)}]`, say = (s) => (s.good ? "significantly cheaper" : s.bad ? "significantly dearer" : "not distinguishable");
  const folds = Object.entries(W.folds).map(([k, [from, to]]) => [k, to === "9999" ? `${from} on` : `${from}–${+to - 1}`]);
  const carry = row("brl_carry", "all");
  const lines = [["Simulated markets (control)", sim, ct.n, "sim"], ["US stocks, 1950 on", a, us.n, "main"], ...folds.map(([k, l]) => [l, S(row("us", k)), row("us", k).n, "sub"]),
    ["Dollar/real, 2000 on", b, br.n, "main"], ["interest differential removed", S(carry), carry.n, "sub"]];
  const lo = Math.min(...lines.map(([, s]) => s.lo)), hi = Math.max(...lines.map(([, s]) => s.hi)), X = (v) => (100 * (v - lo)) / (hi - lo);
  const good = folds.filter(([k]) => S(row("us", k)).good).map(([, l]) => l), bad = folds.filter(([k]) => S(row("us", k)).bad).map(([, l]) => l);
  host.innerHTML = `<p>Does the edge survive outside the simulator? To give the network a fair chance it was trained for real markets: first on simulated paths with
  vol from 5% to 60%, then on real US returns, always from <em>before</em> the period it is tested on. Its rival is the best of BS delta and Whalley-Wilmott (seven widths, quoted or realised vol),
  also chosen on past data only. Results are measured as a share of the option's premium, so a calm month and a crash count on the same scale. The plan was written down and committed before any of these results existed.</p>
  <p class="callout"><strong>${!a.good && !b.good ? "The edge is clear in simulation and does not show up reliably on real markets." : "Part of the edge survives on real markets."}</strong>
  On simulated markets the network's price is lower by ${pp(sim.v)}% of the premium. On US stocks it is ${say(a)} from the classical choice (${a.v >= 0 ? "" : "nominally dearer, "}saving ${ci(a)}), and on
  dollar/real, a market it never trained on, ${b.good || b.bad ? "it is " : ""}${say(b)}${b.good || b.bad ? "" : " either"} (saving ${ci(b)}).</p>
  <figure><p class="chart-title">Saved against the selected classical rule, in % of the premium, at ${bp(W.main_cost)} bp</p>
    <div class="forest" role="table" aria-label="Savings with 95% intervals">${lines.map(([l, s, n, k]) => `<div class="fr ${k}" role="row"><span class="fl" role="cell">${l}<small>${n.toLocaleString("en-US")} ${k === "sim" ? "paths" : "windows"}</small></span>
      <span class="ft" aria-hidden="true"><i class="z" style="left:${X(0)}%"></i><i class="b" style="left:${X(s.lo)}%;width:${X(s.hi) - X(s.lo)}%"></i><i class="d" style="left:${X(s.v)}%"></i></span>
      <span class="fv" role="cell">${ci(s)}</span></div>`).join("")}</div>
    <figcaption>Dot: estimate; bar: 95% interval; vertical line: no difference. To the right of the line the network is cheaper.</figcaption></figure>
  <p>${good.length ? `By period, the network is significantly cheaper than the classical choice in ${good.join(" and ")}${bad.length ? "" : " and significantly dearer in none"}.` : "In no single period is the network significantly cheaper."}
  ${folds.filter(([k]) => S(row("us", k)).good && row("us", k).hedgers.delta.price < row("us", k).hedgers.hist.price).map(([k, l]) => `Even so, plain BS delta did better than both in ${l} (${pp(row("us", k).hedgers.delta.price)} against ${pp(row("us", k).hedgers.hist.price)} for the network): the past had pointed to the wrong classical rule.`).join(" ")}
  ${W.costs.filter((c) => row("brl", "all", c).tests.hist_vs_classical.d[1] > 0).map((c) => `At ${bp(c)} bp on dollar/real the network does worse, by ${pp(row("brl", "all", c).tests.hist_vs_classical.d[0])}% of the premium; the interval excludes zero, though not after the correction for multiple tests.`).join(" ")}</p>
  <div class="scroll"><table id="t7"></table></div>
  <p class="hint">Price: what the dealer must charge, in % of the Black-Scholes premium at the quoted vol; CVaR 95: average loss in the worst 5% of windows, same unit. Lower is better.
  Intervals: moving-block bootstrap (blocks of ${W.block} windows), not adjusted for multiple tests; in the last two columns, a star marks differences that stay significant after the Holm correction. The simulated control was added afterwards, to check the method; it uses the network trained on simulations only, on the kind of market it was trained for. The US history had been seen in the first test below; dollar/real had not.
  Data: Kenneth R. French Data Library, © Eugene F. Fama and Kenneth R. French (aggregates only); Federal Reserve Board, H.10 release.</p>
  <p class="chart-title">In a crisis</p><p class="hint">Average loss over the 30 windows open on each date, in % of the premium, before the premium is received.</p>
  <div class="scroll"><table id="t8"></table></div>`;
  const M = { us: "US stocks", brl: "Dollar/real" }, keys = ["delta", "classical", "wide", "hist"], H = ["BS delta", "Best classical, chosen on the past", "Network, simulated training only", "Network, plus real past data"];
  host.querySelector("#t7").innerHTML = `<thead><tr><th>Market</th><th>Cost</th>${H.map((h) => `<th>${h}: price</th>`).join("")}<th>Network saved (price)</th><th>Network saved (CVaR 95)</th></tr></thead><tbody>`
    + ["us", "brl"].flatMap((m) => W.costs.map((c, i) => { const r = row(m, "all", c), x = S(r), y = saved(r.tests_cvar95.hist_vs_classical), best = Math.min(...keys.map((k) => r.hedgers[k].price));
      return `<tr${i === 0 ? ' class="grp"' : ""}><td>${i === 0 ? M[m] : ""}</td><td>${bp(c)} bp</td>${keys.map((k) => `<td class="num ${r.hedgers[k].price === best ? "best" : ""}">${pp(r.hedgers[k].price)}</td>`).join("")}
      <td class="num ${cls(x)}">${ci(x)}</td><td class="num ${cls(y)}">${ci(y)}</td></tr>`; })).join("") + "</tbody>";
  host.querySelector("#t8").innerHTML = `<thead><tr><th>Event</th><th>Date</th>${H.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>`
    + W.crises.map((c) => { const best = Math.min(...keys.map((k) => c[k])); return `<tr><td>${c.name}</td><td class="num">${c.day}</td>${keys.map((k) => `<td class="num ${c[k] === best ? "best" : ""}">${pp(c[k], 0)}</td>`).join("")}</tr>`; }).join("") + "</tbody>";
  for (const [id, name] of [["t7", "real-markets"], ["t8", "crises"]]) attachCSV(host.querySelector(`#${id}`), `deep-hedging-lab-${name}.csv`);
}

const SAMPLE = { in_range: "Quote within 15–35% (primary)", all: "All windows, quote clipped", "1926-1949": "Primary, 1926–1949", "1950-1999": "Primary, 1950–1999", "2000 on": "Primary, 2000 on" };
function renderReal(host, D) {
  const RD = D.RD;
  host.innerHTML = `${D.WF ? `<div><h3 id="real-walk">Does the edge survive on real markets?</h3><div id="real-wf"></div></div>` : ""}${D.L ? `<div><h3 id="fig-currencies">And on twelve currencies it never saw?</h3><div id="real-fx"></div></div>` : ""}<div id="real-why"></div><div id="real-main"></div><div id="own-data"></div>`;
  if (D.WF) renderWalk(host.querySelector("#real-wf"), D.WF);
  if (D.L) renderCurrencies(host.querySelector("#real-fx"), D.L);
  if (D.DG) renderDiag(host.querySelector("#real-why"), D.DG);
  fold([...host.querySelectorAll("#real-walk, #fig-currencies")], (id) => (id === "real-walk" ? walkAnswer(D.WF) : currencyAnswer(D.L)));
  const main = host.querySelector("#real-main");
  renderOwnData(host.querySelector("#own-data"), D.nets, D.WF);
  if (!RD) {
    main.innerHTML = `<p class="hint">Not run in this build. <code>python -m dhlab.realdata</code> runs every hedger on the US stock market since 1926.</p>`;
    return;
  }
  const keys = ["delta", "ww", "ww_tuned", "nn_mixture", "rv_mixture", "distilled_common"], M = RD.meta;
  const P = RD.rows.find((r) => r.sample === "in_range" && r.cost === RD.main_cost), a = saved(P.tests.nn_mixture_vs_ww_tuned), b = saved(P.tests_cvar95.nn_mixture_vs_ww_tuned);
  const late = RD.rows.filter((r) => r.sample === "1950-1999" || r.sample === "2000 on"), pc = (x) => `${Math.round(100 * x)}%`;
  const word = (s, good, bad, none) => (s.good ? good : s.bad ? bad : none);
  main.innerHTML = `${D.WF ? `<details class="q"><summary><h3 id="real-first">The first test: networks that had only seen simulations</h3>
    <p class="q-a">Not conclusive: the price saving comes from a few crashes, and there is none since 1950. This is why the test above was built.</p></summary>` : ""}
  <p>The networks were trained on simulated paths only. Here every hedger runs on the US stock market itself: ${M.n_windows.toLocaleString("en-US")} overlapping
  30-day windows from ${M.first_window.slice(0, 4)} to ${M.last_window.slice(0, 4)}, each rescaled to start at 100, with an at-the-money call sold on day 0. The series is the daily return of the US stocks on the three main exchanges,
  weighted by value, net of the T-bill rate. The vol quote is the trailing 21-day realised vol.</p>
  <p>Real markets are often calmer than the training range: in ${pc(M.share_below)} of the windows the quote is below 15%. The test fixed before the first run
  therefore uses only the ${P.n.toLocaleString("en-US")} windows with a quote between 15% and 35%, at ${bp(RD.main_cost)} bp, with the mixture network against WW with a tuned width.</p>
  <p><strong>${word(a, "The network is significantly cheaper.", "The network is significantly dearer.", "The result is not conclusive.")}</strong>
  By price the network saves ${ciTxt(a)}. But the entropic price is ruled by crashes: ${RD.top} windows, all from ${P.worst_years.join(", ")}, carry ${pc(P.hedgers.ww_tuned.top_share)} of the weight in tuned WW's price.
  By CVaR 95, the average loss in the worst 5% of windows, the network ${b.v >= 0 ? "saves" : "costs"} ${f(Math.abs(b.v), 3)} ${b.v >= 0 ? "" : "more "}(saving ${ciTxt(b)}), ${word(b, "a significant gain", "a significant loss", "indistinguishable from zero")}.
  Taken on their own, the two eras since 1950 show price savings of ${late.map((r) => f(saved(r.tests.nn_mixture_vs_ww_tuned).v, 3)).join(" and ")}: no sign there of the edge seen in simulation.</p>
  <div class="scroll"><table id="t6"></table></div>
  <p class="hint">Each cell: entropic price, then CVaR 95 in grey; lower is better. Intervals use a moving-block bootstrap (blocks of ${RD.block} windows) because the windows overlap;
  with so few distinct crashes behind the price, even these intervals are optimistic, including those marked significant when all windows are used. ${RD.note}.</p>${D.WF ? "</details>" : ""}`;
  const t = main.querySelector("#t6");
  t.innerHTML = `<thead><tr><th style="text-align:left">Windows</th><th>Cost</th><th>Number</th>${keys.map((k) => `<th>${NAME[k]}</th>`).join("")}<th>Mixture net saved vs tuned WW: price</th><th>CVaR 95</th></tr></thead><tbody>` +
    ["in_range", "all", "1926-1949", "1950-1999", "2000 on"].flatMap((s) => RD.rows.filter((r) => r.sample === s).map((r, i) => {
      const best = Math.min(...keys.map((k) => r.hedgers[k].price)), x = saved(r.tests.nn_mixture_vs_ww_tuned), y = saved(r.tests_cvar95.nn_mixture_vs_ww_tuned);
      return `<tr${i === 0 ? ' class="grp"' : ""}><td style="text-align:left">${i === 0 ? SAMPLE[s] : ""}</td><td>${bp(r.cost)} bp</td><td class="num">${r.n.toLocaleString("en-US")}</td>
      ${keys.map((k) => `<td class="num ${r.hedgers[k].price === best ? "best" : ""}">${f(r.hedgers[k].price, 3)} <span class="sub2">${f(r.hedgers[k].cvar95, 3)}</span></td>`).join("")}
      <td class="num ${cls(x)}">${ciTxt(x)}</td><td class="num ${cls(y)}">${ciTxt(y)}</td></tr>`;
    })).join("") + `</tbody>`;
}
