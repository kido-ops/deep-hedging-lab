// Renders the research note from results.json (written by `python -m dhlab.study`).
import { drawChart, legend } from "./charts.js";
import { bsDelta, bsPrice, nnBand, wwWidth, DT } from "./engine.js";

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const f = (x, d = 2) => (x >= 0 ? "" : "−") + Math.abs(x).toFixed(d);
const bp = (c) => Math.round(c * 1e4);
const MODEL = { gbm: "GBM", merton: "Merton jumps", heston: "Heston", mixture: "Mixture (robust)" };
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
  const beatsAll = im.filter((r) => r.cost > 0 && ["ww", "delta", "leland", "ww_tuned"].every((b) => sig(saved(r.diff[`nn_minus_${b}_entropic`])) === 1)).length;
  // share of the network's edge over WW that a tuned band width already captures
  const tunedShare = (r) => (100 * (r.hedgers.ww.price - r.hedgers.ww_tuned.price)) / (r.hedgers.ww.price - r.hedgers.nn.price);
  const TRAIN = ["gbm", "heston", "merton", "mixture"], EVAL = ["gbm", "heston", "merton"];
  const regret = (t) => Math.max(...EVAL.map((e) => cx(t, e).nn.price - cx(t, e).oracle_price));
  const mixVsOracle = EVAL.map((e) => saved(cx("mixture", e).minus_oracle_entropic));

  el.innerHTML = `
  <p>Each number below compares hedgers on the same ${n} simulated paths, so differences are paired.
  Brackets are 95% bootstrap intervals (${R.config.n_boot} resamples). The headline metric is the <em>indifference price</em>:
  the premium a dealer with exponential utility (risk aversion 1) would need to sell the call, i.e. the entropic risk of the
  hedged P&amp;L. It counts the average loss, transaction costs and tail risk together. Lower is better.</p>

  <div class="finding"><strong>1 · In its own world, the network beats every baseline.</strong>
  <p>With costs, the neural band is cheaper than Whalley-Wilmott in ${winsIn} of ${totalIn} (model, cost) cells, with intervals that exclude zero.
  At 10 bp it saves ${pct(g10).toFixed(1)}% of the price under GBM and ${pct(h10).toFixed(1)}% under Heston. Under jumps the saving looks huge
  (${pct(m10).toFixed(0)}%), but that figure is driven by crash paths. On CVaR 95, which is less tail-dominated, it is a still-solid
  ${f(m10.hedgers.ww.cvar95 - m10.hedgers.nn.cvar95)} (${(100 * (m10.hedgers.ww.cvar95 - m10.hedgers.nn.cvar95) / m10.hedgers.ww.cvar95).toFixed(0)}%).
  It is also significantly cheaper than BS delta, Leland and a tuned WW band at the same time in ${beatsAll} of ${totalIn} cells.
  With no costs and GBM it matches the delta hedge (${f(at("gbm", 0).hedgers.nn.price, 3)} vs ${f(at("gbm", 0).hedgers.delta.price, 3)}), as theory says it should.</p></div>

  <div class="finding"><strong>2 · Under GBM, most of the edge is calibration. Under stochastic vol and jumps, the learned shape matters.</strong>
  <p>A fair question, raised by Ruf and Wang (2022) for neural hedging in general: is the network needed, or would a better-tuned simple rule do?
  Scaling the WW band by a single factor chosen on separate tuning paths (×${g10.ww_scale} at 10 bp) recovers ${tunedShare(g10).toFixed(0)}% of the network's
  advantage under GBM, but only ${tunedShare(h10).toFixed(0)}% under Heston and ${tunedShare(m10).toFixed(0)}% under jumps. Where the textbook assumptions hold,
  the network mostly learns the right band <em>width</em>. Where they fail, it also learns an asymmetric <em>shape</em> that no single scale factor can copy.
  Leland's cost-adjusted volatility, which still trades every day, roughly ties textbook WW at 10 bp under GBM (${f(g10.hedgers.leland.price, 3)} vs ${f(g10.hedgers.ww.price, 3)})
  but falls behind as costs grow (${f(at("gbm", 0.003).hedgers.leland.price, 3)} vs ${f(at("gbm", 0.003).hedgers.ww.price, 3)} at 30 bp). Even against the tuned band, the network stays
  significantly cheaper in every cell with costs, by ${f(saved(g10.diff.nn_minus_ww_tuned_entropic).v, 3)} under GBM and ${f(saved(h10.diff.nn_minus_ww_tuned_entropic).v, 3)} under Heston at 10 bp.</p></div>

  <div class="finding"><strong>3 · Trained on GBM, it carries over to stochastic vol but not to jumps. Trained on Heston, it is the most robust.</strong>
  <p>The GBM-trained network still beats WW on Heston paths (saves ${ciTxt(saved(gh.minus_ww_entropic), 3)}). On jump paths its edge is no longer
  distinguishable from zero (${ciTxt(saved(gm.minus_ww_entropic), 2)}), and it is ${f(gm.minus_oracle_entropic[0], 2)} more expensive than a network trained on jumps.
  The Heston-trained network is the best compromise. It beats WW on jumps (${ciTxt(saved(hm.minus_ww_entropic), 2)}) and gives up only
  ${f(-saved(hg.minus_ww_entropic).v, 3)} on GBM paths.</p></div>

  <div class="finding"><strong>4 · Trained on jumps, it breaks in calm markets.</strong>
  <p>This is where the network fails. The jump-trained network on GBM paths is <em>worse</em> than WW by ${f(-worse.v, 3)}
  [${f(-worse.hi, 3)}, ${f(-worse.lo, 3)}] in price and by ${f(mg.minus_ww_cvar95[0], 2)} in CVaR 95.
  It trades less than the GBM-trained network on the same paths (turnover ${f(mg.nn.turnover)} vs ${f(cx("gbm", "gbm").nn.turnover)} shares)
  and, in the money, holds up to about 0.2 shares <em>less</em> than delta (see the band chart below). With jumps skewed downward, that under-hedge is cheap crash insurance; in a calm market it is pure tracking error. ${seedAgree(mg)} of ${mg.seeds.length} training seeds show it.</p></div>

  <div class="finding"><strong>5 · Training on a mixture of worlds buys robustness, at a price in calm markets.</strong>
  <p>One network trained on paths drawn at random from all three models (domain randomisation) never needs to know which world it is in.
  Its worst-case regret against the right specialist network is ${f(regret("mixture"), 3)}, against ${f(regret("gbm"), 3)} for the GBM-trained,
  ${f(regret("heston"), 3)} for the Heston-trained and ${f(regret("merton"), 3)} for the jump-trained network. The price is paid in the calm world. On GBM paths it is
  ${f(-mixVsOracle[0].v, 3)} more expensive than the GBM specialist and even ${f(-saved(cx("mixture", "gbm").minus_ww_entropic).v, 3)} worse than textbook WW.
  It does hold up best when vol is underestimated: at a true 30% under GBM it prices at ${f(wvg.hedgers.nn_mix.price, 3)}, against ${f(wvg.hedgers.nn.price, 3)}
  for the GBM specialist and ${f(wvg.hedgers.ww.price, 3)} for WW. More principled versions of this idea are robust deep hedging over parameter sets
  (Lütkebohmert, Schmidt and Sester, 2022) and adversarial training over Wasserstein balls (He, Sutter and Gonon, 2025).</p></div>

  <div class="finding"><strong>6 · A wrong vol level hurts every hedger. When vol is underestimated, the network stays ahead.</strong>
  <p>When all hedgers think vol is 20% but it is really 30%, the network keeps beating WW (by ${ciTxt(saved(wvg.nn_minus_ww_entropic))} under GBM,
  ${ciTxt(saved(wvh.nn_minus_ww_entropic))} under Heston). Misspecifying the level costs it ${f(wvg.hedgers.nn.price - wvg.hedgers.nn_informed.price)}
  compared with being told the true vol, but that costs WW even more. The edge is one-sided, though. When vol is <em>over</em>estimated
  (true 15% under GBM), the tuned WW band is cheaper than the network (${f(wvAt("gbm", 0.15).hedgers.ww_tuned.price, 3)} vs ${f(wvAt("gbm", 0.15).hedgers.nn.price, 3)}).</p></div>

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
  so it is equally (mis)specified everywhere. Green: the network is significantly better. Red: significantly worse. Grey: can't tell.
  The last column is the worst-case <em>regret</em>: how much more expensive the network is than the network trained on the right model, maximised over the three test worlds.</p>
  <div class="scroll"><table class="matrix" id="t2"></table></div>
  <figcaption style="margin-bottom:24px">Rows: model the network was trained on. Columns: model generating the test paths. Below each cell: 95% CI, and how many of
  the independently trained seeds point the same way (same significance and sign).</figcaption>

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
    BS delta rebalances every day. Leland (1985) rebalances every day to the delta at a cost-adjusted vol, σ²(1 + √(2/π)·2c/(σ√dt)).
    Whalley-Wilmott (1997) keeps the position inside delta ± (3cΓ²S/2a)^⅓. "WW, tuned width" multiplies that half-width by a factor k ∈ [0.25, 3]
    chosen to minimise entropic risk on 30,000 separate tuning paths of the model the hedger believes in.
    The network is a no-transaction band network (Imaki et al., 2021): a 3×32 ReLU MLP outputs the lower and upper distance of a band around delta.</li>
    <li><strong>Training.</strong> One network per market model, conditioned on (cost, vol) so a single network covers the sliders:
    each step draws 8 conditions (cost 0 with probability 0.15, else uniform up to 30 bp; vol uniform 15–35%) with 1,024 paths each,
    and minimises the mean entropic risk with Adam (2,000 steps, cosine schedule). Three seeds per model. The mixture network draws the market model
    at random for each condition, and was trained with two seeds.</li>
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
    <li>Many cells are tested. The headline differences sit far from zero, but the borderline cells (marked grey or near the edge) should be read
    with multiple comparisons in mind.</li>
    <li>The hedgers never see the Heston variance. Kallsen and Muhle-Karbe (2015) show how the no-trade band generalises when it is observable.
    That would make a stronger classical benchmark under stochastic vol.</li>
    <li>All dynamics are simulated. Nothing here is calibrated to a real market.</li>
  </ul>

  <h2 id="related">Related work</h2>
  <p>Hedging under proportional costs as a utility-indifference problem goes back to Hodges and Neuberger (1989). Its optimal policy is a no-trade band,
  for which Whalley and Wilmott (1997) give the small-cost asymptotics that WW uses here, generalised by Kallsen and Muhle-Karbe (2015). Leland (1985)
  is the classic adjusted-volatility shortcut, and Zakamouline (2006) solves the band numerically. Deep hedging (Buehler, Gonon, Teichmann and Wood, 2019) replaces the
  hedge with a network trained on simulated paths. The no-transaction band network (Imaki et al., 2021), which pfhedge implements, makes that network output
  the band itself. Related work hedges with reinforcement learning (Cao, Chen, Hull and Poulos, 2021) and under rough volatility (Horvath, Teichmann and Žurič, 2021).
  On robustness, Lütkebohmert, Schmidt and Sester (2022) train over parameter uncertainty, and He, Sutter and Gonon (2025) use distributional adversarial training.
  Ruf and Wang survey the field (2020) and show that simple regressions often match neural hedgers on real data (2022). That is why this study includes a tuned classical baseline.</p>

  <h2 id="refs">References</h2>
  <ol class="refs">
    <li>Buehler, H., Gonon, L., Teichmann, J. and Wood, B. (2019). Deep hedging. <em>Quantitative Finance</em> 19(8), 1271–1291. <a href="https://arxiv.org/abs/1802.03042">arXiv:1802.03042</a></li>
    <li>Imaki, S., Imajo, K., Ito, K., Minami, K. and Nakagawa, K. (2021). No-transaction band network: a neural network architecture for efficient deep hedging. <a href="https://arxiv.org/abs/2103.01775">arXiv:2103.01775</a></li>
    <li>Whalley, A. E. and Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. <em>Mathematical Finance</em> 7, 307–324.</li>
    <li>Leland, H. E. (1985). Option pricing and replication with transactions costs. <em>Journal of Finance</em> 40(5), 1283–1301.</li>
    <li>Hodges, S. D. and Neuberger, A. (1989). Optimal replication of contingent claims under transaction costs. <em>Review of Futures Markets</em>.</li>
    <li>Davis, M. H. A., Panas, V. G. and Zariphopoulou, T. (1993). European option pricing with transaction costs. <em>SIAM J. Control and Optimization</em> 31(2), 470–493.</li>
    <li>Zakamouline, V. (2006). European option pricing and hedging with both fixed and proportional transaction costs. <em>J. Economic Dynamics and Control</em> 30(1), 1–25.</li>
    <li>Kallsen, J. and Muhle-Karbe, J. (2015). Option pricing and hedging with small transaction costs. <em>Mathematical Finance</em> 25(4), 702–723. <a href="https://arxiv.org/abs/1209.2555">arXiv:1209.2555</a></li>
    <li>Cao, J., Chen, J., Hull, J. and Poulos, Z. (2021). Deep hedging of derivatives using reinforcement learning. <em>J. Financial Data Science</em> 3(1), 10–27. <a href="https://arxiv.org/abs/2103.16409">arXiv:2103.16409</a></li>
    <li>Horvath, B., Teichmann, J. and Žurič, Ž. (2021). Deep hedging under rough volatility. <em>Risks</em> 9(7), 138. <a href="https://arxiv.org/abs/2102.01962">arXiv:2102.01962</a></li>
    <li>Lütkebohmert, E., Schmidt, T. and Sester, J. (2022). Robust deep hedging. <em>Quantitative Finance</em> 22(8), 1465–1480. <a href="https://arxiv.org/abs/2106.10024">arXiv:2106.10024</a></li>
    <li>He, G., Sutter, T. and Gonon, L. (2025). Distributional adversarial attacks and training in deep hedging. NeurIPS 2025. <a href="https://arxiv.org/abs/2508.14757">arXiv:2508.14757</a></li>
    <li>Ruf, J. and Wang, W. (2020). Neural networks for option pricing and hedging: a literature review. <em>J. Computational Finance</em>. <a href="https://arxiv.org/abs/1911.05620">arXiv:1911.05620</a></li>
    <li>Ruf, J. and Wang, W. (2022). Hedging with linear regressions and neural networks. <em>J. Business &amp; Economic Statistics</em> 40(4), 1442–1454. <a href="https://arxiv.org/abs/2004.08891">arXiv:2004.08891</a></li>
    <li>Merton, R. C. (1976). Option pricing when underlying stock returns are discontinuous. <em>J. Financial Economics</em> 3, 125–144.</li>
    <li>Heston, S. L. (1993). A closed-form solution for options with stochastic volatility. <em>Review of Financial Studies</em> 6(2), 327–343.</li>
    <li>Andersen, L. (2008). Simple and efficient simulation of the Heston stochastic volatility model. <em>J. Computational Finance</em> 11(3), 1–42.</li>
  </ol>

  <h2 id="reproduce">Reproduce</h2>
  <pre>python -m venv .venv &amp;&amp; .venv/bin/pip install -e '.[dev]'
.venv/bin/python -m dhlab.train      # 3 models × 3 seeds + mixture × 2 seeds
.venv/bin/python -m dhlab.study      # writes results/results.json
.venv/bin/python -m dhlab.export     # weights + results → site/data
.venv/bin/pytest                     # incl. JS-vs-Python parity tests (needs node)</pre>
  `;

  const draw = () => {
    const C = { delta: css("--delta"), leland: css("--leland"), ww: css("--ww"), ww_tuned: css("--ww"), nn: css("--nn"), mixture: css("--ink"), gbm: css("--accent"), merton: css("--bad"), heston: css("--nn") };
    const x = costs.map(bp);
    const m = el.querySelector("#f1-model [aria-pressed=true]").dataset.v;
    const rows = costs.map((c) => at(m, c));
    const off = { delta: -0.8, leland: -0.4, ww: 0, ww_tuned: 0.4, nn: 0.8 };
    const ks = ["delta", "leland", "ww", "ww_tuned", "nn"];
    drawChart(el.querySelector("#f1"), {
      series: ks.map((k) => ({ x: x.map((v) => v + off[k]), y: rows.map((r) => r.hedgers[k].price), color: C[k], width: 1.5, dash: k === "ww_tuned" || k === "leland" ? [5, 3] : [] })),
      errors: ks.map((k) => ({ x: x.map((v) => v + off[k]), y: rows.map((r) => r.hedgers[k].price), lo: rows.map((r) => r.hedgers[k].price_ci[0]), hi: rows.map((r) => r.hedgers[k].price_ci[1]), color: C[k] })),
      xLabel: "transaction cost (bp)", yLabel: "indifference price", xTicks: x, xPad: 0.04, yFmt: (v) => v.toFixed(1),
    });
    legend(el.querySelector("#f1-legend"), [{ label: "BS delta", color: C.delta }, { label: "Leland", color: C.leland, dash: true }, { label: "Whalley-Wilmott", color: C.ww }, { label: "WW, tuned width", color: C.ww, dash: true }, { label: "Neural band", color: C.nn }]);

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

  const keys = [["delta", "BS delta"], ["leland", "Leland"], ["ww", "Whalley-Wilmott"], ["ww_tuned", "WW, tuned width"], ["nn", "Neural band"], ["nn_mix", "Neural band, mixture-trained"]];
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
  el.querySelector("#t2").innerHTML = `<thead><tr><th>trained ↓ / tested →</th>${ms.map((mm) => `<th>${MODEL[mm]}</th>`).join("")}<th>Worst regret</th></tr></thead><tbody>` +
    TRAIN.map((t) => `<tr${t === "mixture" ? ' class="grp"' : ""}><td>${MODEL[t]}</td>${ms.map((e) => cell(cx(t, e))).join("")}<td>${f(regret(t), 3)}</td></tr>`).join("") + `</tbody>`;

  el.querySelector("#f1-model").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    el.querySelectorAll("#f1-model button").forEach((q) => q.setAttribute("aria-pressed", q === b)); draw();
  });
  window.addEventListener("redraw-note", draw);
  draw();
}
