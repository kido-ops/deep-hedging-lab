import { portfolio } from "./portfolio.js";
import { renderLiquidity, tailBars, stressChart, renderClassics, renderRisk } from "./tails.js";
// Guided tour: one idea per chapter, in plain language, every number read from the study files.
// Chapters 1-4 tell one continuous story on the same simulated path: you sold an option →
// delta hedging → the classical no-trade band → the band the network learned.
import { simulate, runHedger, HEDGERS, nnBand, bsDelta, wwWidth, PRODUCTS, N_STEPS, DT, STRIKE } from "./engine.js";
import { drawChart } from "./charts.js";

const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const money = (x) => `$${Math.abs(x).toFixed(2)}`;
const MARKET = { gbm: "Calm market", heston: "Changing volatility", merton: "Sudden jumps", mixture: "All three mixed" };
const MARKET_SUB = { gbm: "Black-Scholes world", heston: "Heston, S&P 500 estimates", merton: "Merton jump-diffusion", mixture: "domain randomisation" };

// plain-language glossary, shown on hover / focus / tap
const DEF = {
  option: ["Call option", "A contract that pays its buyer max(stock − $100, 0) at expiry. You sold it, so you owe that amount."],
  hedge: ["Hedge", "Holding shares so that a rise in the stock, which makes you owe more, also makes you money."],
  delta: ["Delta", "The textbook number of shares to hold: how much the option's value moves per $1 move in the stock. Between 0 and 1."],
  cost: ["Transaction cost", "Every share bought or sold loses a small fraction of its price to spreads and fees. Here 0.2% of each trade."],
  band: ["No-trade band", "A range around delta. Inside it you do nothing; you only trade when your position leaves the range, and only back to its edge."],
  price: ["Price", "A score combining trading costs and losses. Very large losses count heavily. It is estimated from a sample, not a market quote."],
  network: ["Neural network", "A small model (3 layers of 32 units) that outputs the two edges of the band, trained on millions of simulated paths to make the price as low as possible."],
  tour: ["Like this", "Hover, focus or tap a dotted word to see what it means. The definitions stay out of the way otherwise."],
  frontier: ["Trade-off curve", "Every width of the classic band gives one mix of costs and risk. Joining them traces a curve."],
};
const term = (key, text) => `<button type="button" class="term" data-def="${key}">${text}</button>`;

// ---------- the story path ----------
const STORY = { model: "gbm", vol: 0.2, cost: 0.002 };
let follow = null, L = null, story = null, R = null, W = null, nets = null, A = null;
const NAMES = { delta: "Daily delta", ww: "Classic band", nn: "Neural band" };

function pickSeed() {
  // a path that dips and then ends in the money, crossing the strike: the band has work to do
  for (let seed = 7; seed < 400; seed++) {
    const s = simulate("gbm", 0.2, 1, seed);
    let crosses = 0;
    for (let t = 1; t <= N_STEPS; t++) if ((s[t] - STRIKE) * (s[t - 1] - STRIKE) < 0) crosses++;
    if (s[N_STEPS] > 102 && s[N_STEPS] < 107 && crosses >= 3 && Math.min(...s) < 98) return seed;
  }
  return 11;
}

function buildStory() {
  const { model, vol, cost } = STORY, legs = PRODUCTS.call;
  const spot = simulate(model, vol, 1, pickSeed());
  const pol = { delta: HEDGERS.delta(legs), ww: HEDGERS.ww(legs), nn: HEDGERS.nn(nets[model]) };
  const units = {}, cum = {}, trades = {};
  for (const k of Object.keys(pol)) {
    const u = runHedger(pol[k], spot, 1, vol, cost, legs).unit;
    const c = [], n = []; let cc = 0, nn = 0, prev = 0;
    for (let t = 0; t < N_STEPS; t++) {
      if (Math.abs(u[t] - prev) > 1e-9) nn++;
      cc += cost * Math.abs(u[t] - prev) * spot[t]; prev = u[t]; c.push(cc); n.push(nn);
    }
    units[k] = Array.from(u); cum[k] = c; trades[k] = n;
  }
  const bands = { wwLo: [], wwHi: [], nnLo: [], nnHi: [] };
  for (let t = 0; t < N_STEPS; t++) {
    const lm = Math.log(spot[t] / STRIKE), tau = (N_STEPS - t) * DT, d = bsDelta(lm, tau, vol), w = wwWidth(lm, tau, vol, cost);
    const [a, b] = nnBand(nets[model], lm, tau, vol, cost);
    bands.wwLo.push(d - w); bands.wwHi.push(d + w); bands.nnLo.push(a); bands.nnHi.push(b);
  }
  return { spot: Array.from(spot), units, cum, trades, bands };
}

// ---------- data helpers ----------
const at = (m, c) => R.in_model.find((r) => r.model === m && Math.abs(r.cost - c) < 1e-9);
const cx = (t, e) => R.cross.find((r) => r.train === t && r.eval === e);
const savedPct = (row, b = "ww") => {
  const [v,lo,hi] = follow.ratios[row.model][b];
  return {v,lo,hi,sig:row.tests[`nn_vs_${b}`].sig === -1};
};
const recovered = (row, k) => row.hedgers[k] ? (row.hedgers.ww.price - row.hedgers[k].price) / (row.hedgers.ww.price - row.hedgers.nn.price) : NaN;
const MS = ["gbm", "heston", "merton"];

// the frontier (10 bp) in the fixed GBM example
function frontierGap(F) {
  const nn = F.points.find((p) => p.name === "nn"), ww = F.points.filter((p) => p.name === "ww");
  for (let i = 1; i < ww.length; i++) {
    const a = ww[i - 1], b = ww[i];
    if ((a.cost_paid - nn.cost_paid) * (b.cost_paid - nn.cost_paid) <= 0 && a.cost_paid !== b.cost_paid)
      {
      const ref = a.he_std + (b.he_std - a.he_std) * (nn.cost_paid - a.cost_paid) / (b.cost_paid - a.cost_paid);
      return (ref - nn.he_std) / ref;
    }
  }
  return 0;
}
const exampleFrontier = () => {
  const F = R.frontier.find((f) => f.model === "gbm" && Math.abs(f.cost - 0.001) < 1e-9);
  return { F, gap: frontierGap(F) };
};
const worstRegret = (t) => Math.max(...MS.map((e) => cx(t, e).nn.price - cx(t, e).oracle_price));
const safest = () => ["gbm", "heston", "merton", "mixture"].sort((a, b) => worstRegret(a) - worstRegret(b))[0];

// ---------- chapters ----------
const quick = new URLSearchParams(location.search).get("quick") === "1";
const SLIDES = [
  { id: "start", cover: true, chap: "Start", title: "How a neural network learns when not to trade" },
  {
    id: "sold", chap: "The problem", title: "You sold an option. Now the stock moves.",
    body: () => `<p>A customer paid you for an ${term("option", "option")} on a $100 stock: in 30 days you owe them whatever the stock ends <em>above</em> $100.</p>
      <p>To protect yourself you hold some shares, a ${term("hedge", "hedge")}. The whole question is: how many, each day?</p>`,
    score: "owe", scene: { pos: false },
  },
  {
    id: "delta", chap: "The textbook answer", title: "Hold “delta” shares. Trade every day.",
    body: () => `<p>Black-Scholes gives an exact number of shares to hold, the ${term("delta", "delta")}. It moves whenever the stock moves, so the textbook hedger trades every single day.</p>
      <p>Each trade has a ${term("cost", "cost")}. Watch it add up.</p>`,
    score: ["delta"], scene: { hedgers: ["delta"] },
  },
  {
    id: "band", chap: "The smarter classic", title: "Only trade when you drift too far.",
    body: () => `<p>Whalley and Wilmott (1997) found a ${term("band", "no-trade band")}: close to delta, being slightly off costs less than trading back. Inside the orange band, do nothing.</p>
      <p>The catch: the band comes from a formula for an idealised, calm market.</p>`,
    score: ["delta", "ww"], scene: { hedgers: ["delta", "ww"], bands: ["ww"] },
  },
  {
    id: "network", chap: "The idea", title: "Let a neural network draw the band.",
    body: () => `<p>Starting from Black–Scholes delta, a ${term("network", "neural network")} learns the distance to each edge of the band from simulated hedging losses.</p>
      <p>The two distances can differ, so the green band can be wider on one side.</p>`,
    score: ["delta", "ww", "nn"], scene: { hedgers: ["delta", "ww", "nn"], bands: ["ww", "nn"] },
  },
  {
    id: "results", chap: "Does it work?",
    title: () => {
      const k = MS.filter((m) => savedPct(at(m, 0.001)).sig).length;
      return k === 3 ? "Cheaper than the classic band in every market." : k === 0 ? "No clear win over the classic band." : `Cheaper than the classic band in ${k} of 3 markets.`;
    },
    body: () => `<p>One path proves nothing. So every hedger runs on the same 100,000 simulated paths in three kinds of market, at a 10 bp cost.</p>
      <p>The score is a ${term("price", "risk score")} that gives extra weight to big losses. A 10 bp fee means 10 cents per $100 traded. Lower is better.</p>`,
    take: () => {
      const n = R.in_model.filter((r) => r.cost > 0).length;
      const wins = R.in_model.filter((r) => r.cost > 0 && ["ww", "delta", "leland", "ww_tuned"].every((b) => r.tests[`nn_vs_${b}`].sig === -1)).length;
      return `It cleared all four comparisons in ${wins} of ${n} settings after adjustment. This score can grow without bound, so we later tested a different measure.`;
    },
    visual: "results",
  },
  {
    id: "why", chap: "Costs and risk", title: "What do you get for the same trading cost?",
    body: () => `<p>Narrow bands pay more in costs; wide bands carry more risk. The widths we tried trace a ${term("frontier", "curve")}.</p>
      <p>Landing <em>below</em> that curve means less risk for the same costs, relative to the tested widths.</p>`,
    take: () => {
      const { F, gap } = exampleFrontier();
      return gap > 0.002 ? `In this example with ${MARKET[F.model].toLowerCase()}, the network sits ${pct(gap, 1)} below the curve.`
        : "This calm-market example shows no clear improvement below the tested curve.";
    },
    visual: "frontier",
  },
  {
    id: "optimum", chap: "How close to the benchmark?", when: () => !!(A && A.optimum),
    title: () => { const c = optRow().capture.nn; return c >= 0.9 ? "Close to the grid benchmark." : c >= 0.6 ? "Most of the way to the grid benchmark." : "Better than the formula, far from perfect."; },
    body: () => `<p>In the calm market we compare many possible prices and positions on a finite grid. The result is an approximation. Nobody showed it to the network.</p>
      <p>The shaded area is the grid benchmark. The green lines are the band the network learned on its own.</p>`,
    take: () => { const r = optRow(); return `Of the estimated gap between the classic band and the grid policy, the network gets ${pct(r.capture.nn)}; the tuned formula gets ${pct(r.capture.ww_tuned)}.`; },
    visual: "optimum",
  },
  {
    id: "rule", chap: "Opening the black box", title: "Most of what it learned fits in two lines.",
    body: () => `<p>A network is hard to trust. So each edge of its band is approximated by a simple formula with three numbers, tuned on the same goal.</p>
      <p>How much of the network's advantage does the formula keep?</p>`,
    take: () => {
      const own = MS.map((m) => recovered(at(m, 0.001), "distilled")), common = MS.map((m) => recovered(at(m, 0.001), "distilled_common"));
      const lo = Math.min(...own), hi = Math.max(...own);
      const head = lo >= 0.5 ? `Six numbers per market keep ${pct(lo)}–${pct(hi)} of the estimated gain over the textbook band at 10 bp.` : `Six numbers capture the network well in some markets (up to ${pct(hi)}), not all.`;
      if (!common.every(Number.isFinite)) return head;
      const cl = Math.min(...common);
      return head + (cl >= 0.5 ? ` Even one shared rule keeps at least ${pct(cl)}.` : " One shared rule is not enough: each market needs its own numbers.");
    },
    visual: "rule",
  },
  {
    id: "breaks", chap: "When it breaks", title: "Trained in the wrong world, it can lose.",
    body: () => `<p>A network only knows the market it was trained on. So every network is also tested in the other markets.</p>
      <p>${safest() === "mixture" ? "Training on a mix of all three worlds turns out to be the safest choice." : `The most robust choice here is the network trained on the ${MARKET[safest()].toLowerCase()}.`}</p>`,
    take: () => `Worst case against the right specialist: ${worstRegret("mixture").toFixed(2)} for the mixed-trained network, ${worstRegret("merton").toFixed(2)} for the jump-trained one.`,
    visual: "breaks",
  },
  {
    id: "real", chap: "Out of sample", title: "Then we tried real markets.", when: () => !!(W && W.rows),
    body: () => `<p>So far, every market was simulated. Now the network trains on real US returns too, always from before the years it is tested on, and faces a rule selected on the same past.</p>
      <p>${[wRow("us"), wRow("brl")].every((r) => r.tests.hist_vs_classical.sig === 0) ? "On US stocks and dollar/real the intervals include zero. The size of any advantage remains uncertain." : "The result on real markets differs from the simulated one."}</p>`,
    take: () => {
      const d = L?.pooled.find(r => r.cost === L.cost)?.tests.limit_vs_classical.d;
      return d ? `A separate test limited holdings to 0–1 share. On 12 new currencies the estimated saving was ${pct(-d[0],1)} of a model premium (95% interval ${pct(-d[2],1)} to ${pct(-d[1],1)}). Both gains and losses remain plausible.` : "No reliable historical advantage.";
    },
    visual: "real",
  },
  {
    id: "tail", chap: "Worst losses", title: "What happens on bad days?", when: () => !!follow,
    body: () => `<p>A strategy can do well most days and still suffer a few huge losses. We trained 20 networks to focus on the worst 5% and traded their average position.</p>
      <p>Average loss in the worst 5% fell 0.66% against a fixed rule in the planned test. Two groups of 20 showed no clear advantage over a rule tailored to jumps. Shorter bars are better within each chart.</p>`,
    take: () => `On Brazilian quotes we found no clear winner at expiry. A rule using option prices looked better for early exits, but the evidence depended on how we grouped dates. Trades are hypothetical.`,
    visual: "tail",
  },
  {
    id: "liquidity", chap: "Liquidity", title: "Does a tighter spread help?",
    body: () => `<p>The spread is the gap between buying and selling prices. We divided yesterday’s closing gap by the midpoint. Choose 10% and Day 5 target. Under View, select Midpoint checks. We assume we can buy back at the midpoint and vary how many nearby entry dates we resample together.</p>
      <p>The rule using implied volatility (IV delta) had lower estimated tail loss than the network. Even with 40,000 draws, the interval barely excludes zero for 20 dates and includes it for 40. More draws cannot add market history.</p>`,
    take: () => "Try Expiry check with the 10% cap. At expiry, two dates account for 38 of the network’s 67 worst trades. Remove one date at a time and compare with the day-five target. These checks share most trades.",
    visual: "liquidity",
  },
  {
    id: "transfer", chap: "Specialization", title: "Does practice travel?",
    body: () => `<p>We trained one group of five networks on several markets and another five on a single model where prices can jump. Each saw the same number of examples.</p><p>On 50,000 new paths per market, the specialists reduced severe losses in the Merton simulation but increased them in both others. We included paths with and without jumps.</p>`,
    take: () => "This separate experiment changes both market variety and the accuracy of the volatility estimate during training. We cannot tell which change mattered more.",
    visual: "transfer",
  },
  {
    id: "stress", chap: "Six checks", title: "What if the market changes?",
    body: () => `<p>We kept the same networks and ran 20,000 new paths per case. A positive number means the specialist lost less in the worst 5%.</p><p>The first five rows vary how often prices jump each year or how much prices move overall. At 30% volatility the interval includes zero.</p>`,
    take: () => "The biggest reduction appeared in Rough Bergomi, a market with uneven volatility and no price jumps. Neither group trained there. These exploratory intervals cover one comparison at a time.",
    visual: "stress",
  },
  {
    id: "classics", chap: "Classical rules", title: "Would a simpler hedge do as well?",
    body: () => `<p>Pick a simulation to compare the specialist with older trading rules on the same price paths. Each number averages that method’s worst losses.</p><p>In Merton, the projection rule knows the jump frequency and the probability distribution of jump sizes. Its four settings for band width stay fixed.</p>`,
    take: () => "At 15% volatility the comparison with the projection is uncertain. In Rough Bergomi, we also tried rules that estimate volatility from past returns. These checks reuse the previous simulations.",
    visual: "classics",
  },
  {
    id: "risk", chap: "Costs and losses", title: "What does protection cost?",
    body: () => `<p>In Merton, the adaptive projection uses information about jumps. Uncheck it to compare both groups of five networks with Whalley–Wilmott (WW). Mean loss already includes trading costs, before the seller receives the premium.</p><p>Standard deviation (SD) measures how widely losses vary. CVaR 95% averages the worst 5% of losses. CVaR 99% zooms in on the worst 1%.</p>`,
    take: () => "Select 95% intervals. Against the projection, the specialist loses about 2 cents more on average but 33 cents less in the worst 1%. An interval crossing zero leaves the direction uncertain.",
    visual: "risk",
  },
  {
    id: "portfolio", chap: "Portfolio desk", title: "Why buy and sell the same shares?",
    body: () => `<p>One option needs 30 shares bought and another needs 20 sold. Combine the orders and buy just 10. That’s net delta. The linear rule scales it and adds an offset. Joint net averages 20 networks. Try Heston and toggle the strike setting.</p><p>In a separate budget test, a no-trade band lets you keep the shares you have when the target moves a little. Across three budgets, all 61 cases with a positive band set a larger target multiplier than the rule without a band.</p>`,
    take: () => "At half the budget, the classical rule cut severe losses in 31 of 36 cases and also cost less in seven. Four Merton portfolios kept the same settings at 75% and 100% of the budget. Counting each once, the network won 42 of 104 distinct configurations instead of 46 of 108 cases. The rule still won 62. All 10 winner changes on fresh paths came from the 13 cases whose original 95% interval included zero.",
    visual: "portfolio",
  },
  {
    id: "you", chap: "Your turn", title: "Now try to beat it yourself.",
    body: () => `<p>Try the simulator and trained networks in your browser. The study tables and intervals were computed offline.</p>`,
    visual: "cta",
  },
];

// ---------- rendering ----------
let slides = [], cur = 0, raf = 0;
const titleOf = (S) => (typeof S.title === "function" ? S.title() : S.title);

const chapters = () => slides.filter((s) => !s.cover);

function renderCover(dir) {
  const ch = chapters();
  $("t-stage").innerHTML = `
    <section class="t-slide t-cover ${dir < 0 ? "in-left" : ""}" aria-label="Guided tour: start page">
      <div class="t-copy">
        <div class="t-kicker"><span class="pill">Guided tour</span>${ch.length} chapters</div>
        <h1 class="t-hero">How a neural network learns when <em>not</em> to trade.</h1>
        <p class="t-lede">A network trained in a market with jumps reduced severe losses in that simulation. In other markets the results varied. Every
          <button type="button" class="term" data-def="tour">dotted word</button> has a short definition.</p>
        <div class="t-cover-cta">
          <button type="button" class="t-start" id="t-start">Start the tour <span class="arr" aria-hidden="true">→</span></button>
          <a href="${quick ? "tour.html" : "tour.html?quick=1"}">${quick ? "Full tour" : "Six-chapter overview"}</a>
          <a href="index.html">Explore the lab</a>
          <a href="tour.html#portfolio">Portfolio desk</a>
        </div>
        <p class="t-keys"><kbd>←</kbd><kbd>→</kbd> to move between chapters · <kbd>Esc</kbd> to leave</p>
      </div>
      <div class="t-vis">
        <div class="t-fig-h"><b>In this tour</b></div>
        <ol class="t-toc">${ch.map((c, k) => `<li><button type="button" data-k="${k + 1}"><span class="n">${String(k + 1).padStart(2, "0")}</span>
          <span class="c">${c.chap}</span><span class="q">${titleOf(c)}</span></button></li>`).join("")}</ol>
      </div>
    </section>`;
  $("t-start").addEventListener("click", () => go(1));
  $("t-stage").querySelectorAll(".t-toc button").forEach((b) => b.addEventListener("click", () => render(+b.dataset.k, 1)));
}

function render(i, dir = 0) {
  cur = Math.max(0, Math.min(slides.length - 1, i));
  const S = slides[cur], title = titleOf(S), take = S.take ? S.take() : "";
  $("tour").classList.toggle("is-cover", !!S.cover);
  $("t-steps").querySelectorAll("button").forEach((b, k) => {
    b.setAttribute("aria-current", k + 1 === cur ? "step" : "false");
    b.classList.toggle("done", k + 1 < cur);
  });
  if (location.hash !== `#${S.id}`) history.replaceState(null, "", `#${S.id}`);
  document.title = S.cover ? "Guided tour · Deep Hedging Lab" : `${title} · Deep Hedging Lab tour`;
  $("t-prev").disabled = cur === 0;
  if (S.cover) { renderCover(dir); bindTerms($("t-stage")); return; }
  $("t-stage").innerHTML = `
    <section class="t-slide ${dir > 0 ? "in-right" : dir < 0 ? "in-left" : ""}" aria-roledescription="slide" aria-label="Chapter ${cur} of ${slides.length - 1}: ${title}">
      <div class="t-copy">
        <div class="t-chap"><b>${String(cur).padStart(2, "0")}<span>/${String(slides.length - 1).padStart(2, "0")}</span></b>${S.chap}</div>
        <h1 class="t-title">${title}</h1>
        <div class="t-body">${S.body()}</div>
        ${S.score ? `<div class="t-score" id="t-score"></div>` : take ? `<p class="t-take">${take}</p>` : ""}
      </div>
      <div class="t-vis" id="t-vis"></div>
    </section>`;
  const next = slides[cur + 1];
  $("t-next").innerHTML = next ? `<small>Next</small> ${next.chap} <span class="arr" aria-hidden="true">→</span>` : `Explore the lab <span class="arr" aria-hidden="true">→</span>`;
  bindTerms($("t-stage"));
  drawVisual(S, true);
}

function drawVisual(S, animate) {
  cancelAnimationFrame(raf);
  const vis = $("t-vis");
  if (S.scene) return storyVisual(vis, S, animate && !reduced);
  if (!vis) return;
  ({ portfolio, optimum: optimumVisual, results: resultsVisual, frontier: frontierVisual, rule: ruleVisual, breaks: breaksVisual, real: realVisual, liquidity: el => renderLiquidity(el, follow.b3), transfer: transferVisual, risk: el => renderRisk(el, follow.risk), classics: el => renderClassics(el, follow.stress), stress: el => { el.innerHTML = stressChart(follow.stress); }, tail: el => { el.innerHTML = `<div>${tailBars(follow,"expiry_lag1_spread",true)}</div>`; }, cta: ctaVisual })[S.visual](vis);
}

const stacked = () => matchMedia("(max-width: 960px), (max-height: 640px)").matches;
const visHeight = (vis) => (stacked() ? Math.min(560, Math.max(460, innerWidth * 1.1)) : Math.max(380, vis.clientHeight));
const chartFont = () => (innerWidth < 600 ? 11 : 13);

// chapters 1-4: the shared path, revealed day by day, with a ticking scoreboard in the text column
function storyVisual(vis, S, animate) {
  const C = { delta: css("--delta"), ww: css("--ww"), nn: css("--nn"), ink: css("--ink"), muted: css("--muted"), bad: css("--bad") };
  const sc = S.scene, showPos = sc.pos !== false, hs = sc.hedgers || [];
  vis.innerHTML = `
    <div class="t-fig-h"><b>Stock price</b><span class="day" id="t-day"></span></div>
    <canvas id="t-spot" role="img" aria-label="Simulated stock price over 30 trading days"></canvas>
    ${showPos ? `<div class="t-gap"></div><div class="t-fig-h"><b>Shares held</b><span>● a trade by the ${NAMES[hs[hs.length - 1]].toLowerCase()}${sc.bands ? " · shaded: its no-trade band" : ""}</span></div>
      <canvas id="t-pos" role="img" aria-label="Shares held by each hedger"></canvas>` : ""}
    <div class="t-cap"><span>One simulated path · 20% volatility · 0.2% cost per trade</span><button type="button" id="t-replay">↻ Replay</button></div>`;
  const H = visHeight(vis) - 110, hSpot = showPos ? Math.round(H * 0.38) : Math.round(H * 0.8), hPos = Math.round(H * 0.62);
  const fs = chartFont(), narrow = innerWidth < 600, mr = showPos ? (narrow ? 88 : 120) : (narrow ? 70 : 96);
  const smin = Math.min(...story.spot, STRIKE), smax = Math.max(...story.spot, STRIKE), pad = (smax - smin) * 0.12 + 0.5;
  const alpha = (c, a) => c + Math.round(a * 255).toString(16).padStart(2, "0");

  const score = $("t-score");
  const drawScore = (d, done) => {
    if (!score) return;
    if (S.score === "owe") {
      const owe = Math.max(story.spot[Math.min(d, N_STEPS)] - STRIKE, 0);
      score.innerHTML = `<div class="t-score-h">${done ? "At expiry you owe the customer" : "If it ended today, you would owe"}</div>
        <div class="t-score-row t-owe ${done ? "done" : ""}"><span class="num">${money(owe)}</span></div>`;
      return;
    }
    const day = Math.min(d, N_STEPS - 1);
    score.innerHTML = `<div class="t-score-h">Trading costs paid so far</div>` + S.score.map((k) => `
      <div class="t-score-row"><span class="who"><i style="background:${C[k]}"></i>${NAMES[k]}<span class="sub">${story.trades[k][day]} trade${story.trades[k][day] === 1 ? "" : "s"}</span></span><span class="num">${money(story.cum[k][day])}</span></div>`).join("");
  };

  const drawAt = (p) => {
    const day = Math.min(N_STEPS, Math.floor(p)), frac = p - Math.floor(p), done = p >= N_STEPS;
    const xs = [], ys = [];
    for (let t = 0; t <= day; t++) { xs.push(t); ys.push(story.spot[t]); }
    if (day < N_STEPS && frac > 0) { xs.push(day + frac); ys.push(story.spot[day] + (story.spot[day + 1] - story.spot[day]) * frac); }
    const now = ys[ys.length - 1], tNow = xs[xs.length - 1], owe = Math.max(now - STRIKE, 0);
    const spotOverlay = (ctx, { X, Y, fs }) => {
      ctx.font = `500 ${fs}px ${css("--font-ui")}`; ctx.textBaseline = "bottom"; ctx.textAlign = "left";
      const lab = showPos ? "strike $100" : "strike $100: above it, you owe the difference";
      ctx.lineWidth = 5; ctx.lineJoin = "round"; ctx.strokeStyle = css("--bg"); ctx.strokeText(lab, X(0) + 6, Y(STRIKE) - 5);
      ctx.fillStyle = C.muted; ctx.fillText(lab, X(0) + 6, Y(STRIKE) - 5);
      if (owe > 0.05 && !showPos) {
        // the amount owed, as a red bracket between the strike and today's price
        const x = X(tNow) + 10;
        ctx.strokeStyle = C.bad; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(x - 4, Y(STRIKE)); ctx.lineTo(x, Y(STRIKE)); ctx.lineTo(x, Y(now)); ctx.lineTo(x - 4, Y(now)); ctx.stroke();
        ctx.fillStyle = C.bad; ctx.textBaseline = "middle"; ctx.font = `600 ${fs}px ${css("--font-ui")}`;
        ctx.fillText(`owe ${money(owe)}`, x + 6, (Y(STRIKE) + Y(now)) / 2);
      }
      // today's price
      ctx.beginPath(); ctx.arc(X(tNow), Y(now), 4.5, 0, 7); ctx.fillStyle = C.ink; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = css("--bg"); ctx.stroke();
    };
    drawChart($("t-spot"), {
      overlay: spotOverlay,
      series: [{ x: [0, 30], y: [STRIKE, STRIKE], color: C.muted, width: 1, dash: [4, 4] },
        { x: xs, y: ys, color: C.ink, width: 2.5, name: "Stock", fill: showPos ? undefined : alpha(C.ink, 0.05) }],
      xDomain: [0, 30], yDomain: [smin - pad, smax + pad], height: hSpot, fontSize: fs, marginRight: mr, yFmt: (v) => `$${v.toFixed(0)}`,
      xTicks: showPos ? [] : [0, 10, 20, 30], xLabel: showPos ? "" : "trading day", tipTitle: (x) => `Day ${Math.round(x)}`, tipFmt: (v) => `$${v.toFixed(2)}`,
    });
    if (showPos) {
      const upto = Math.min(day, N_STEPS - 1), bx = [];
      for (let t = 0; t <= upto; t++) bx.push(t);
      const band = (k) => ({ x: bx, lo: story.bands[`${k}Lo`].slice(0, upto + 1), hi: story.bands[`${k}Hi`].slice(0, upto + 1), color: alpha(C[k], k === "nn" ? 0.26 : 0.18), name: `${NAMES[k]} (range)` });
      const pos = (k) => { const x = bx.slice(), y = x.map((t) => story.units[k][t]); x.push(Math.min(p, N_STEPS)); y.push(story.units[k][upto]); return { x, y }; };
      // one focus per chapter: the newest hedger is drawn strong with its trades marked, earlier ones fade back
      const focus = hs[hs.length - 1];
      const tradeDots = (ctx, { X, Y }) => {
        [focus].forEach((k) => {
          let prev = 0;
          for (let t = 0; t <= upto; t++) {
            const u = story.units[k][t];
            if (Math.abs(u - prev) > 1e-9) {
              ctx.beginPath(); ctx.arc(X(t), Y(u), 4, 0, 7);
              ctx.fillStyle = C[k]; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = css("--bg"); ctx.stroke();
            }
            prev = u;
          }
        });
      };
      drawChart($("t-pos"), {
        overlay: tradeDots,
        bands: (sc.bands || []).filter((k) => k === focus).map(band),
        series: [
          // earlier bands: dashed edges only
          ...(sc.bands || []).filter((k) => k !== focus).flatMap((k) => [`${k}Lo`, `${k}Hi`].map((e) => ({ x: bx, y: story.bands[e].slice(0, upto + 1), color: alpha(C[k], 0.7), width: 1, dash: [3, 3] }))),
          ...hs.map((k) => ({ ...pos(k), color: k === focus ? C[k] : alpha(C[k], 0.45), width: k === focus ? 2.8 : 1.6, step: true, name: NAMES[k], label: NAMES[k] })),
        ],
        endLabels: true, xDomain: [0, 30], yDomain: [-0.02, 1.02], height: hPos, fontSize: fs, marginRight: mr,
        yFmt: (v) => v.toFixed(1), xLabel: "trading day", hoverX: bx, tipTitle: (x) => `Day ${x}`, tipFmt: (v) => v.toFixed(2),
      });
    }
    $("t-day").textContent = done ? "Expiry" : `Day ${day}`;
    drawScore(day, done);
  };
  let t0 = null;
  const step = (now) => {
    if (t0 === null) t0 = now;
    const p = Math.min(N_STEPS, (now - t0) / 120);
    drawAt(p);
    if (p < N_STEPS) raf = requestAnimationFrame(step);
  };
  const play = () => { cancelAnimationFrame(raf); t0 = null; raf = requestAnimationFrame(step); };
  $("t-replay").addEventListener("click", () => (reduced ? drawAt(N_STEPS) : play()));
  if (animate) play(); else drawAt(N_STEPS);
}

function transferVisual(el) { el.innerHTML = `<div><div class="t-fig-h"><b>Average loss in the worst 5%</b><span>Lower is better</span></div>${Object.entries(follow.matched).map(([k,x])=>`<div class="tail-bars"><strong>${MARKET[k]}</strong>${["wide","special"].map((n,i)=>`<div class="tail-row"><span>${i?"Jump specialists":"Generalists"}</span><b>$${x.scores[n+"_net"].toFixed(3)}</b><div><i class="${i?"tail-net":""}" style="width:${100*x.scores[n+"_net"]/6}%"></i></div></div>`).join("")}</div>`).join("")}</div>`; }

function resultsVisual(vis) {
  const rows = MS.map((m) => ({ m, s: savedPct(at(m, 0.001)), d: savedPct(at(m, 0.001), "delta") }));
  const max = Math.max(...rows.map((r) => r.s.hi), 0.01) * 1.05, X = (v) => `${(100 * Math.max(0, v)) / max}%`;
  vis.innerHTML = `
    <div class="t-fig-h"><b>Relative reduction in the original risk score</b><span>10 bp cost</span></div>
    <div class="t-big">${rows.map((r) => `
      <div>
        <h4>${MARKET[r.m]}</h4><div class="src">${MARKET_SUB[r.m]}</div>
        <div class="v ${r.s.sig ? "" : "ns"}">${pct(r.s.v, 1)}</div>
        <div class="l">${r.s.sig ? "cheaper" : "not significant"}</div>
        <div class="ci" title="95% confidence interval"><span style="left:${X(r.s.lo)};width:calc(${X(r.s.hi)} - ${X(r.s.lo)})"></span><i style="left:${X(r.s.v)}"></i></div>
        <div class="cil">95% interval ${pct(r.s.lo, 1)} to ${pct(r.s.hi, 1)}</div>
        <div class="vs">vs trading to delta every day: <b>${pct(r.d.v, 0)}</b> cheaper</div>
      </div>`).join("")}
    </div>
    <div class="t-cap"><span>Seed mean of 3 networks · 100,000 paths per market · ratios recomputed per draw · intervals unadjusted, labels use Holm</span></div>`;
}

function frontierVisual(vis) {
  const C = { ww: css("--ww"), nn: css("--nn") };
  const { F } = exampleFrontier();
  const ww = F.points.filter((p) => p.name === "ww"), nn = F.points.find((p) => p.name === "nn");
  const inFrame = [...ww.filter((p) => p.k <= 1.4), nn], ys = inFrame.map((p) => p.he_std), xs = ww.map((p) => p.cost_paid);
  const pad = (Math.max(...ys) - Math.min(...ys)) * 0.14;
  vis.innerHTML = `<div class="t-fig-h"><b>${MARKET[F.model]} · costs paid against risk left</b><span>lower-left is better</span></div>
    <canvas id="t-front" role="img" aria-label="Costs against risk for every width of the classic band, with the network's point"></canvas>
    <div class="t-cap"><span>Orange: the classic band from very narrow (right) to very wide (left) · 10 bp cost</span></div>`;
  const tip = (p) => [["costs paid", p.cost_paid.toFixed(3)], ["risk left (sd)", p.he_std.toFixed(3)], ["price", p.price.toFixed(3)]];
  drawChart($("t-front"), {
    series: [{ x: ww.map((p) => p.cost_paid), y: ww.map((p) => p.he_std), color: C.ww, width: 2.5 }],
    points: [
      ...ww.map((p) => ({ x: p.cost_paid, y: p.he_std, color: C.ww, r: p.k === 1 ? 6 : 3.5, name: p.k === 0 ? "Trade to delta every day" : `Classic band × ${p.k}`, tip: tip(p),
        text: p.k === 0 ? "trade every day" : p.k === 1 ? "textbook band" : "", textPos: p.k === 0 ? "above" : undefined })),
      { x: nn.cost_paid, y: nn.he_std, color: C.nn, r: 9, name: "Neural network", tip: tip(nn), text: "neural network", textPos: "left" },
    ],
    hover: "nearest", xPad: 0.08, fontSize: chartFont(), height: visHeight(vis) - 90, xLabel: "average trading costs paid ($)", yLabel: "risk left (sd of hedging error)",
    yDomain: [Math.min(...ys) - pad, Math.max(...ys) + pad], xDomain: [Math.min(...xs), Math.max(...xs)], xFmt: (v) => v.toFixed(2), yFmt: (v) => v.toFixed(2),
  });
}

const optRow = () => A.optimum.rows.find((r) => r.cost === 0.001) || A.optimum.rows[0];

function optimumVisual(vis) {
  const B = A.optimum.bands.find((b) => b.days_left === 15) || A.optimum.bands[0];
  const S = B.x.map((x) => 100 * Math.exp(x)), rel = (k) => B[k].map((v, j) => v - B.delta[j]);
  const C = { ink: css("--ink"), nn: css("--nn"), ww: css("--ww") };
  vis.innerHTML = `<div class="t-fig-h"><b>No-trade band, 15 days before expiry</b><span>shares held minus delta</span></div><canvas id="t-opt"></canvas>
    <div class="t-cap"><span>Calm (GBM) market · 10 bp cost · shaded: the grid benchmark, computed by dynamic programming</span></div>`;
  const series = [{ x: S, y: rel("ww_lo"), color: C.ww, width: 1.6, dash: [5, 4], label: "Classic band" }, { x: S, y: rel("ww_hi"), color: C.ww, width: 1.6, dash: [5, 4] }];
  if (B.nn_lo) series.push({ x: S, y: rel("nn_hi"), color: C.nn, width: 2.6, label: "Neural network" }, { x: S, y: rel("nn_lo"), color: C.nn, width: 2.6 });
  drawChart($("t-opt"), {
    bands: [{ x: S, lo: rel("opt_lo"), hi: rel("opt_hi"), color: C.ink + "2e", name: "Best possible" }], series, endLabels: true,
    fontSize: chartFont(), height: visHeight(vis) - 90, marginRight: 120, zeroLine: true, hover: false,
    xLabel: "stock price ($)", xFmt: (v) => `$${v.toFixed(0)}`, yFmt: (v) => (v > 0 ? "+" : "") + v.toFixed(2),
    overlay: (ctx, { X, Y, fs }) => {
      const j = Math.round(S.length * 0.18), y = (B.opt_hi[j] - B.delta[j] + B.opt_lo[j] - B.delta[j]) / 2;
      ctx.font = `600 ${fs}px ${css("--font-ui")}`; ctx.fillStyle = C.ink; ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText("grid benchmark", X(S[j]), Y(y));
    },
  });
}

function ruleVisual(vis) {
  const rows = MS.map((m) => ({ m, own: recovered(at(m, 0.001), "distilled"), common: recovered(at(m, 0.001), "distilled_common") }));
  const cell = (v, alt) => `<div><span class="bar ${alt ? "alt" : ""}"><span style="width:${Math.max(0, Math.min(1, v)) * 100}%"></span></span><span class="pc">${Number.isFinite(v) ? pct(v) : "–"}</span></div>`;
  vis.innerHTML = `
    <div class="t-formula">
      <div class="row"><span class="lab">upper edge</span> = delta + <span class="c-p">a</span>·<span class="c-w">W</span><sup class="c-p">b</sup>·e<sup><span class="c-p">c</span><span class="c-z">z</span></sup></div>
      <div class="row"><span class="lab">lower edge</span> = delta − <span class="c-p">a′</span>·<span class="c-w">W</span><sup class="c-p">b′</sup>·e<sup><span class="c-p">c′</span><span class="c-z">z</span></sup></div>
    </div>
    <div class="t-key"><span><b class="c-w">W</b> width of the classic band</span><span><b class="c-z">z</b> how far the stock is from $100</span><span><b class="c-p">a b c</b> the six numbers</span></div>
    <div class="t-kept">
      <div class="h">Share of the network's advantage kept</div><div class="h">Own rule per market</div><div class="h">One rule for all</div>
      ${rows.map((r) => `<div><b>${MARKET[r.m]}</b></div>${cell(r.own)}${cell(r.common, true)}`).join("")}
    </div>
    <div class="t-cap"><span>Fitted to the network's band, then tuned on the hedging goal · 10 bp cost</span></div>`;
}

function breaksVisual(vis) {
  const trains = ["gbm", "heston", "merton", "mixture"];
  const cellOf = (t, e) => {
    const s = cx(t, e).tests.vs_ww, v = -s.d[0], k = s.sig === -1 ? "good" : s.sig === 1 ? "bad" : "";
    return `<div class="c ${k} ${t === e ? "own" : ""}" title="Trained on ${MARKET[t]}, tested on ${MARKET[e]}: ${v >= 0 ? "saves" : "costs"} ${Math.abs(v).toFixed(3)} vs the classic band">
      <span class="n">${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}</span><span class="w">${k === "good" ? "beats the classic band" : k === "bad" ? "loses to it" : "can't tell"}</span></div>`;
  };
  vis.innerHTML = `
    <div class="t-fig-h"><b>Price saved against the classic band, by where each network was trained and tested</b></div>
    <div class="t-mx">
      <div></div>${MS.map((e) => `<div class="ch">tested on<b>${MARKET[e]}</b></div>`).join("")}
      ${trains.map((t) => `<div class="rh">${MARKET[t]}<small>trained on</small></div>${MS.map((e) => cellOf(t, e)).join("")}`).join("")}
    </div>
    <div class="t-legend"><span><i style="background:color-mix(in srgb, var(--good) 16%, var(--bg))"></i>significantly better</span>
      <span><i style="background:color-mix(in srgb, var(--bad) 16%, var(--bg))"></i>significantly worse</span>
      <span><i style="background:var(--grid)"></i>can't tell</span><span><i style="box-shadow:inset 0 0 0 2px var(--ink)"></i>its own market</span></div>
    <div class="t-cap"><span>Positive = cheaper than the classic band · 10 bp cost · 100,000 paths per column</span></div>`;
}

function wRow(m) { return W.rows.find((r) => r.market === m && r.sample === "all" && r.cost === W.main_cost); }
function realVisual(vis) {
  const c = W.control.find((x) => x.cost === W.main_cost), P = (m) => [wRow(m).hedgers.classical.price, wRow(m).hedgers.hist.price];
  const sets = [["Simulation · original network", [c.classical, c.wide]], [`US stocks, 1950–${wRow("us") && W.meta.us.last.slice(0, 4)}: no clear winner`, P("us")], [`Dollar/real, 2000–${W.meta.brl.last.slice(0, 4)}: no clear winner`, P("brl")]];
  const verdict = (m, t) => (wRow(m).tests.hist_vs_classical.sig === 0 ? t : t.replace("no clear winner", wRow(m).tests.hist_vs_classical.sig < 0 ? "the network wins" : "the network loses"));
  sets[1][0] = verdict("us", sets[1][0]); sets[2][0] = verdict("brl", sets[2][0]);
  const hi = Math.max(...sets.flatMap(([, v]) => v));
  vis.innerHTML = `<div class="t-fig-h"><b>Estimated risk as % of a model premium · lower is better</b></div>` + sets.map(([t, v], i) => `<div class="t-fig-h" style="margin-top:${i ? 18 : 10}px">${t}</div>`
    + v.map((x, k) => `<div class="t-hbar"><span>${k ? "Neural band" : "Selected rule"}</span><span class="bar"><span class="${k ? "nn" : ""}" style="width:${(100 * x) / hi}%"></span></span><span class="pc">${Math.round(100 * x)}%</span></div>`).join("")).join("")
    + `<div class="t-cap"><span>Bars start at zero · 10 bp cost · Data: Kenneth R. French Data Library, © Fama and French (aggregates only); Federal Reserve H.10</span></div>`;
}

function ctaVisual(vis) {
  vis.innerHTML = `<div class="t-ctas">
    <a class="t-cta" href="index.html#play"><b>Hedge it yourself</b><span>Decide each day how many shares to hold, then see how you did against the three hedgers.</span><span class="arr" aria-hidden="true">→</span></a>
    <a class="t-cta" href="index.html#lab"><b>Change the market</b><span>Pick the market, volatility and cost; your browser re-runs every hedger on thousands of paths.</span><span class="arr" aria-hidden="true">→</span></a>
    <a class="t-cta" href="index.html#findings"><b>Read the full study</b><span>Every result with its confidence interval, the method, and where it fails.</span><span class="arr" aria-hidden="true">→</span></a>
  </div>`;
}

// ---------- glossary popover ----------
function bindTerms(root) {
  const pop = $("t-def");
  const show = (el) => {
    const [h, txt] = DEF[el.dataset.def];
    pop.innerHTML = `<b>${h}</b>${txt}`; pop.hidden = false;
    const r = el.getBoundingClientRect(), w = Math.min(320, innerWidth - 32);
    pop.style.width = w + "px";
    pop.style.left = Math.max(16, Math.min(innerWidth - w - 16, r.left + r.width / 2 - w / 2)) + "px";
    const top = r.bottom + 10;
    pop.style.top = (top + pop.offsetHeight > innerHeight - 8 ? r.top - pop.offsetHeight - 10 : top) + "px";
  };
  root.querySelectorAll(".term").forEach((el) => {
    el.addEventListener("mouseenter", () => show(el));
    el.addEventListener("focus", () => show(el));
    el.addEventListener("click", (e) => { e.stopPropagation(); if (pop.hidden) show(el); });
    el.addEventListener("mouseleave", () => (pop.hidden = true));
    el.addEventListener("blur", () => (pop.hidden = true));
  });
}
document.addEventListener("click", () => ($("t-def").hidden = true));

// ---------- navigation ----------
function go(d) {
  if (d > 0 && cur === slides.length - 1) { location.href = "index.html#lab"; return; }
  if (cur + d < 0 || cur + d >= slides.length) return;
  render(cur + d, d);
  $("t-stage").focus({ preventScroll: true });
  window.scrollTo({ top: 0, behavior: reduced ? "auto" : "smooth" });
}
function bindNav() {
  $("t-prev").addEventListener("click", () => go(-1));
  $("t-next").addEventListener("click", () => go(1));
  $("t-steps").innerHTML = chapters().map((s, k) => `<button type="button" title="${k + 1}. ${s.chap}" aria-label="Chapter ${k + 1}: ${s.chap}"></button>`).join("");
  $("t-steps").querySelectorAll("button").forEach((b, k) => b.addEventListener("click", () => render(k + 1, Math.sign(k + 1 - cur))));
  addEventListener("keydown", (e) => {
    if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "ArrowRight" || e.key === "PageDown") { e.preventDefault(); go(1); }
    else if (e.key === "ArrowLeft" || e.key === "PageUp") { e.preventDefault(); go(-1); }
    else if (e.key === "Escape") location.href = "index.html";
    else if (e.key === "Home") render(0, -1);
    else if (e.key === "End") render(slides.length - 1, 1);
  });
  let sx = null, sy = null;
  $("t-stage").addEventListener("touchstart", (e) => { sx = e.touches[0].clientX; sy = e.touches[0].clientY; }, { passive: true });
  $("t-stage").addEventListener("touchend", (e) => {
    if (sx === null) return;
    const dx = e.changedTouches[0].clientX - sx, dy = e.changedTouches[0].clientY - sy;
    if (Math.abs(dx) > 60 && Math.abs(dx) > 1.5 * Math.abs(dy) && !e.target.closest("canvas")) go(dx < 0 ? 1 : -1);
    sx = null;
  });
  addEventListener("hashchange", () => { const k = slides.findIndex((s) => `#${s.id}` === location.hash); if (k >= 0 && k !== cur) render(k, Math.sign(k - cur)); });
  let rt = null, lastW = innerWidth, lastH = innerHeight;
  addEventListener("resize", () => {
    if (innerWidth === lastW && Math.abs(innerHeight - lastH) < 80) return; // ignore mobile URL-bar jitter
    lastW = innerWidth; lastH = innerHeight;
    clearTimeout(rt); rt = setTimeout(() => drawVisual(slides[cur], false), 150);
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => drawVisual(slides[cur], false));
}

async function start() {
  const opt = (u) => fetch(u).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  [R, nets, W, A, L, follow] = await Promise.all([fetch("data/results.json").then((r) => r.json()), fetch("data/networks.json").then((r) => r.json()), opt("data/walkforward.json"), opt("data/advanced.json"), opt("data/limits.json"), fetch("data/followup.json?v=expiry17").then(r=>r.json())]);
  story = buildStory();
  slides = SLIDES.filter((s) => !s.when || s.when());
  if (quick) slides = slides.filter(s => ["start","sold","delta","band","network","tail","liquidity"].includes(s.id));
  bindNav();
  const k = slides.findIndex((s) => `#${s.id}` === location.hash);
  render(k >= 0 ? k : 0);
}
start().catch((e) => { $("t-stage").innerHTML = `<p class="t-loading">The tour could not load: ${e.message}</p>`; });
