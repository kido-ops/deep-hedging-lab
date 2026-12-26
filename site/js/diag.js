// "Why no reliable edge on real markets?" Results of dhlab.diagnostics (data/diagnostics.json).
import { drawChart, legend } from "./charts.js";
import { attachCSV } from "./csv.js";
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const num = (x, d = 1) => (Number(Math.abs(x).toFixed(d)) === 0 ? "" : x < 0 ? "−" : "") + Math.abs(x).toFixed(d);
const pp = (x, d = 1) => num(100 * x, d);
const flip = (d) => ({ v: -d[0], lo: -d[2], hi: -d[1] }); // price difference -> saving
const ci = (s) => `${pp(s.v)} [${pp(s.lo)}, ${pp(s.hi)}]`;
const NAMES = { us: "US stocks", brl: "dollar/real" }, cap = (s) => s[0].toUpperCase() + s.slice(1);
const HEDGER = { delta: "BS delta", classical: "Best classical", tilt: "Classical, fraction of delta allowed", wide: "Network, simulated training only", hist: "Network, plus real past data", flat: "Network, past data without its average return" };
const REGIME = { up_calm: "Rising, calm quote", up_wild: "Rising, high quote", down_calm: "Falling, calm quote", down_wild: "Falling, high quote" };
const verdict = (t, better, worse, none) => (t.sig === -1 ? better : t.sig === 1 ? worse : none);

export function renderDiag(host, G) {
  const mk = Object.keys(G.markets), M = G.markets, us = M.us, br = M.brl, sim = us.power.sim_effect;
  const hs = Object.values(G.tilt).map((t) => t[0]), T = (m, k) => M[m].tests[k], T2 = (m, k) => M[m].capped.tests[k];
  const rowsOf = (m) => M[m].regimes.map((r) => ({ l: REGIME[r.name], n: r.n, s: flip(r.d) }));
  const all = mk.flatMap((m) => rowsOf(m).map((r) => r.s)), lo = Math.min(0, ...all.map((s) => s.lo)), hi = Math.max(0, ...all.map((s) => s.hi)), X = (v) => (100 * (v - lo)) / (hi - lo);
  const excl = (m) => rowsOf(m).filter((r) => r.s.lo > 0 || r.s.hi < 0);
  const upper = (m) => flip(T(m, "hist_vs_classical").d).hi;
  host.innerHTML = `<details class="q" id="why-null"><summary><h3>Why is there no reliable edge on real markets?</h3>
    <p class="q-a">Partly because history is short: the US test could miss an edge as large as the simulated one ${Math.round(100 * (1 - us.power.at_sim))}% of the time.
    ${verdict(T("us", "flat_vs_hist"), "Chasing the past average return also hurt the network.", "The past average return does not explain it.", "Chasing the past average return is not the explanation we can show.")}</p></summary>
  <p>Four checks, suggested by papers that test hedging networks on real data (Chen et al., 2026; Zernikov, 2026; Ruf and Wang, 2022; Buehler et al., 2021). They are exploratory: the result above was
  already known. The plan was committed before any of them ran.</p>

  <figure class="wide"><div class="fig2"><div><p class="chart-title">(a) What the test can detect</p><canvas id="dg-power"></canvas></div>
    <div><p class="chart-title">(b) Saving by bootstrap block length</p><canvas id="dg-block"></canvas></div></div><div class="legend" id="dg-leg1"></div>
    <figcaption>(a) Chance that the walk-forward test finds a true saving of a given size, two-sided 5% test, normal approximation. Vertical line: the saving measured on simulated markets, ${pp(sim)}% of the premium.
    (b) The same estimate with 95% intervals that treat ever longer stretches of history as one observation. With blocks of 250 or 500 windows few blocks are left, so those intervals are rough.</figcaption></figure>
  <p><strong>Approximate sensitivity.</strong> These are single-test normal approximations at 5%, conditional on the fitted networks and observed standard errors. They omit Holm adjustment. To be found four times out of five, a saving must reach ${mk.map((m) => `${pp(M[m].power.mde80, 0)}% of the premium on ${NAMES[m]}`).join(" and ")}. The simulated one would be found
  ${mk.map((m) => `${Math.round(100 * M[m].power.at_sim)}%`).join(" and ")} of the time. So “not significant” is not “no edge”. What the data do say: the 95% interval
  ${mk.map((m) => `${upper(m) < sim ? "excludes" : "still allows"} a saving as large as the simulated one on ${NAMES[m]} (upper end ${pp(upper(m))}%)`).join(", and ")}.</p>
  <p><strong>Why the overlap matters.</strong> Windows that start on neighbouring days share almost all their prices. ${(() => { const one = mk.map((m) => [m, flip(M[m].blocks.find((b) => b.block === 1).d)]).filter(([, s]) => s.lo > 0 || s.hi < 0);
    return one.length ? `Treated as independent (block of 1), they would give an apparently clear answer on ${one.map(([m, s]) => `${NAMES[m]} (network ${s.v > 0 ? "cheaper" : "dearer"})`).join(" and ")}, which disappears once the overlap is respected.` : "Here the conclusion does not depend on it."; })()}</p>

  <p><strong>A rival that may hold less than delta.</strong> In some studies on real prices, networks learn to hold less than the Black-Scholes delta, and a fixed fraction of it already does well. Here the classical hedger gets that freedom too, choosing the fraction on the past:
  it picked ${hs.map((h) => num(h, 2)).join(", ")} in the four periods. ${mk.map((m) => `On ${NAMES[m]} the network's saving against it is ${ci(flip(T(m, "hist_vs_tilt").d))}, ${verdict(T(m, "hist_vs_tilt"), "significant", "a significant loss", "not significant")}`).join(". ")}.</p>
  <p><strong>Removing the average return.</strong> Stocks rose on average in the training data, and a network can learn to bet on that instead of hedging. Trained on the same past with the average return taken out, the network
  saves ${ci(flip(T("us", "flat_vs_hist").d))} against the original on US stocks: ${verdict(T("us", "flat_vs_hist"), "a significant improvement", "significantly worse", "no difference we can detect")}.
  On dollar/real, a check outside the three planned tests, it saves ${ci(flip(T("brl", "flat_vs_hist").d))}.</p>
  <div class="scroll"><table id="dg-t"></table></div>
  <p class="hint">Price in % of the premium at ${Math.round(1e4 * G.cost)} bp; lower is better, bold is the lowest. “Not ruled out”: member of the 90% model confidence set based on seed-averaged exponential losses before taking logs (Hansen, Lunde and Nason, 2011), the hedgers that cannot be told apart from the best one.</p>

  <figure><p class="chart-title">Saved against the selected rule, by kind of month, in % of the premium</p>
    <div class="forest" role="table" aria-label="Savings by market regime">${mk.flatMap((m) => rowsOf(m).map((r, i) => `<div class="fr sub ${r.s.lo > 0 || r.s.hi < 0 ? "hit" : ""}" role="row"><span class="fl" role="cell">${i === 0 ? `<b>${cap(NAMES[m])}</b><br>` : ""}${r.l}<small>${r.n.toLocaleString("en-US")} windows</small></span>
      <span class="ft" aria-hidden="true"><i class="z" style="left:${X(0)}%"></i><i class="b" style="left:${X(r.s.lo)}%;width:${X(r.s.hi) - X(r.s.lo)}%"></i><i class="d" style="left:${X(r.s.v)}%"></i></span><span class="fv" role="cell">${ci(r.s)}</span></div>`)).join("")}</div>
    <figcaption>Right of the line, the network is cheaper. Filled dot: the 95% interval excludes zero, before any correction for looking at eight groups. Whether a month rose or fell is known only afterwards, so this describes; it is not a trading rule.</figcaption></figure>
  <p>${mk.map((m) => { const e = excl(m); return e.length ? `On ${NAMES[m]} the interval excludes zero in: ${e.map((r) => `${r.l.toLowerCase()} (${r.s.v > 0 ? "network cheaper" : "network dearer"})`).join("; ")}.` : `On ${NAMES[m]} no group stands out.`; }).join(" ")}</p>

  <figure class="wide"><div class="fig2">${mk.map((m, i) => `<div><p class="chart-title">(${"ab"[i]}) ${cap(NAMES[m])}</p><div class="scroll">${gapTable(M[m].gap)}</div></div>`).join("")}</div>
    <figcaption>What the network does differently on the windows it was tested on: shares held minus Black-Scholes delta, in hundredths of a share. Rows: how far the price is from the strike, in standard deviations of what is left to run.
    Orange: holds less than delta; teal: more. Blank: fewer than 200 window-days. Average over all days: ${mk.map((m) => `${pp(M[m].gap.mean)} (${NAMES[m]})`).join(", ")}.</figcaption></figure>

  <p><strong>Directional exposure.</strong> Far above the strike the network holds more than 1.01 shares per option sold, adding exposure to price increases. It happens on
  ${mk.map((m) => `${pp(M[m].capped.over)}% of window-days on ${NAMES[m]}`).join(" and ")} (at most ${mk.map((m) => num(M[m].capped.max, 2)).join(" and ")} shares). Limiting the same networks to between 0 and 1 share
  saves ${mk.map((m) => `${ci(flip(T2(m, "hist_cap_vs_hist").d))} on ${NAMES[m]}`).join(" and ")}. The network trained on simulations alone barely changes under the limit, so the habit was picked up from the real past data. Against the selected rule, the limited network saves
  ${mk.map((m) => `${ci(flip(T2(m, "hist_cap_vs_classical").d))} (${NAMES[m]})`).join(" and ")}. This check was added after seeing the table above, so it is a lead, not evidence; the <a href="#fig-currencies">twelve currencies</a> are the test.</p>

  <figure class="wide"><div class="fig3" id="dg-tr">${G.traces.map((t, j) => `<div><p class="chart-title">(${"abc"[j]}) ${t.name}</p>${["spot", "units", "pl"].map((k) => `<canvas data-t="${j}" data-k="${k}"></canvas>`).join("")}</div>`).join("")}</div>
    <div class="legend" id="dg-leg2"></div><figcaption>Three dollar/real episodes, day by day. Top: the exchange rate, start = 100. Middle: dollars held per option sold. Bottom: running P&amp;L with the option marked at the starting quote, in % of the premium,
    before the premium is received. In all three the network ends up holding more than one dollar per option, so its P&amp;L follows the exchange rate. Dashed vertical line: ${G.traces.map((t) => t.day).join(", ")}. These are illustrations chosen by date, not evidence.</figcaption></figure></details>`;

  const best = Object.fromEntries(mk.map((m) => [m, Math.min(...Object.values(M[m].price))]));
  host.querySelector("#dg-t").innerHTML = `<thead><tr><th>Hedger</th>${mk.map((m) => `<th>${cap(NAMES[m])}: price</th><th>Not ruled out</th>`).join("")}</tr></thead><tbody>`
    + Object.keys(HEDGER).map((k) => `<tr><td>${HEDGER[k]}</td>${mk.map((m) => `<td class="num ${M[m].price[k] === best[m] ? "best" : ""}">${pp(M[m].price[k])}</td><td class="num">${M[m].mcs[k].in ? "yes" : "no"} (p = ${M[m].mcs[k].p.toFixed(2)})</td>`).join("")}</tr>`).join("") + "</tbody>";
  attachCSV(host.querySelector("#dg-t"), "deep-hedging-lab-diagnostics.csv");

  const draw = () => {
    if (!host.querySelector("details").open) return;
    const C = { us: css("--nn"), brl: css("--rv") }, shape = { us: "circle", brl: "square" }, $ = (id) => host.querySelector(id);
    drawChart($("#dg-power"), { series: mk.map((m) => ({ x: M[m].power.curve.map((p) => 100 * p[0]), y: M[m].power.curve.map((p) => 100 * p[1]), color: C[m], width: 1.8, dash: m === "brl" ? [6, 3] : undefined, name: cap(NAMES[m]) })),
      vlines: [{ x: 100 * sim, color: css("--axis") }], yDomain: [0, 100], yTicks: [0, 20, 40, 60, 80, 100], xLabel: "true saving, % of premium", yLabel: "chance of finding it, %", yFmt: (v) => v.toFixed(0), tipFmt: (v) => `${v.toFixed(0)}%`, tipTitle: (v) => `true saving ${v.toFixed(0)}%` });
    const bl = us.blocks.map((b) => b.block);
    drawChart($("#dg-block"), { errors: mk.map((m, j) => { const s = M[m].blocks.map((b) => flip(b.d)); return { x: s.map((_, i) => i + (j - 0.5) * 0.2), y: s.map((q) => 100 * q.v), lo: s.map((q) => 100 * q.lo), hi: s.map((q) => 100 * q.hi), color: C[m], marker: shape[m], name: cap(NAMES[m]) }; }),
      xTicks: bl.map((_, i) => i), xFmt: (v) => bl[Math.round(v)] ?? "", hoverX: bl.map((_, i) => i), xPad: 0.06, minor: false, zeroLine: true, xLabel: "windows per block", yLabel: "saving, % of premium", yFmt: (v) => num(v, 0), tipFmt: (v) => num(v, 1), tipTitle: (v) => `blocks of ${bl[Math.round(v)]}` });
    legend($("#dg-leg1"), mk.map((m) => ({ label: cap(NAMES[m]), color: C[m], marker: shape[m], dash: m === "brl" ? [6, 3] : undefined })));
    const K = { delta: { color: css("--delta") || css("--muted"), dash: [4, 3] }, classical: { color: css("--ww") }, hist: { color: css("--nn") } }, label = { delta: "BS delta", classical: "Best classical", hist: "Network" };
    host.querySelectorAll("#dg-tr canvas").forEach((c) => {
      const t = G.traces[+c.dataset.t], k = c.dataset.k, first = c.dataset.t === "0", line = (y, s, name) => ({ x: y.map((_, i) => i), y, width: 1.6, ...s, name });
      drawChart(c, { series: k === "spot" ? [line(t.spot, { color: css("--ink") }, "Dollar/real")] : Object.keys(K).map((h) => line(t[k][h].map((v) => (k === "pl" ? 100 * v : v)), K[h], label[h])),
        vlines: [{ x: t.event, color: css("--axis") }], xDomain: [0, 30], xTicks: [0, 10, 20, 30], height: k === "pl" ? 190 : 150, zeroLine: false, yFmt: (v) => num(v, k === "units" ? 1 : 0), tipFmt: (v) => num(v, k === "units" ? 2 : 1), tipTitle: (v) => `day ${v}`,
        yDomain: k === "units" ? [0, 1.42] : undefined, yTicks: k === "units" ? [0, 0.5, 1] : undefined, xLabel: k === "pl" ? "trading day" : undefined, yLabel: first ? { spot: "price", units: "held", pl: "P&L, %" }[k] : undefined, marginLeft: 60 });
    });
    legend($("#dg-leg2"), Object.keys(K).map((h) => ({ label: label[h], ...K[h] })));
  };
  host.querySelector("details").addEventListener("toggle", draw);
  window.addEventListener("redraw-note", draw);
}

// average position minus delta by moneyness (rows) and days left (columns); every cell prints its value
function gapTable(g) {
  const top = Math.max(...g.cells.flat().map(([v]) => Math.abs(v ?? 0))) || 1, R = g.z.length - 1;
  const lab = (i) => (g.z[i] === null ? `below ${num(g.z[i + 1], 1)}` : g.z[i + 1] === null ? `above ${num(g.z[i], 1)}` : `${num(g.z[i], 1)} to ${num(g.z[i + 1], 1)}`);
  const cell = ([v, n]) => (v === null ? `<td class="none" title="${n} window-days"></td>` : `<td title="${n.toLocaleString("en-US")} window-days" style="background:color-mix(in srgb, var(${v < 0 ? "--ww" : "--nn"}) ${Math.round((55 * Math.abs(v)) / top)}%, transparent)">${pp(v)}</td>`);
  return `<table class="gap"><thead><tr><th>price vs strike</th>${g.cells.map((_, j) => `<th>${g.days[j]}–${g.days[j + 1] + 1}</th>`).join("")}</tr></thead><tbody>${Array.from({ length: R }, (_, k) => R - 1 - k).map((i) => `<tr><th>${lab(i)}</th>${g.cells.map((c) => cell(c[i])).join("")}</tr>`).join("")}</tbody><tfoot><tr><td></td><td colspan="${g.cells.length}">days left</td></tr></tfoot></table>`;
}
