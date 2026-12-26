// The network held between 0 and 1 share, on twelve currencies no earlier test had used. Results of dhlab.limits (data/limits.json).
import { attachCSV } from "./csv.js";
const num = (x, d = 1) => (Number(Math.abs(x).toFixed(d)) === 0 ? "" : x < 0 ? "−" : "") + Math.abs(x).toFixed(d);
const pp = (x, d = 1) => num(100 * x, d);
export const flip = (d) => ({ v: -d[0], lo: -d[2], hi: -d[1] }); // price difference -> saving
export const ci = (s) => `${pp(s.v)} [${pp(s.lo)}, ${pp(s.hi)}]`;
const HEDGER = { delta: "BS delta", classical: "Rule selected on past US data", wide: "Network, simulated training only", hist: "Network, plus real past data", limit: "Network, limited to 0–1 share" };
const say = (t, good, bad, none) => (t.sig === -1 ? good : t.sig === 1 ? bad : none);
const near = (x) => x.sig === 0 && x.d[2] < 0; // interval excludes zero, but not after the correction for two tests
export const mainRow = (L) => L.pooled.find((r) => r.cost === L.cost);

// Rows of a forest plot: { label, s: saving, n, unit, k: class }.
export function forest(rows, label) {
  const lo = Math.min(0, ...rows.map((r) => r.s.lo)), hi = Math.max(0, ...rows.map((r) => r.s.hi)), X = (v) => (100 * (v - lo)) / (hi - lo);
  return `<div class="forest" role="table" aria-label="${label}">${rows.map((r) => `<div class="fr ${r.k}" role="row"><span class="fl" role="cell">${r.label}<small>${r.n.toLocaleString("en-US")} ${r.unit ?? "windows"}</small></span>
    <span class="ft" aria-hidden="true"><i class="z" style="left:${X(0)}%"></i><i class="b" style="left:${X(r.s.lo)}%;width:${X(r.s.hi) - X(r.s.lo)}%"></i><i class="d" style="left:${X(r.s.v)}%"></i></span>
    <span class="fv" role="cell">${ci(r.s)}</span></div>`).join("")}</div>`;
}

export function currencyAnswer(L) {
  const t = mainRow(L).tests, a = t.limit_vs_hist, b = t.limit_vs_classical;
  return `${say(a, "The limit helps", "The limit hurts", near(a) ? "The estimated gain from limiting positions failed the planned test" : "The limit makes no clear difference")} (saving ${ci(flip(a.d))}% of the premium). Against the selected classical rule the network is ${say(b, "significantly cheaper", "significantly dearer", "still not distinguishable")} (${ci(flip(b.d))}%).`;
}

export function renderCurrencies(host, L) {
  const M = mainRow(L), t = M.tests, a = t.limit_vs_hist, b = t.limit_vs_classical, fresh = L.markets.filter((m) => m.fresh), seen = L.markets.filter((m) => !m.fresh);
  const name = (m) => ({ us: "US stocks", bz: "Brazilian real" })[m] ?? L.names[m], bp = (c) => Math.round(1e4 * c);
  const span = (k) => { const v = L.leave_one_out.map((r) => -r[k][0]); return `${pp(Math.min(...v))} to ${pp(Math.max(...v))}`; };
  const cross = (k) => L.leave_one_out.filter((r) => (r[k][1] > 0 || r[k][2] < 0) !== (t[k === "vs_hist" ? "limit_vs_hist" : "limit_vs_classical"].d[1] > 0 || t[k === "vs_hist" ? "limit_vs_hist" : "limit_vs_classical"].d[2] < 0)).map((r) => name(r.without));
  const heavy = Object.entries(M.weight).sort((x, y) => y[1] - x[1]).slice(0, 2), other = L.pooled.filter((r) => r.cost !== L.cost);
  const without = (m) => { const r = L.leave_one_out.find((x) => x.without === m); return `Without the ${name(m)}, the saving against the classical choice is ${ci(flip(r.vs_classical))}% and the gain from the limit ${ci(flip(r.vs_hist))}%.`; };
  const better = (k) => fresh.filter((m) => m[k][0] < 0).length;
  host.innerHTML = `<p>The previous checks found that the network trained on real past data sometimes holds more than one share per option sold, which adds directional exposure. Cutting the excess helped, but on the same two markets where the problem had been seen.
  So the network was trained again with its position held between 0 and 1 during US fine-tuning and evaluation, and tested on ${fresh.length} currencies that no earlier test had touched. The currencies, the two main comparisons and the statistics were committed before any result.</p>
  <p class="callout"><strong>${say(a, "The limit helps on new markets.", "The limit hurts on new markets.", near(a) ? "On new markets the limit seems to help, but it just misses the bar set in advance." : "On new markets the limit makes no difference we can detect.")} ${say(b, "The network now beats the selected classical rule.", "The network loses to the selected classical rule.", "The interval allows both a loss and a gain against the selected rule.")}</strong>
  Over ${M.n.toLocaleString("en-US")} windows since ${M.first.slice(0, 4)}, it saves ${ci(flip(a.d))}% of the premium against the network without the limit, and ${ci(flip(b.d))}% against the classical choice.${near(a) ? ` The first interval excludes zero on its own; after the planned correction for two tests its p-value is ${a.p_holm.toFixed(3)}, above 0.05.` : ""}</p>
  <figure><p class="chart-title">Limited network: saved against the selected classical rule, in % of the premium, at ${bp(L.cost)} bp</p>
  ${forest([{ label: `All ${fresh.length} currencies`, s: flip(b.d), n: M.n, k: "main" }, ...fresh.map((m) => ({ label: name(m.market), s: flip(m.vs_classical), n: m.n, k: "sub" }))], "Savings by currency")}
  <figcaption>Dot: estimate; bar: 95% interval; right of the line the network is cheaper. Only the first row was a planned test; the others describe. Each currency is quoted as the Federal Reserve publishes it, so in some a rise means a stronger dollar and in others a weaker one.</figcaption></figure>
  ${M.n === 80508 && M.last === "2026-11-04" && b.d[0] === 0.129 ? `<p><strong>Exploratory replay of the original 6,709 dates.</strong> The three training seeds saved +0.8%, +0.4% and −39.9% against the selected rule. Removing all windows exposed to 15 January 2015 changed the pooled estimate from −12.9% to +4.0%. These checks use the original sample and cannot confirm a new claim.</p>
  <p>Simply limiting the old network at execution saved 19.6% against the unlimited version. Retraining added 1.8% [−0.3, 3.9]. Against the selected rule, the limited network reduced average loss in the worst 5% by 2.5% of the model premium [−0.7, 5.9]. Both intervals are unadjusted.</p>` : ""}
  <p><strong>What drives it.</strong> The limit lowers the price in ${better("vs_hist")} of the ${fresh.length} currencies, and the limited network is cheaper than the classical choice in ${better("vs_classical")}. Without the limit the network held more than 1.01 shares on ${pp(M.over.hist)}% of window-days.
  The two largest currency weights below are for entire histories. The reference rule is selected on past US data from delta and seven band widths, each with two volatility inputs. Together,
  ${name(heavy[0][0])} and the ${name(heavy[1][0])} account for ${pp(heavy[0][1] + heavy[1][1], 0)}% of the weight in the classical price, more than twice their share of the data. ${without("sz")} Leaving out one currency at a time, the saving against the classical choice ranges from ${span("vs_classical")}% and the gain from the limit from ${span("vs_hist")}%.
  ${(() => { const c = [["vs_classical", "the classical choice"], ["vs_hist", "the unlimited network"]].map(([k, l]) => [l, cross(k)]).filter(([, x]) => x.length);
    return c.length ? c.map(([l, x]) => `Against ${l}, whether the interval excludes zero depends on including: ${x.join(", ")}.`).join(" ") : "No single currency changes which of the two intervals excludes zero."; })()}</p>
  <p><strong>What it could have missed.</strong> Twelve currencies are not twelve independent tests, since they share the dollar; the intervals draw all currencies of a date together. A single unadjusted normal test with the observed standard error would detect about ${pp(M.mde80, 0)}% of the premium four times out of five, assuming stable variance. At the stricter first Holm step the corresponding estimate is about ${pp(M.mde80 * 3.083 / 2.8016, 0)}%. Neither is a guarantee of power. By CVaR 95, the average loss in the worst 5% of windows, which depends less on single days, the limited network scores ${pp(M.cvar95.limit)}% against ${pp(M.cvar95.classical)}% for the classical choice and ${pp(M.cvar95.hist)}% without the limit (described, not tested).
  Against the classical choice the saving is ${other.map((r) => `${ci(flip(r.tests.limit_vs_classical.d))}% at ${bp(r.cost)} bp`).join(" and ")} (not planned as tests).</p>
  <div class="scroll"><table id="t9"></table></div>
  <p class="hint">Price and CVaR 95 (in grey) in % of the premium; lower is better. The last rows are the markets of the earlier tests, for reference. Intervals: moving-block bootstrap over dates (blocks of ${L.block}). Data: Federal Reserve Board, H.10 release.</p>`;
  const keys = Object.keys(HEDGER), best = (r) => Math.min(...keys.map((k) => r.price[k]));
  const row = (label, r, cls = "") => `<tr${cls}><td>${label}</td>${keys.map((k) => `<td class="num ${r.price[k] === best(r) ? "best" : ""}">${pp(r.price[k])}${r.cvar95 ? ` <span class="sub2">${pp(r.cvar95[k])}</span>` : ""}</td>`).join("")}</tr>`;
  host.querySelector("#t9").innerHTML = `<thead><tr><th>Market</th>${keys.map((k) => `<th>${HEDGER[k]}</th>`).join("")}</tr></thead><tbody>`
    + L.pooled.map((r) => row(`All ${fresh.length}, ${bp(r.cost)} bp`, r)).join("") + fresh.map((m, i) => row(name(m.market), m, i ? "" : ' class="grp"')).join("") + seen.map((m, i) => row(`${name(m.market)} (seen before)`, m, i ? "" : ' class="grp"')).join("") + "</tbody>";
  attachCSV(host.querySelector("#t9"), "deep-hedging-lab-currencies.csv");
}
