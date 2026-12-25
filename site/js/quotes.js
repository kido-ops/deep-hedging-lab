// Bid and ask (dhlab.quotes, data/quotes.json): the dealer's price on each side of the same call.
import { drawChart, legend } from "./charts.js";
import { attachCSV } from "./csv.js";
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const M = { gbm: "GBM", heston: "Heston", merton: "Merton jumps" }, H = { delta: "BS delta", ww: "Whalley-Wilmott", ww_tuned: "WW, tuned width", nn: "Neural band" };
const bp = (c) => Math.round(c * 1e4), f = (x, d = 3) => (x < 0 ? "−" : "") + Math.abs(x).toFixed(d);

export function renderQuotes(host, Q) {
  const cells = Q.rows, wins = (k) => cells.filter((r) => r.tests[k].sig === -1).length, losses = (k) => cells.filter((r) => r.tests[k].sig === 1).length;
  const at = (m, c = 0.001) => cells.find((r) => r.model === m && r.cost === c);
  const cut = (m) => { const h = at(m).hedgers; return Math.round(100 * (1 - h.nn.spread / h.ww.spread)); }, g = at("gbm").hedgers;
  const tally = (k) => `${wins(k)} of ${cells.length} cells${losses(k) ? ` and wider in ${losses(k)}` : ""}`;
  host.innerHTML = `<h3>Both sides of the quote: bid and ask</h3>
  <p>A dealer also buys options. A second set of networks learned to hedge a call the dealer <em>owns</em>. The ask is what the dealer must charge to sell; the bid is the most they can pay to buy.
  The gap between them holds only trading cost and the risk no hedge removes, so better hedging means a tighter quote. Under GBM at 10 bp the network quotes ${f(g.nn.bid, 2)} / ${f(g.nn.ask, 2)} and
  Whalley-Wilmott ${f(g.ww.bid, 2)} / ${f(g.ww.ask, 2)}.</p>
  <p>The network's gap is significantly narrower than textbook Whalley-Wilmott's in ${tally("nn_vs_ww")}, and than the version with tuned widths in ${tally("nn_vs_ww_tuned")}. At 10 bp it is
  ${["gbm", "heston", "merton"].map((m) => `${Math.abs(cut(m))}% ${cut(m) >= 0 ? "narrower" : "wider"} than the textbook's under ${M[m]}`).join(", ")}.
  Under jumps the gain is almost all on the ask (${f(at("merton").hedgers.ww.ask, 2)} to ${f(at("merton").hedgers.nn.ask, 2)}; the bid moves from ${f(at("merton").hedgers.ww.bid, 2)} to ${f(at("merton").hedgers.nn.bid, 2)}): a dealer who owns the call has little to fear from a jump.</p>
  <figure class="wide"><div class="fig3">${Object.keys(M).map((m, i) => `<div><p class="chart-title">(${"abc"[i]}) ${M[m]}</p><canvas data-m="${m}"></canvas></div>`).join("")}</div><div class="legend" id="qt-leg"></div>
    <figcaption>Ask minus bid for the at-the-money 30-day call at 20% vol, by trading cost; lower is better. Bars: 95% intervals. Each panel has its own scale.</figcaption></figure>
  <div class="scroll"><table id="qt-t"></table></div>
  <p class="hint">Each cell: bid / ask, then the gap. ${Q.n_paths.toLocaleString("en-US")} fresh paths, the same for both sides and all hedgers; exponential utility with risk aversion 1. Pricing both sides with deep hedging follows Carbonneau and Godin (2021).</p>`;
  const ks = Object.keys(H);
  host.querySelector("#qt-t").innerHTML = `<thead><tr><th>Market</th><th>Cost</th>${ks.map((k) => `<th>${H[k]}</th>`).join("")}<th>Network's gap minus tuned WW's</th></tr></thead><tbody>` + Object.keys(M).flatMap((m) => cells.filter((r) => r.model === m).map((r, i) => {
    const best = Math.min(...ks.map((k) => r.hedgers[k].spread)), t = r.tests.nn_vs_ww_tuned;
    return `<tr${i ? "" : ' class="grp"'}><td>${i ? "" : M[m]}</td><td>${bp(r.cost)} bp</td>${ks.map((k) => { const h = r.hedgers[k]; return `<td class="num ${h.spread === best ? "best" : ""}">${f(h.bid, 2)} / ${f(h.ask, 2)} <span class="sub2">${f(h.spread)}</span></td>`; }).join("")}
      <td class="num ${t.sig === -1 ? "good" : t.sig === 1 ? "bad" : ""}">${f(t.d[0])} [${f(t.d[1])}, ${f(t.d[2])}]</td></tr>`; })).join("") + "</tbody>";
  attachCSV(host.querySelector("#qt-t"), "deep-hedging-lab-bid-ask.csv");
  const draw = () => {
    const L = { delta: { color: css("--delta"), marker: "square" }, ww: { color: css("--ww"), marker: "triangle" }, ww_tuned: { color: css("--ww"), marker: "triangle", open: true, dash: [5, 3] }, nn: { color: css("--nn"), marker: "circle" } };
    host.querySelectorAll("canvas").forEach((c) => {
      const rows = cells.filter((r) => r.model === c.dataset.m), x = rows.map((r) => bp(r.cost));
      drawChart(c, { series: ks.map((k) => ({ x, y: rows.map((r) => r.hedgers[k].spread), color: L[k].color, dash: L[k].dash, width: 1.4 })),
        errors: ks.map((k) => ({ x, y: rows.map((r) => r.hedgers[k].spread), lo: rows.map((r) => r.hedgers[k].spread_ci[0]), hi: rows.map((r) => r.hedgers[k].spread_ci[1]), ...L[k], name: H[k] })),
        xTicks: x, xPad: 0.06, minor: false, hoverX: x, height: 250, xLabel: "trading cost, bp", yLabel: c.dataset.m === "gbm" ? "ask minus bid" : undefined, marginLeft: 56, yFmt: (v) => v.toFixed(1), tipFmt: (v) => f(v), tipTitle: (v) => `${v} bp` });
    });
    legend(host.querySelector("#qt-leg"), ks.map((k) => ({ label: H[k], ...L[k] })));
  };
  window.addEventListener("redraw-note", draw); draw();
}
