// The top of the page: three results and one chart, all read from the study files.
import { forest, flip, ci, mainRow } from "./currencies.js";

export function renderSummary(host, R, W, L) {
  const at = (m) => R.in_model.find((r) => r.model === m && r.cost === 0.001).hedgers, M3 = ["gbm", "heston", "merton"];
  const cells = R.in_model.filter((r) => r.cost > 0), wins = cells.filter((r) => ["ww", "delta", "leland", "ww_tuned"].every((b) => r.tests[`nn_vs_${b}`].sig === -1)).length;
  const rec = Math.round(100 * Math.min(...M3.map((m) => { const h = at(m); return (h.ww.price - h.distilled.price) / (h.ww.price - h.nn.price); })));
  const items = [
    [`${wins}/${cells.length}`, "Original sample · Holm count", "In the original sample, the network scored below delta, Leland and both versions of Whalley–Wilmott in the calm and changing-volatility models. None of the four jump settings cleared the statistical threshold against all four rules.", "fig-price"],
    [`≈${rec}%`, "The smallest share recovered", "At 10 bp, six coefficients tuned separately for each market recover about 82–95% of the estimated gain over the textbook band. One shared formula loses to that band in the calm market.", "fig-distill"],
  ];
  let chart = "";
  if (W && L) {
    const t = mainRow(L).tests.limit_vs_classical, s = flip(t.d), c = W.control.find((x) => x.cost === W.main_cost), of = (m) => L.markets.find((x) => x.market === m), us = of("us"), br = of("bz"), k = L.markets.filter((m) => m.fresh).length;
    items.push([t.sig === -1 ? `${Math.round(100 * s.v)}%` : t.sig === 1 ? "Loses" : "No proof", t.sig === -1 ? "On real currencies, part of the edge survives" : t.sig === 1 ? "On real currencies, the classical hedger wins" : "On real markets, the edge is not confirmed",
      `On ${k} currencies it had never seen, its saving against the selected rule is ${ci(s)}% of the premium${t.sig === 0 ? ": the interval includes zero" : ""}.`, "fig-currencies"]);
    chart = `<figure><p class="chart-title">How much the network saves against the selected rule, in % of the option's premium</p>
      ${forest([{ label: "Simulation · unconstrained", s: flip(c.test.d), n: c.n, unit: "paths", k: "sim" }, { label: `${k} currencies, never seen before`, s, n: mainRow(L).n, k: "main" },
        { label: "US stocks, 1950 on", s: flip(us.vs_classical), n: us.n, k: "sub" }, { label: "Dollar/real, 2000 on", s: flip(br.vs_classical), n: br.n, k: "sub" }], "Savings on simulated and real markets")}
      <figcaption>Dot: estimate; bar: 95% interval. Right of the vertical line the network is cheaper; a bar that crosses it proves nothing either way. Trading cost: ${Math.round(1e4 * L.cost)} bp. Simulation uses the original simulation-trained network. Historical returns use a different network fine-tuned on past US returns with a 0–1 position limit. The reference premium is a model estimate.</figcaption></figure>`;
  }
  host.innerHTML = `<ol class="keys">${items.map(([v, h, p, id]) => `<li><b class="key-v">${v}</b><h3>${h}</h3><p>${p} <a href="#${id}">See the details</a></p></li>`).join("")}</ol>${chart}`;
}
