// The top of the page: three results and one chart, all read from the study files.
import { forest, flip, ci, mainRow } from "./currencies.js";

export function renderSummary(host, R, W, L) {
  const at = (m) => R.in_model.find((r) => r.model === m && r.cost === 0.001).hedgers, j = at("merton"), M3 = ["gbm", "heston", "merton"];
  const cells = R.in_model.filter((r) => r.cost > 0), wins = cells.filter((r) => ["ww", "delta", "leland", "ww_tuned"].every((b) => r.tests[`nn_vs_${b}`].sig === -1)).length;
  const rec = Math.round(100 * Math.min(...M3.map((m) => { const h = at(m); return (h.ww.price - h.distilled.price) / (h.ww.price - h.nn.price); })));
  const items = [
    [`${Math.round((100 * (j.ww.price - j.nn.price)) / j.ww.price)}%`, "In simulated markets, the network wins", `That is how much cheaper it hedges than the classic Whalley-Wilmott band when the stock can jump. It beats every classical hedger at once in ${wins} of ${cells.length} settings.`, "fig-price"],
    [`${rec}%+`, "Six numbers do most of its work", "A two-line formula copied from the network keeps at least this much of its edge over the classic band, in each of the three markets.", "fig-distill"],
  ];
  let chart = "";
  if (W && L) {
    const t = mainRow(L).tests.limit_vs_classical, s = flip(t.d), c = W.control.find((x) => x.cost === W.main_cost), of = (m) => L.markets.find((x) => x.market === m), us = of("us"), br = of("bz"), k = L.markets.filter((m) => m.fresh).length;
    items.push([t.sig === -1 ? `${Math.round(100 * s.v)}%` : t.sig === 1 ? "Loses" : "No proof", t.sig === -1 ? "On real currencies, part of the edge survives" : t.sig === 1 ? "On real currencies, the classical hedger wins" : "On real markets, the edge is not confirmed",
      `On ${k} currencies it had never seen, its saving against the best classical hedger is ${ci(s)}% of the premium${t.sig === 0 ? ": the interval includes zero" : ""}.`, "fig-currencies"]);
    chart = `<figure><p class="chart-title">How much the network saves against the best classical hedger, in % of the option's premium</p>
      ${forest([{ label: "Simulated markets", s: flip(c.test.d), n: c.n, unit: "paths", k: "sim" }, { label: `${k} currencies, never seen before`, s, n: mainRow(L).n, k: "main" },
        { label: "US stocks, 1950 on", s: flip(us.vs_classical), n: us.n, k: "sub" }, { label: "Dollar/real, 2000 on", s: flip(br.vs_classical), n: br.n, k: "sub" }], "Savings on simulated and real markets")}
      <figcaption>Dot: estimate; bar: 95% interval. Right of the vertical line the network is cheaper; a bar that crosses it proves nothing either way. Trading cost: ${Math.round(1e4 * L.cost)} bp. On real markets the network is the one held between 0 and 1 share.</figcaption></figure>`;
  }
  host.innerHTML = `<ol class="keys">${items.map(([v, h, p, id]) => `<li><b class="key-v">${v}</b><h3>${h}</h3><p>${p} <a href="#${id}">See the details</a></p></li>`).join("")}</ol>${chart}`;
}
