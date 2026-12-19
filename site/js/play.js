// "Hedge it yourself": the reader hedges one path by hand, day by day, and is
// then compared with BS delta, Whalley-Wilmott and the neural band on that path.
import { simulate, runHedger, HEDGERS, nnBand, bsDelta, ncdf, PRODUCTS, N_STEPS, DT, STRIKE, S0 } from "./engine.js";
import { drawChart, legend } from "./charts.js";

const $ = (id) => document.getElementById(id);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const MODELS = { gbm: "GBM", merton: "Jumps", heston: "Heston" };
const RIVALS = ["nn", "ww", "delta"];
const NAMES = { you: "You", nn: "Neural band", ww: "Whalley-Wilmott", delta: "BS delta" };
const VOL = 0.2;

let nets = null, g = null;

// Black-Scholes value of the call (zero rates), the liability marked each day.
function callValue(s, tau) {
  if (tau <= 0) return Math.max(s - STRIKE, 0);
  const sd = VOL * Math.sqrt(tau), d = (Math.log(s / STRIKE) + 0.5 * sd * sd) / sd;
  return s * ncdf(d) - STRIKE * ncdf(d - sd);
}

function newGame() {
  const pick = $("play-model").value;
  const model = pick === "surprise" ? Object.keys(MODELS)[Math.floor(Math.random() * 3)] : pick;
  const cost = +$("play-cost").value / 1e4;
  const seed = Math.floor(Math.random() * 2 ** 31);
  const spot = Array.from(simulate(model, VOL, 1, seed));
  const legs = PRODUCTS.call, net = nets[model];
  const pol = { nn: HEDGERS.nn(net), ww: HEDGERS.ww(legs), delta: HEDGERS.delta(legs) };
  const rivals = {};
  for (const k of RIVALS) {
    const r = runHedger(pol[k], Float64Array.from(spot), 1, VOL, cost, legs);
    rivals[k] = Array.from(r.unit).slice(0, N_STEPS);
  }
  const band = [];
  for (let t = 0; t < N_STEPS; t++) band.push(nnBand(net, Math.log(spot[t] / STRIKE), (N_STEPS - t) * DT, VOL, cost));
  g = { model, hidden: pick === "surprise", cost, spot, rivals, band, units: [], day: 0, prev: 0, premium: callValue(S0, N_STEPS * DT) };
  setPos(deltaAt(0));
  $("play-result").hidden = true;
  $("play-next").disabled = false; $("play-pos").disabled = false; $("play-delta").disabled = false; $("play-hold").disabled = false;
  render();
}

const deltaAt = (t) => bsDelta(Math.log(g.spot[t] / STRIKE), (N_STEPS - t) * DT, VOL);
function setPos(v) { $("play-pos").value = v.toFixed(2); $("play-pos-out").textContent = (+$("play-pos").value).toFixed(2); render(); }

// Mark-to-market P&L after `days` days of holding units[0..days-1]:
// premium received + stock gains - costs - current value of the call.
function account(units, days) {
  let gains = 0, costs = 0, traded = 0, prev = 0;
  for (let t = 0; t < days; t++) {
    const u = units[t], d = Math.abs(u - prev);
    costs += g.cost * d * g.spot[t]; traded += d; gains += u * (g.spot[t + 1] - g.spot[t]); prev = u;
  }
  const liability = callValue(g.spot[days], (N_STEPS - days) * DT);
  return { gains, costs, traded, liability, pl: g.premium + gains - costs - liability };
}

function step() {
  if (!g || g.day >= N_STEPS) return;
  g.units.push(+$("play-pos").value);
  g.day++;
  if (g.day >= N_STEPS) return finish();
  render();
}

function finish() {
  $("play-next").disabled = true; $("play-pos").disabled = true; $("play-delta").disabled = true; $("play-hold").disabled = true;
  render();
  const rows = { you: account(g.units, N_STEPS) };
  for (const k of RIVALS) rows[k] = account(g.rivals[k], N_STEPS);
  const beaten = RIVALS.filter((k) => rows.you.pl > rows[k].pl).length;
  const order = ["you", ...RIVALS].sort((a, b) => rows[b].pl - rows[a].pl);
  const colors = { you: css("--ink"), nn: css("--nn"), ww: css("--ww"), delta: css("--delta") };
  $("play-table").innerHTML =
    `<thead><tr><th>Hedger</th><th>P&amp;L</th><th>Costs paid</th><th>Shares traded</th></tr></thead><tbody>` +
    order.map((k) => `<tr${k === "you" ? ' class="you"' : ""}><td><span class="swatch" style="background:${colors[k]}"></span>${NAMES[k]}</td>
      <td class="num">${rows[k].pl.toFixed(2)}</td><td class="num">${rows[k].costs.toFixed(2)}</td><td class="num">${rows[k].traded.toFixed(2)}</td></tr>`).join("") + "</tbody>";
  const verdict = ["All three hedgers beat you on this path.", "You beat one of the three.", "You beat two of the three.", "You beat all three on this path."][beaten];
  $("play-verdict").innerHTML = `<strong>${verdict}</strong> ${g.hidden ? `The market was <b>${MODELS[g.model]}</b>. ` : ""}One path is mostly luck, though: a hedge is judged on the spread of outcomes over many paths, which is what the lab above measures.`;
  $("play-result").hidden = false;
}

function render() {
  if (!g) return;
  const t = g.day, colors = { you: css("--ink"), nn: css("--nn"), ww: css("--ww"), delta: css("--delta") };
  const xs = Array.from({ length: t + 1 }, (_, i) => i);
  const smin = Math.min(...g.spot), smax = Math.max(...g.spot), pad = (smax - smin) * 0.15 + 0.5;
  drawChart($("play-spot"), {
    series: [{ x: [0, 30], y: [STRIKE, STRIKE], color: css("--muted"), width: 1, dash: [4, 4] }, { x: xs, y: g.spot.slice(0, t + 1), color: css("--ink"), width: 2, dots: false }],
    xDomain: [0, 30], yDomain: [Math.min(smin, STRIKE) - pad, Math.max(smax, STRIKE) + pad], height: 170, yFmt: (v) => v.toFixed(0), xTicks: [0, 5, 10, 15, 20, 25, 30],
  });
  const done = t >= N_STEPS, hints = $("play-hints").checked || done;
  const shown = done ? N_STEPS : t + 1;
  const series = [];
  if (hints) {
    series.push({ x: Array.from({ length: shown }, (_, i) => i), y: Array.from({ length: shown }, (_, i) => deltaAt(i)), color: css("--delta"), width: 1, dash: [3, 3] });
  }
  if (done) for (const k of ["ww", "nn"]) series.push({ x: [...Array(N_STEPS).keys(), N_STEPS], y: [...g.rivals[k], g.rivals[k][N_STEPS - 1]], color: colors[k], width: 1.8, step: true });
  const mine = [...g.units, ...(done ? [] : [+$("play-pos").value])];
  series.push({ x: [...mine.keys(), mine.length], y: [...mine, mine[mine.length - 1]], color: colors.you, width: 2.6, step: true });
  const bands = hints ? [{ x: Array.from({ length: shown }, (_, i) => i), lo: g.band.slice(0, shown).map((b) => b[0]), hi: g.band.slice(0, shown).map((b) => b[1]), color: css("--nn") + "38" }] : [];
  drawChart($("play-units"), { series, bands, xDomain: [0, 30], yDomain: [-0.02, 1.02], height: 170, yFmt: (v) => v.toFixed(1), xLabel: "trading day" });
  legend($("play-legend"), [
    { label: "you", color: colors.you },
    ...(hints ? [{ label: "BS delta", color: colors.delta, dash: true }, { label: "network's no-trade band", color: css("--nn") + "66" }] : []),
    ...(done ? [{ label: "Neural band", color: colors.nn }, { label: "Whalley-Wilmott", color: colors.ww }] : []),
  ]);
  const a = account(g.units, t);
  $("play-day").textContent = done ? "Expired" : `Day ${t} of 30 · stock ${g.spot[t].toFixed(2)}`;
  $("play-stats").innerHTML = [
    ["Costs paid", a.costs.toFixed(2)],
    ["Shares traded", a.traded.toFixed(2)],
    ["P&L so far", (a.pl >= 0 ? "+" : "") + a.pl.toFixed(2)],
  ].map(([l, v]) => `<div><span>${l}</span><b>${v}</b></div>`).join("");
  $("play-market").textContent = g.hidden && !done ? "Market: hidden until the end" : `Market: ${MODELS[g.model]} · vol 20% · cost ${g.cost * 1e4} bp`;
}

export async function startPlay() {
  if (!$("play")) return;
  nets = await fetch("data/networks.json").then((r) => r.json());
  $("play-new").addEventListener("click", newGame);
  $("play-model").addEventListener("change", newGame);
  $("play-cost").addEventListener("change", newGame);
  $("play-hints").addEventListener("change", render);
  $("play-pos").addEventListener("input", () => { $("play-pos-out").textContent = (+$("play-pos").value).toFixed(2); render(); });
  $("play-delta").addEventListener("click", () => setPos(deltaAt(g.day)));
  $("play-hold").addEventListener("click", () => setPos(g.units.length ? g.units[g.units.length - 1] : 0));
  $("play-next").addEventListener("click", step);
  $("play-pos").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); step(); } });
  window.addEventListener("redraw-note", render);
  newGame();
}
