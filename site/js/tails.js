// Registered Merton contrast and separate descriptive replays.
const fixed = x => x.toFixed(3);
const signed = x => (x > 0 ? "+" : "") + fixed(x);
const pc = x => (100*x).toFixed(1) + "%";
const fmt = ([v,l,h]) => signed(v) + " [" + signed(l) + ", " + signed(h) + "]";
const label = k => k.startsWith("projection_") ? "Jump hedge · width " + k.split("_")[1] :
  k.startsWith("ww_") ? "WW × " + k.slice(3) : k === "delta" ? "BS delta" : "Leland";
export const conclusion = p => p.saving[1] > 0 ? "The ensemble reduced tail loss in this simulation." :
  p.saving[2] < 0 ? "The classical rule reduced tail loss in this simulation." : "The simulation left the difference uncertain.";

export function tailBars(data, caseName="lag1_spread") {
  const p = data.primary, b = data.b3[caseName];
  const bars = (title,rows,prefix) => {
    const hi = Math.max(...rows.map(r=>r[1]));
    return `<div class="tail-bars"><strong>${title}</strong>${rows.map(([k,v],i)=>`<div class="tail-row"><span>${k}</span><b>${prefix}${fixed(v)}</b>
      <div><i class="${i===rows.length-1 ? "tail-net" : ""}" style="width:${100*v/hi}%"></i></div></div>`).join("")}</div>`;
  };
  return bars("Simulated jumps · 30 days",[[label(p.selected),p.classical[p.selected]],["20 networks together",p.ensemble]],"$") +
    bars("BOVA11 · five sessions",[["BS delta",b.delta.es],["Classic band",b.ww.es],["20 networks together",b.ensemble.es]],"R$");
}

export function renderTails(host,data) {
  if (!data) return;
  const {primary:p,fx,b3:b,state} = data;
  const scores = Object.values(p.seeds);
  const row = (title,c) => `<tr><th scope="row">${title}</th><td>${pc(c.classical)}</td><td>${pc(c.ensemble)}</td><td>${pc(c.saving)}</td></tr>`;
  host.innerHTML = `<div class="eyebrow">Follow-up · 20 independent training runs</div>
    <h3>How bad were the worst 5% of losses?</h3>
    <p>CVaR averages the losses in that worst 5% for each strategy. Lower is better. We averaged the share positions before charging trading costs. Each chart starts at zero and has its own scale.</p>
    <div class="tail-layout"><div><p><strong>Registered simulation.</strong> ${conclusion(p)} Savings per call on 100,000 new paths were ${fmt(p.saving)} dollars (95% paired interval). Individual networks scored $${fixed(Math.min(...scores))} to $${fixed(Math.max(...scores))}. The classical rule was selected on a separate sample.</p>
    <p><strong>Brazilian options · exploratory.</strong> We model selling at the bid and covering at the ask five sessions later using B3 quotes and Selic financing. ${b.complete.toLocaleString("en-US")} of ${b.selected.toLocaleString("en-US")} candidates had the required quotes. Overlapping observations on ${b.dates} entry dates, 2024–25. Prices are per ETF unit. Missing quotes can bias the sample. Fills are hypothetical.</p>
    <p>With delayed signals and quoted spreads, savings in reais per unit were ${fmt(b.paired_vs_ensemble.delta)} against delta and ${fmt(b.paired_vs_ensemble.ww)} against the classic band. Brackets show exploratory 95% intervals.</p>
    <fieldset><legend>Brazilian replay assumptions</legend>
    <label><input type="checkbox" checked data-lag> Use the prior close for hedge decisions</label>
    <label><input type="checkbox" checked data-spread> Cross the quoted spreads</label></fieldset></div>
    <div class="tail-output" aria-live="polite"></div></div>
    <details><summary>All 20 runs and the combined position</summary>
    <p>Each seed starts a different network. The FX column uses the corresponding networks after training on earlier US returns. Trading the average position can change both costs and which losses fall into the worst 5%.</p>
    <div class="scroll"><table><thead><tr><th>Run</th><th>Jumps ($)</th><th>FX (% of premium)</th></tr></thead><tbody>
    <tr><th scope="row">Combined</th><td>${fixed(p.ensemble)}</td><td>${pc(fx.cases.base.ensemble)}</td></tr>
    ${Object.entries(p.seeds).map(([id,v]) => `<tr><th scope="row">${id}</th><td>${fixed(v)}</td><td>${pc(fx.seeds[id])}</td></tr>`).join("")}
    </tbody></table></div></details>
    <details><summary>Currency stress tests and the Swiss franc loss</summary>
    <p>In the original study, after the January 2015 shock, two networks sold their whole position. The third kept ${state.seeds[2].held.toFixed(3)} units for one more day because its band was unusually wide. With zero initial inventory at that decision it would have held zero.</p>
    <p>Below, 20 new networks trained on simulated data and fine-tuned on past US data hedge synthetic calls on the same 12 currencies. Values are tail loss as a share of a model premium. Savings are classical minus ensemble. Both past samples selected delta. The base savings interval is ${pc(fx.cases.base.interval[1])} to ${pc(fx.cases.base.interval[2])}. These are exploratory replays with assumed interest rates.</p>
    <div class="scroll"><table><thead><tr><th>Scenario</th><th>Rule</th><th>Ensemble</th><th>Saving</th></tr></thead><tbody>
    ${row("10 bp · zero rates",fx.cases.base)}${row("One-day delay",fx.cases.lag)}${row("Rates 5% / 2%",fx.cases.positive)}${row("Rates 5% / 8%",fx.cases.negative)}${row("5% / 2% · delay · 20 bp",fx.cases.wide_lag)}</tbody></table></div></details>
    <p class="hint"><a href="https://github.com/kido-ops/deep-hedging-lab/blob/f9eb39d/PROTOCOL.md">Registered plan</a> · <a href="https://github.com/kido-ops/deep-hedging-lab/blob/main/FOLLOWUP.md">Methods, data and limitations</a>. The interactive simulator below uses the original networks.</p>`;
  const update = () => {
    const key = "lag" + Number(host.querySelector("[data-lag]").checked) + (host.querySelector("[data-spread]").checked ? "_spread" : "_mid");
    const timing = key.startsWith("lag1") ? "Prior close" : "Same close";
    const cost = key.endsWith("_spread") ? "quoted spreads" : "midpoints";
    host.querySelector(".tail-output").innerHTML = tailBars(data,key) + `<p class="hint">BOVA11 · ${timing} · ${cost}</p>`;
  };
  host.addEventListener("change",update);
  update();
}
