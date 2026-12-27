// Registered Merton contrast and separate descriptive replays.
const fixed = x => x.toFixed(3);
const signed = x => (x > 0 ? "+" : "") + fixed(x);
const pc = x => (100*x).toFixed(1) + "%";
const fmt = ([v,l,h]) => signed(v) + " [" + signed(l) + ", " + signed(h) + "]";
const label = k => k.startsWith("projection_") ? "Jump hedge · width " + k.split("_")[1] :
  k.startsWith("ww_") ? "WW × " + k.slice(3) : k === "delta" ? "BS delta" : "Leland";
export const conclusion = p => p.saving[1] > 0 ? "The ensemble reduced tail loss in this simulation." :
  p.saving[2] < 0 ? "The classical rule reduced tail loss in this simulation." : "The simulation left the difference uncertain.";

const ruleNames = {
  delta: "Black–Scholes delta", ww: "Whalley–Wilmott",
  projection: "Adaptive projection", rv_delta: "Delta · realized vol",
  rv_ww: "WW · realized vol",
};

export function renderRisk(host, data) {
  if (host.querySelector(".risk-view")) return;
  const markets = {merton:"Merton", rbergomi:"Rough Bergomi", gbm:"GBM", heston:"Heston"};
  const notes = {
    merton: "The specialist reduced losses in the worst 1% despite spending more on trades than WW.",
    rbergomi: "The specialist had the lowest trading cost and both tail losses. WW had the lowest mean loss.",
    gbm: "WW had the lowest loss in the worst 5%. The generalist led in the worst 1%.",
    heston: "WW had the smallest spread of losses. The generalist had the lowest losses in both tails."
  };
  const metrics = [["cost","Mean cost"],["mean","Mean loss"],["sd","Loss SD"],["cvar95","CVaR 95%"],["cvar99","CVaR 99%"]];
  host.innerHTML = `<div class="risk-view">
    <label>Market <select aria-label="Market for cost and risk comparison">
      ${Object.entries(markets).map(([k,n])=>`<option value="${k}">${n}</option>`).join("")}
    </select></label>
    <div class="risk-controls">
      <label><input type="checkbox" checked data-proj> Adaptive projection</label>
      <label><input type="checkbox" data-ci> 95% intervals</label>
    </div><div aria-live="polite"></div></div>`;
  const select = host.querySelector("select");
  function update() {
    const {paths,scores,intervals} = data[select.value];
    const toggle = host.querySelector("[data-proj]");
    toggle.parentElement.style.display = scores.projection ? "flex" : "none";
    const base = scores.projection && toggle.checked ? "projection" : "ww";
    const label = base === "ww" ? "WW" : "Projection";
    if (host.querySelector("[data-ci]").checked) {
      const fmt = x => (x > 0 ? "+" : "") + x.toFixed(4);
      const cards = ["wide","special"].map(key => {
        const row = (name,[v,l,h]) => `<div>${name} <b>${fmt(v)}</b> [${fmt(l)}, ${fmt(h)}]</div>`;
        const d = intervals[base][key];
        return `<div class="risk-note"><strong>${key === "wide" ? "Generalist" : "Specialist"}</strong>
          ${row("Mean loss", d.mean)}${row("CVaR 99%", d.cvar99)}</div>`;
      });
      host.querySelector("[aria-live]").innerHTML = `
        <strong>${label} minus network · USD per call</strong>
        <div>Positive means the network lost less.</div>${cards.join("")}
        <small>Exploratory 95% intervals from 2,000 paired path resamples. Policies stay fixed. No adjustment for multiple comparisons.</small>`;
      return;
    }
    const rows = metrics.map(([k,label]) => {
      const values = [base,"wide","special"].map(key => scores[key][k]);
      return `<tr><th scope="row">${label}</th>${values.map(v=>`<td>${v === Math.min(...values) ? `<strong>${v.toFixed(4)}</strong>` : v.toFixed(4)}</td>`).join("")}</tr>`;
    }).join("");
    host.querySelector("[aria-live]").innerHTML = `
      <table><caption>USD per call · ${paths.toLocaleString("en-US")} paths</caption>
      <thead><tr><th scope="col">Measure</th><th scope="col">${label}</th><th scope="col">Generalist</th><th scope="col">Specialist</th></tr></thead>
      <tbody>${rows}</tbody></table>
      <small>Bold marks the lowest estimate in each row. The worst 1% contains ${paths/100} paths per strategy.</small>
      <div class="risk-note">${base === "projection" ? "The projection had the lowest mean loss. The specialist lost less in the worst 1%." : notes[select.value]}</div>`;
  }
  host.querySelector(".risk-view").addEventListener("change",update);
  update();
}

export function renderClassics(host, stress) {
  if (host.querySelector(".classic-check")) return;
  const options = stress.rows.map(({model, rate, vol}, i) =>
    `<option value="${i}">${model === "merton" ? `Merton · ${rate} jumps/yr` : "Rough Bergomi"} · ${Math.round(vol*100)}%</option>`
  ).join("");
  host.innerHTML = `<div class="classic-check">
    <label>Simulation <select aria-label="Simulation for classical comparisons">${options}</select></label>
    <div aria-live="polite"></div></div>`;
  const select = host.querySelector("select");
  function update() {
    const r = stress.rows[Number(select.value)];
    const refs = Object.entries(r.classical).map(([k,x]) => [ruleNames[k],x.score,x.saving]);
    const rows = [["Merton specialist",r.special,null],["Generalist",r.wide,r.saving],...refs];
    host.querySelector("[aria-live]").innerHTML = `
      <strong>Average loss in the worst 5% · $ per call</strong>
      ${rows.map(([name,score,ci])=>`<div class="classic-score">
        <span>${name}</span><b>${fixed(score)}</b>
        ${ci ? `<small>Gap ${fmt(ci)}</small>` : ""}
      </div>`).join("")}
      <small>Gap = loss minus specialist loss. Positive favors the specialist. Unadjusted paired 95% intervals.</small>`;
  }
  select.addEventListener("change",update);
  update();
}

export function stressChart(stress) {
  const rows = stress.rows;
  const left = Math.min(0, ...rows.map(r => r.saving[1])) - 0.025;
  const right = Math.max(0, ...rows.map(r => r.saving[2])) + 0.025;
  const x = v => 100 * (v - left) / (right - left);
  return `<div class="stress-chart"><strong>Reduction in tail loss · $ per call</strong><br><small>The vertical tick marks zero difference.</small>
    ${rows.map(({model,vol,rate,saving:[v,lo,hi]}) => {
      const name = model === "merton" ? `Merton · ${rate}/yr · ${Math.round(vol*100)}%` : "Rough Bergomi · 20%";
      return `<div class="stress-case"><span>${name}</span><b>${signed(v)}</b>
        <div aria-hidden="true" style="--zero:${x(0)}%;--start:${x(lo)}%;--span:${x(hi)-x(lo)}%;--point:${x(v)}%"></div>
        <small>95% interval [${signed(lo)}, ${signed(hi)}]</small></div>`;
    }).join("")}</div>`;
}

export function tailBars(data, caseName="expiry_lag1_spread",compact=false) {
  const p = data.primary, b = data.b3[caseName];
  const bars = (title,rows,prefix) => {
    const hi = Math.max(...rows.map(r=>r[1]));
    return `<div class="tail-bars"><strong>${title}</strong>${rows.map(([k,v],i)=>`<div class="tail-row"><span>${k}</span><b>${prefix}${fixed(v)}</b>
      <div><i class="${i===rows.length-1 ? "tail-net" : ""}" style="width:${100*v/hi}%"></i></div></div>`).join("")}</div>`;
  };
  return bars("Simulated jumps · 30 days",[[label(p.selected),p.classical[p.selected]],["20 networks together",p.ensemble]],"$") +
    bars(caseName.startsWith("expiry") ? "BOVA11 · at expiry" : "BOVA11 · target exit day 5",[["BS delta",b.delta.es],["Delta · implied vol",b.iv.es],...(compact ? [] : [["Classic band",b.ww.es]]),["20 networks together",b.ensemble.es]],"R$");
}

export function renderLiquidity(host, b) {
  if (host.querySelector("[data-cap]")) return;
  host.innerHTML = `<div class="risk-view liquidity">
    <label>Prior spread <select data-cap><option value="all">All entries</option>
      <option value="30">Up to 30%</option><option value="20">Up to 20%</option><option value="10">Up to 10%</option></select></label>
    <label>Exit <select data-exit><option value="">Day 5 target</option><option value="expiry_">Expiry</option></select></label>
    <label>View <select data-breakdown>
      <option value="omit">Expiry check</option>
      <optgroup label="Intervals by block length">
      ${[5,10,20,40,60].map(n=>`<option value="${n}" ${n===20?"selected":""}>Blocks of ${n} dates</option>`).join("")}
      </optgroup><optgroup data-prices label="Day 5 buyback · 10% cap">
      <option value="ask">Buy back at ask</option><option value="half">Halfway to ask</option>
      <option value="mid">Buy at midpoint</option>
      <option value="sensitivity">Midpoint checks</option>
      </optgroup><optgroup label="Worst 5% by hedge">
      <option value="ensemble">Network breakdown</option><option value="delta">Delta breakdown</option>
      <option value="iv">IV delta breakdown</option><option value="ww">WW breakdown</option></optgroup>
    </select></label>
    <div aria-live="polite"></div></div>`;
  const view = host.querySelector("[data-breakdown]");
  const omitLabel = document.createElement("label");
  omitLabel.innerHTML = 'Omit expiry <select data-omit></select>';
  view.parentElement.after(omitLabel);
  const omit = omitLabel.querySelector("select");
  const cap = host.querySelector("[data-cap]"), exit = host.querySelector("[data-exit]");
  function update() {
    const r = b[exit.value+"liquidity"][cap.value];
    const names = {delta:"Delta",iv:"IV delta",ww:"WW",ensemble:"Network"};
    const prices = host.querySelector("[data-prices]");
    if (!r.buyback && prices.contains(view.selectedOptions[0])) view.value = "20";
    prices.hidden = prices.disabled = !r.buyback;
    const key = view.value;
    omitLabel.style.display = key === "omit" ? "flex" : "none";
    if (key === "omit") {
      const rows = Object.entries(r.expiry_check.rows).sort((a,b) =>
        b[1].tail_counts.ensemble - a[1].tail_counts.ensemble);
      if (omit.dataset.sample !== cap.value + exit.value) {
        omit.dataset.sample = cap.value + exit.value;
        omit.replaceChildren(...rows.map(([date])=>new Option(date,date)));
      }
      const selected = r.expiry_check.rows[omit.value];
      const top = rows.slice(0,2).reduce((n,[,v])=>n+v.tail_counts.ensemble,0);
      const gap = (s,k) => signed(s[k] - s.ensemble);
      host.querySelector("[aria-live]").innerHTML = `
        <strong>${r.entries.toLocaleString("en-US")} entries · ${rows.length} expiries</strong>
        <div>Two expiries account for ${top} of the network’s ${r.tail} worst trades (${pc(top/r.tail)}).</div>
        <table class="omit-table"><caption>CVaR gap vs network · R$ per unit</caption>
        <thead><tr><th>Rule</th><th>Before</th><th>After</th><th>Lower</th></tr></thead>
        <tbody>${["delta","iv","ww"].map(k=>`<tr><th scope="row">${names[k]}</th><td>${gap(r.scores,k)}</td><td>${gap(selected.scores,k)}</td><td>${rows.filter(([,v])=>v.scores[k]<v.scores.ensemble).length}/${rows.length}</td></tr>`).join("")}</tbody></table>
        <small>Removed ${selected.removed} entries, including ${selected.tail_counts.ensemble} in the network’s original tail. Each hedge now averages its worst ${selected.retained_tail} losses.</small>
        <small>Negative favors the rule. Lower counts omissions where it beat the network. Overlapping samples, quoted spreads.</small>`;
      return;
    }
    if (key === "sensitivity") {
      const {extended,batches} = r.midpoint_iv;
      const hits = batches.filter(([lo,hi])=>lo <= 0 && hi >= 0).length;
      const bound = v => (v > 0 ? "+" : "") + v.toFixed(4);
      host.querySelector("[aria-live]").innerHTML = `
        <strong>Midpoint · IV delta minus network</strong>
        <table><caption>95% limits · 40,000 draws each · R$ per unit</caption>
        <thead><tr><th>Block</th><th>Lower</th><th>Upper</th></tr></thead>
        <tbody>${Object.entries(extended).map(([n,[lo,hi]])=>`<tr><th scope="row">${n} dates</th><td>${bound(lo)}</td><td>${lo<=0 && hi>=0 ? `<strong>${bound(hi)}</strong>` : bound(hi)}</td></tr>`).join("")}</tbody></table>
        <small>The 40-date interval includes zero. With 20 dates, ${hits} of ${batches.length} batches of 2,000 draws included zero. Same trades throughout. Intervals are unadjusted.</small>`;
      return;
    }
    const price = r.buyback?.[key];
    const scores = price?.scores ?? r.scores;
    const intervals = price?.intervals ?? r.blocks[key];
    const tail = r.tails[key];
    if (tail) {
      const labels = {mark:"Repricing and hedge",option:"Option spread",etf:"ETF spread",funding:"Funding"};
      host.querySelector("[aria-live]").innerHTML = `
        <strong>${names[key]} · ${r.tail} worst of ${r.entries.toLocaleString("en-US")} trades</strong>
        <table class="tail-parts"><caption>${tail.dates} entry dates in this tail · R$ per unit</caption>
        <tbody>${Object.entries(labels).map(([k,label])=>`<tr><th scope="row">${label}</th><td>${fixed(tail.parts[k])}</td></tr>`).join("")}
        <tr><th scope="row">Average loss</th><td><strong>${fixed(r.scores[key])}</strong></td></tr></tbody></table>
        <small>Option spreads account for ${pc(tail.parts.option/r.scores[key])} of this loss. Each hedge has its own worst trades. Rounding may affect totals.</small>`;
      return;
    }
    host.querySelector("[aria-live]").innerHTML = `
      <strong>${r.entries.toLocaleString("en-US")} entries · ${r.dates} dates</strong>
      <table><caption>Average of the worst ${r.tail} losses · R$ per unit</caption>
      <thead><tr><th>Hedge</th><th>Loss</th><th>Minus network [95% CI]</th></tr></thead>
      <tbody>${Object.entries(names).map(([key,name])=>`<tr><th scope="row">${name}</th><td>${fixed(scores[key])}</td><td>${key==="ensemble" ? "Reference" : fmt(intervals[key])}</td></tr>`).join("")}</tbody></table>
      <small>Negative favors the classical hedge. 2,000 paired resamples · ${price ? 20 : key} entry dates per block · unadjusted. ${price ? "Only the option buyback changes. Halfway means between midpoint and ask. Expiry settlements stay fixed." : "Same trades across block lengths."}</small>`;
  }
  cap.onchange = exit.onchange = view.onchange = omit.onchange = update;
  update();
}

export function renderTails(host,data) {
  if (!data) return;
  const {primary:p,fx,b3:b,state} = data;
  const c=data.challenge;
  const scores = Object.values(p.seeds);
  const row = (title,c) => `<tr><th scope="row">${title}</th><td>${pc(c.classical)}</td><td>${pc(c.ensemble)}</td><td>${pc(c.saving)}</td></tr>`;
  host.innerHTML = `<div class="eyebrow">Follow-up · 20 independent training runs</div>
    <h3>How bad were the worst 5% of losses?</h3>
    <p>CVaR averages the losses in that worst 5% for each strategy. Lower is better. We averaged the share positions before charging trading costs. Each chart starts at zero and has its own scale.</p>
    <div class="tail-layout"><div><p><strong>Registered simulation.</strong> ${conclusion(p)} Tail-loss reduction per call on 100,000 new paths were ${fmt(p.saving)} dollars (95% paired interval). Individual networks scored $${fixed(Math.min(...scores))} to $${fixed(Math.max(...scores))}. We selected the rule on separate paths. In a second, exploratory test neither group of 20 showed a clear gain over an adaptive rule.</p>
    <p><strong>Transfer to Brazilian options.</strong> The same networks faced real BOVA11 quotes and interest on borrowed cash. We model selling at the bid and either paying the payoff at expiry or buying back at the ask from day five. These hypothetical trades overlap across ${b.dates} dates in 2024–25.</p>
    <p>Of ${b.selected} candidates, ${b.selected-b.entry_available} lacked entry quotes and ${b.cutoff} expired beyond the data. We kept all ${b.complete} remaining trades. ${b.missing_five} had to wait beyond day five. Without ETF quotes, we pause rebalancing and estimate exit costs. The implied volatility rule uses option quotes to estimate how much prices might move.</p>
    <fieldset><legend>Explore the transfer test</legend>
    <label><input type="checkbox" checked data-expiry> Hold until expiry</label>
    <label><input type="checkbox" checked data-lag> Use the prior close for hedge decisions</label>
    <label><input type="checkbox" checked data-spread> Cross the quoted spreads</label></fieldset></div>
    <div class="tail-output" aria-live="polite"></div></div>
    <p><strong>Missing prices can reverse rankings.</strong> Across all 2,447 entries, 207 lacked an ETF quote at expiry. Raising the assumed exit half-spread from 0.25% to 2% moved Whalley–Wilmott (WW) from lowest to highest tail loss. We use 1% as the reference.</p>
    <details id="liquidity"><summary>Do tighter option spreads change the outcome?</summary>
    <div class="tail-layout"><div><p>Screen by the previous closing gap between option ask and bid, divided by their midpoint. This panel uses prior signals and quoted spreads unless you change the buyback price. Its controls are independent of the switches above.</p>
    <p>At the 10% cap with buyback at the ask, all five block lengths favor the three classical rules at the day-five target. At expiry, every interval for that cap includes zero. Choose a hedge under View to see what made up its worst losses. IV delta uses volatility inferred from option prices.</p>
    <p><strong>What if we buy back below the ask?</strong> Select 10% and Day 5 target, then compare buyback prices under View. At the hypothetical midpoint, the network still has the highest estimated tail loss. Select Midpoint checks. With 40,000 draws, the IV delta interval barely excludes zero for 20 dates and includes zero for 40 dates.</p>
    <p><strong>Does one expiry drive the result?</strong> Choose Expiry check to remove a contractual expiry across all strikes. Dates are ordered by how often they appear in the network’s worst trades. At the 10% cap, all three rules had lower estimated losses in every day-five omission. At maturity each gap changed sign across omissions.</p>
    <p>These exploratory groups overlap. Different contracts qualify at each cutoff. A tight spread yesterday does not guarantee a trade today.</p></div><div data-liquidity></div></div></details>
    <details><summary>What changes when we specialize the training?</summary>
    <p>Five networks and five four-parameter bands around Black–Scholes delta trained under each recipe. Each fit used 600 updates. We traded the mean positions within each group. Each row uses 50,000 fresh paths. Lower dollar loss is better.</p>
    <div class="scroll"><table><thead><tr><th>Market</th><th>Broad net</th><th>Broad band</th><th>Jump net</th><th>Jump band</th></tr></thead><tbody>
    ${Object.entries(data.matched).map(([k,x])=>`<tr><th>${k.toUpperCase()}</th>${["wide_net","wide_band","special_net","special_band"].map(n=>`<td>${fixed(x.scores[n])}</td>`).join("")}</tr>`).join("")}
    </tbody></table></div><p>The jump specialists also beat the separately calibrated projection band in Merton by ${fmt(data.matched.merton.against_projection)} dollars. Their losses exceeded the generalists’ in GBM and Heston. Training changed both market variety and quote noise. Intervals are exploratory and hold fitted policies fixed.</p></details>
    <details id="risk"><summary>Trading costs, average losses and the worst 1%</summary>
    <div class="tail-layout"><div><p>In Merton, the adaptive projection uses the model’s jump law. Against it, the specialist lost $0.0170 more on average and $0.3324 less in the worst 1% per call. Uncheck the projection to compare with WW. In Merton, the specialist reduced average loss in the worst 1% by 12.9% against Whalley–Wilmott (WW). Its average trading cost rose 4.7% and its loss standard deviation rose 3.9%.</p>
    <p>Mean loss includes trading costs and excludes the premium. Standard deviation (SD) measures the spread of all losses. CVaR 95% and 99% average the worst 5% and 1% for each hedge.</p>
    <p>Each network group trades the average position of five networks. These estimates reuse previous simulations at 20% volatility and 10 bp costs. Select 95% intervals to see uncertainty in the differences for mean loss and CVaR 99%. <a href="tour.html#risk">Explore in the tour</a></p></div>
    <div data-risk-host></div></div></details>
    <details id="classics"><summary>How does the specialist compare with classical hedges?</summary>
    <div class="tail-layout"><div><p>Choose one of six scenarios. We replayed the same 20,000 paths per scenario for every method. Savings equal the other method’s loss minus the specialist’s loss.</p>
    <p>In Merton, the adaptive projection uses the true jump distribution for its centre. Its four width parameters stay fixed. At 15% volatility the interval against this rule includes zero.</p>
    <p>Rough Bergomi has no price jumps. Instead of applying a Merton projection, we also tested delta and Whalley–Wilmott (WW) with volatility estimated from past returns. The specialist saved $0.465 versus standard WW in this replay.</p>
    <p>These exploratory checks reuse the six sets of paths below. Intervals hold all fits fixed. <a href="tour.html#classics">Guided comparison</a></p></div>
    <div data-classic-host></div></div></details>
    <details id="stress"><summary>Six more tests of the Merton specialist</summary>
    <div class="tail-layout"><div><p>We kept both groups of five networks fixed. Each test uses 20,000 fresh paths. Positive reductions mean the specialist had lower average loss in the worst 5%. The dot marks the estimate and the line shows an unadjusted paired interval.</p>
    <p>Merton labels give the expected jumps per year and annual volatility. We include every path, even when no jump occurs. At 30% volatility the interval crosses zero.</p>
    <p>The biggest observed reduction came in Rough Bergomi, a continuous model with irregular volatility. Neither group trained on it. This result alone cannot explain what the networks learned.</p>
    <p><a href="tour.html#stress">Open the guided explanation</a> · <a href="https://github.com/kido-ops/deep-hedging-lab/blob/main/results/transfer_stress.json">Full estimates</a></p></div>
    ${stressChart(data.stress)}</div></details>
    <details><summary>Does a simpler rule catch up?</summary>
    <p>On 100,000 separate simulated paths, we compared two groups of 20 networks with a four-parameter rule tuned directly for the worst 5%. Its four parameters control widths around a model-based hedge that knows the jump distribution. The networks trained on mixed markets. Lower loss is better.</p>
    <p>Fixed band $${fixed(c.constant)} · Adaptive band $${fixed(c.adaptive)} · First group $${fixed(c.groups[20][0])} · New group $${fixed(c.groups[20][1])}.</p>
    <p>Tail-loss reductions against the adaptive rule with 95% intervals were ${fmt(c.saving_100)} and ${fmt(c.saving_120)} dollars. These exploratory intervals hold the fits fixed. Two groups cannot establish training reliability.</p></details>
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
    const prefix = host.querySelector("[data-expiry]").checked ? "expiry_" : "";
    const key = prefix + "lag" + Number(host.querySelector("[data-lag]").checked) + (host.querySelector("[data-spread]").checked ? "_spread" : "_mid");
    const selected=b[key].ensemble, t=selected.tail, paired=b[prefix+"paired_vs_ensemble"];
    host.querySelector(".tail-output").innerHTML = tailBars(data,key) +
      `<p class="hint">Network losses in its worst 5% (R$ per unit) · hedge and option revaluation ${fixed(t.mark)}, option spread ${fixed(t.option)}, ETF spread ${fixed(t.etf)}, financing ${fixed(t.funding)}. Each strategy has its own worst cases.</p>` +
      (key.endsWith("lag1_spread") ? `<p class="hint">Tail-loss reduction vs delta ${fmt(paired.delta)}, vs implied-volatility delta ${fmt(paired.iv)}, vs classic band ${fmt(paired.ww)}. Exploratory 95% intervals in reais. ${prefix ? "All include zero." : "The 20-date interval favours implied-volatility delta. The 40-date interval includes zero."}</p>` : '<p class="hint">Sensitivity only. Same-close signals and midpoint trades can be optimistic.</p>');
    if (key.endsWith("lag1_spread")) {
      const blocks=b[prefix+"blocks"];
      host.querySelector(".tail-output").insertAdjacentHTML("beforeend",`<details><summary>How sensitive is this comparison?</summary><p>Nearby entries share price moves. We resampled consecutive dates together. Tail-loss reductions against implied-volatility delta in reais with 95% intervals</p>
      ${Object.entries(blocks).map(([k,x])=>`<p class="hint">${k} dates · ${fmt(x.iv)}</p>`).join("")}
      <p>Forced exits without ETF quotes affected ${b[prefix+"missing_unwind"]} observations. Across assumed half-spreads of 0.25% to 2%, network tail loss ranged from R$${fixed(selected.unwind_bp[25])} to R$${fixed(selected.unwind_bp[200])}. The main case uses 1%.</p></details>`);
    }
  };
  renderLiquidity(host.querySelector("[data-liquidity]"), b);
  renderRisk(host.querySelector("[data-risk-host]"), data.risk);
  renderClassics(host.querySelector("[data-classic-host]"), data.stress);
  host.addEventListener("change", e => {
    if (e.target.matches("[data-expiry],[data-lag],[data-spread]")) update();
  });
  update();
}
