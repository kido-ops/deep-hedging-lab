"use strict";
const el = id => document.getElementById(id);
const val = id => el(id).value;
const f = x => x.toFixed(2);
const usd = x => "$"+f(x);
const pct = x => (100*x).toFixed(1)+"%";
const html = (id,s) => {el(id).innerHTML=s;};
function options(id,values,selected,suffix=""){
  html(id,values.map(v=>`<option value="${v}" ${v==selected?"selected":""}>${v}${suffix}</option>`).join(""));
}
function table(headers,rows,active){
  return "<table><thead><tr>"+headers.map(h=>`<th scope="col">${h}</th>`).join("")+
    "</tr></thead><tbody>"+rows.map(row=>`<tr class="${row[0]===active?"active":""}">${row.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")+"</tbody></table>";
}
function stats(entries){
  return entries.map(([key,value])=>`<div><small>${key}</small><b>${value}</b></div>`).join("");
}
function svg(label,stuff,height=280){
  return `<svg viewBox="0 0 460 ${height}" role="img" aria-label="${label}">${stuff}</svg>`;
}
function plot(row,selected){
  const points=Object.entries(row.validation);
  const max=Math.max(...points.map(([,r])=>r.risk))*1.06;
  const maxCost=Math.max(...points.map(([,r])=>r.cost),Number(val("budget")),1);
  const x=c=>56+378*Math.log1p(c)/Math.log1p(maxCost);
  const y=r=>225-r*191/max;
  let s='<text x="4" y="16" fill="currentColor">CVaR 95% ($)</text>';
  for(let i=0;i<=4;i++){
    const v=i*max/4;
    s+=`<path d="M56 ${y(v)}H435" stroke="var(--line)"/><text x="47" y="${y(v)+5}" text-anchor="end" fill="currentColor">${Math.round(v)}</text>`;
  }
  for(const v of [0,.5,1,2,4,8,16,32].filter(v=>v<=maxCost)){
    s+=`<text x="${x(v)}" y="248" text-anchor="middle" fill="currentColor">${v}</text>`;
  }
  s+='<text x="244" y="273" fill="currentColor" text-anchor="middle">Mean trading cost ($)</text>';
  const budget=x(+val("budget"));
  s+=`<path d="M${budget} 26V226" stroke="var(--ww)" stroke-dasharray="4 4"/>`;
  const line=row.frontier.map(k=>row.validation[k]).map((r,i,arr)=>
    (i ? x(r.cost)+","+y(arr[i-1].risk)+" " : "")+x(r.cost)+","+y(r.risk)).join(" ");
  s+=`<polyline points="${line}" fill="none" stroke="var(--nn)" stroke-width="2"/>`;
  for(const [k,r] of points){
    s+=`<circle cx="${x(r.cost)}" cy="${y(r.risk)}" r="4" fill="${row.frontier.includes(k)?"var(--good)":"var(--panel)"}" stroke="var(--muted)"><title>${k} · cost ${usd(r.cost)} · CVaR ${usd(r.risk)}</title></circle>`;
  }
  const r=row.validation[selected];
  s+=`<rect width="12" height="12" x="-6" y="-6" transform="translate(${x(r.cost)} ${y(r.risk)}) rotate(45)" fill="var(--ww)" stroke="var(--panel)"/>`;
  html("plot",svg("Validation frontier. Dashed line is the budget. Exact values in the policy table.",s));
}
function portfolio(data){
  const row=data.cases[val("market")+"-"+val("sticky")][val("depth")];
  const k=row.choices[val("budget")],r=row.test[k];
  html("result",stats([["Selected hedge",k],["Test cost",usd(r.cost)],["Test CVaR 95%",usd(r.risk)],["Test loss SD",usd(r.sd)]]));
  plot(row,k);
  const labels=[...new Set(["Separate","Net delta","Linear","Linear band","Smile delta","Delta + vega","Joint net","Unhedged",k])];
  html("compare",table(["Policy","Cost","Mean loss","CVaR"],labels.map(n=>{
    const a=row.test[n];return [n,f(a.cost),f(a.mean),f(a.risk)];
  }),k));
  const signed=x=>(x>0?"+":"")+f(x);
  const interval=([,lo,hi])=>signed(lo)+" to "+signed(hi);
  html("intervals",table(["Comparator","Gap","95% interval"],Object.entries(row.ci).map(([name,c])=>[name,signed(c[0]),interval(c)])));
  const fits=[...row.fits].sort((a,b)=>a-b);
  const [a,b,w]=row.params["Linear band"];
  html("fit-report",`Linear scales net delta by ${f(a)} and offsets it by ${b} shares. Linear band adds a ±${w} share buffer. The offset and width shrink at low exposure. Smile delta reprices the options after a small stock move. Individual fits ranged from ${usd(fits[0])} to ${usd(fits.at(-1))}, median ${usd((fits[9]+fits[10])/2)}. ${row.training ? "Mean individual CVaR "+usd(row.training.mean)+" (SD "+usd(row.training.sd)+"). Resampling training seeds gives a 95% interval of "+row.training.meanInterval.map(usd).join(" to ")+" for that mean on fixed test paths." : ""}`);
  const m=val("market"), sample=val("book-sample");
  const books=data.transferStudy.markets[m], fresh=sample!=="audit";
  const name=val("book-name");
  const book=books[name][sample];
  const ab=data.ablation.markets[m][name];
  html("ablation", table(["Training","Ramp","CVaR","Mean cost"],Object.entries(ab).map(([label,v])=>[...label.split(" "),usd(v.risk),usd(v.cost)])));
  html("ab-context",m+" · "+name+" · standard positions. Change the market or book above. Fixed depth 40, sticky moneyness and 20,000 paths. This panel is independent of the sample switch.");
  const selected=fresh?"General":"Joint net";
  html("transfer-intro",m+" · "+(sample==="inverse"?"Every option position changes sign. This sample uses a different path seed.":"Compare hedges on the same six test books.")+" Each sample uses 20,000 shared paths per market and sticky moneyness.");
  const scores=Object.values(books).map(r=>r[sample]);
  const wins=(v,metric)=>v[metric][selected]<v[metric]["Net delta"];
  const count=fn=>scores.filter(fn).length;
  html("win-count",selected+" vs delta · lower CVaR on "+count(v=>wins(v,"risk"))+"/6 books, lower mean cost on "+count(v=>wins(v,"cost"))+"/6, both on "+count(v=>wins(v,"risk")&&wins(v,"cost"))+"/6. Results share paths.");
  html("transfer",table(["Book","None","Delta",fresh?"General":"Joint"],Object.entries(books).map(([name,r])=>[name,...["Unhedged","Net delta",selected].map(k=>f(r[sample].risk[k]))]),val("book-name")));
  const ci=book.intervals;
  const vs=fresh?ci.againstGeneral:ci;
  const gaps=["Unhedged","Net delta"].map(k=>[k,signed(vs[k][0]),interval(vs[k])]);
  if(fresh)gaps.push(["Joint net",signed(-ci.General[0]),interval([0,-ci.General[2],-ci.General[1]])]);
  html("book-detail",table(["Policy","CVaR","Mean cost"],Object.entries(book.risk).map(([name,v])=>[name,usd(v),"$"+book.cost[name].toFixed(3)]),selected)+table(["Gap vs "+(fresh?"General":"Joint"),"USD","95% interval"],gaps));
  const tuned=data.scaled[m][name][val("scale-sign")];
  html("scaled",`<p>${m} · ${name} · multiplier <b>${f(tuned.a)}</b></p>`+
    table(["Policy","CVaR","Mean cost"],Object.entries(tuned.scores).map(([k,v])=>[k,usd(v.risk),"$"+v.cost.toFixed(3)]))+
    `<p>Scaled minus generalist: ${signed(tuned.gap[0])} USD. Paired 95% interval: ${interval(tuned.gap)}. Positive favors the generalist.</p>`);
  const key=val("effect"), summary=data.effects.summary[key], local=data.effects.markets[m][name][key];
  html("effects",table(["CVaR reduction","Estimate","95% interval"],[[name,signed(local[0])+"%",interval(local)],["Median of 18",signed(summary.median[0])+"%",interval(summary.median)]])+
    `<p>Worst case: ${summary.market} · ${summary.book} (${signed(summary.worst)}%).</p>`);
  const h=data.history.blocks[val("history-block")];
  html("replay",table(["Policy","CVaR","Mean loss","ETF cost"],Object.entries(h).map(([k,v])=>[k,f(v.risk),f(v.mean),f(v.etfCost)]))+
    `<p>Delta minus generalist: R$ ${f(h.Delta.gap[0])}. The 95% interval (${interval(h.Delta.gap)}) includes zero. The advantage remains uncertain.</p>`);
  {
  const level=val("cap-level"), cap=data.caps[m][name][val("scale-sign")][level];
  const cases=group=>Object.values(group).flatMap(books=>Object.values(books).flatMap(signs=>Object.values(signs).map(x=>x[level])));
  const rows=cases(data.caps), fresh=cases(data.retest.markets);
  const wins=k=>rows.filter(r=>r[k][0]>0).length;
  html("caps",`<p>At ${level}%, the network won ${wins("gap")}/36 against scaled delta and ${wins("bandGap")}/36 against the band search.</p>
    <p>${m} · ${name} · ${val("scale-sign")} · limit $${cap.cap.toFixed(3)} · ${cap.Band.width ? "maximum half-width "+cap.Band.width+" shares" : "width zero, scaled delta only"}.</p>`+
    table(["Policy","Size ×","Cost","CVaR"],["Delta","Band","General"].map(k=>{
      const r=cap[k];return [k,f(r.a),r.cost.toFixed(3)+(r.cost>cap.cap?"*":""),f(r.risk)];
    }))+table(["Rule vs net","Gap","95% interval"],[["Scaled delta",signed(cap.gap[0]),interval(cap.gap)],["Band search",signed(cap.bandGap[0]),interval(cap.bandGap)]])+
    '<p class="hint">Positive favors the network. Each paired interval uses 1,000 draws with policies fixed. Cases share paths within markets. No multiple-testing adjustment.</p>');
  const gap=r=>r.Band.risk-r.General.risk;
  const positive=rows.filter(r=>r.Band.width>0);
  const split=group=>{
    const rule=group.filter(r=>gap(r)<0 && r.Band.cost<r.General.cost).length;
    const net=group.filter(r=>gap(r)>0 && r.Band.cost>r.General.cost).length;
    const trade=group.filter(r=>gap(r)*(r.Band.cost-r.General.cost)<0).length;
    return [rule,net,trade];
  };
  const again=data.retest.markets[m][name][val("scale-sign")][level];
  const detail=(label,r)=>[label,gap(r).toFixed(4),(r.Band.cost-r.General.cost).toFixed(4)];
  const higher=positive.filter(r=>r.Band.a>r.Delta.a).length;
  const includesZero=r=>r.bandGap[1]<=0 && r.bandGap[2]>=0;
  const flips=[];
  for(const [market,books] of Object.entries(data.caps)){
    for(const [book,signs] of Object.entries(books)){
      for(const [sign,v] of Object.entries(signs)){
        const test=data.retest.markets[market][book][sign][level];
        if(gap(v[level])*gap(test)<0) flips.push(v[level]);
      }
    }
  }
  html("pareto",`<p>At ${level}%, the rule selected a positive width in ${positive.length}/36 cases and zero in ${rows.length-positive.length}. Of its ${rows.filter(r=>gap(r)<0).length} original CVaR wins, ${positive.filter(r=>gap(r)<0).length} used a positive width.</p><p>In ${higher} of ${positive.length} positive-width cases, the band used a larger delta multiplier. Actual holdings can differ from the target.</p>`+
    table(["Both lower","Rule","Net","Trade-off"],[["Original",...split(rows)],["Retest",...split(fresh)]])+
    `<p>The rule had lower CVaR in ${fresh.filter(r=>gap(r)<0).length}/36 retests. The CVaR winner changed in ${flips.filter(includesZero).length} of ${rows.filter(includesZero).length} cases whose original 95% interval included zero and in ${flips.filter(r=>!includesZero(r)).length} of ${rows.filter(r=>!includesZero(r)).length} cases whose interval excluded zero.</p><p>${m} · ${name} · ${val("scale-sign")}<br>Rule minus network in USD. Negative favors the rule.</p>`+
    table(["Sample","CVaR gap","Cost gap"],[detail("Original",cap),detail("Retest",again)]));
  const run=data.repeat[m][name];
  html("repeat",`<p>${m} · ${name} · standard. Ordinary delta minus generalist in USD, one gap per group: ${run.gaps.map(x=>signed(x)).join(", ")}.</p>`+
    table(["Resample","Mean gap","95% interval"],[["Paths",signed(run.paths[0]),interval(run.paths)],["Both",signed(run.joint[0]),interval(run.joint)]]));
  const length=val("history-length"), mode=val("history-mode");
  const w=mode==="minimum" && length==="60" ? data.history.walk : data.history[mode][length];
  const rounding=data.history.rounding;
  html("rounding",table(["Tail","Delta","Net","Gap"],[["16","floor"],["16.1","fractional"],["17","ceil"]].map(([n,k])=>[n,f(rounding.Delta[k]),f(rounding.General[k]),f(rounding.Delta[k]-rounding.General[k])])));
  const d=data.history.diagnostics,ex=Object.entries(d.expiries);
  html("walk",`<p>${w.n} spreads from ${w.first}. The worst ${Math.ceil(w.n/20)} losses form each tail. Positive gaps favor the network. Intervals use the selected block length.</p>`+
    table(["Policy","CVaR","95% gap interval"],Object.entries(w.blocks[val("history-block")]).map(([k,v])=>[k,f(v.risk),k==="General"?"Reference":interval(v.gap)])));
  const gaps=ex.map(([,v])=>v.gap);
  html("sensitivity",`<p>Full sample · ${d.joint} of the 17 worst trades overlap. Omitting one expiry at a time puts the delta minus network gap between R$ ${f(Math.min(...gaps))} and R$ ${f(Math.max(...gaps))}. Whole shares give R$ ${f(d.whole)}. Keeping only the ${d.timelyN} timely exits gives R$ ${f(d.timely)}, a hindsight check.</p>`+
    '<details><summary>Tail counts and gap without each expiry</summary>'+table(["Expiry","Delta","Net","Gap"],ex.map(([e,v])=>[e,v.Delta,v.General,f(v.gap)]))+'</details>');
  }
  const pipe=data.pipeline;
  html("pipeline",`<p>${m} · ${pipe.system} ${pipe.machine}</p>`+table(["Backend","Median","P95","MiB"],Object.entries(pipe.results).map(([label,v])=>[label.replace("cpp","C++ ×"),f(v[m].totalMs["50"]),f(v[m].totalMs["95"]),v.rssMiB.toFixed(0)]))+
    table(["C++ ×4 stage","Median ms"],["Paths and marking","Network inference","Trading and scoring"].map((k,i)=>[k,f(pipe.results.cpp4[m].stageMedianMs[i])])));
  html("matcher",`Separate price-time book test with two fills per buy: ${(pipe.matcher.messagesPerSecond/1e6).toFixed(2)} million messages/s including replenishment. Buy submission median ${pipe.matcher.submitUs["50"].toFixed(3)} µs, P99 ${pipe.matcher.submitUs["99"].toFixed(3)} µs. Local Python binding only, excluding network latency.`);
  const order=row.test["Delta + vega"];
  html("blocked",table(["Test paths","Count"],[["Incomplete sale at least once",order.partial],["Inventory at close",order.residual]]));
  const saving=1-row.test["Net delta"].cost/row.test.Separate.cost;
  html("finding",`Netting cut mean trading cost by <strong>${pct(saving)}</strong> versus separate orders. ${k} cost ${usd(row.validation[k].cost)} in validation and ${usd(r.cost)} on test paths. ${r.cost>+val("budget")?"<strong>Test cost exceeded the budget.</strong>":""}`);
  html("full",table(["Policy","Validation cost","Validation CVaR","Test cost","Mean loss","Test SD","Test CVaR","Shares traded"],Object.entries(row.test).map(([n,a])=>[n,...[row.validation[n].cost,row.validation[n].risk,a.cost,a.mean,a.sd,a.risk,a.turn].map(f)]),k));
}
function surface(data){
  const t=data.tenors.indexOf(+val("tenor"));
  const xy=(i,j)=>[36+31*i+13*j,187+5*i-12*j-(data.fitted[j][i]-.16)*665];
  let s="";
  for(let j=5;j>=0;j--)for(let i=0;i<10;i++){
    const line=[xy(i,j),xy(i+1,j),xy(i+1,j+1),xy(i,j+1)].join(" ");
    s+=`<polygon points="${line}" fill="var(--nn)" fill-opacity="${.2+3*(data.fitted[j][i]-.16)}" stroke="var(--good)" stroke-width=".8"/>`;
  }
  s+=`<polyline points="${data.strikes.map((_,i)=>xy(i,t)).join(" ")}" fill="none" stroke="var(--ww)" stroke-width="4"/>`;
  for(let i=0;i<=10;i+=2){
    const [x,y]=xy(i,t);
    s+=`<circle cx="${x}" cy="${y}" r="3" fill="var(--ww)"><title>Strike ${data.strikes[i]} · ${pct(data.fitted[t][i])}</title></circle><text x="${x}" y="${y-12}" fill="var(--ink)" text-anchor="middle">${pct(data.fitted[t][i])}</text>`;
  }
  s+='<g fill="currentColor"><text x="22" y="211">K 75</text><text x="296" y="251">K 125</text><text x="365" y="79">120d</text><text x="370" y="212">10d</text></g>';
  html("surface",svg("Fitted SVI surface over strikes and maturities. Orange line marks selected tenor.",s,260));
  html("slice",table(["Strike","Quote","SVI fit"],[1,5,9].map(i=>[data.strikes[i],pct(data.quotes[t][i]),pct(data.fitted[t][i])])));
}
function book(data){
  const trades=data.fills[val("depth")][val("size")],dir=val("side")==="Buy"?1:-1;
  html("queue",table(["Delay","Fill","Full","Cost"],Object.entries(data.passive[val("depth")]).map(([lag,q])=>[lag,pct(q.fill_fraction),pct(q.complete),q.mean_cost.toFixed(3)])));
  const cost=trades.reduce((sum,r)=>sum+r.size*r.offset/100,0);
  html("fills",`<p>VWAP <b>$${(100+dir*cost/+val("size")).toFixed(4)}</b> · Cost <b>${usd(cost)}</b> · ${trades.length} fills</p>`+
    table(["Fill price","Depth used","Shares"],trades.map(row=>[usd(100+dir*row.offset/100),`<div class="bar" style="width:${pct(row.size/+val("depth"))}"></div>`,f(row.size)])));
}
function historical({snapshots}){
  const weekly=snapshots.filter(s=>s.weekly).flatMap(s=>s.slices);
  const columns=["raw","rmse","flex","linear","flat"];
  const headers=["Raw","Restr.","Blend","Linear","Flat"];
  const total=weekly.reduce((n,s)=>n+s.hold,0);
  html("pooled",table(headers,[columns.map(k=>f(Math.sqrt(weekly.reduce((n,s)=>n+s.hold*s[k]**2,0)/total)))]));
  options("b3date",snapshots.map(s=>s.date),"2025-03-31");
  const show=()=>{
    const s=snapshots.find(x=>x.date===val("b3date"));
    if(!s.slices.length){html("b3results","No eligible slice on this date.");return;}
    const counts=s.slices.map(r=>r.days+" sessions · "+r.fit+" fit / "+r.hold+" held out").join("<br>");
    html("b3results",table(["Days",...headers],s.slices.map(x=>[x.days,...columns.map(k=>f(x[k]))]))+
      `<p class="hint">${counts}<br>${s.weekly?"Weekly sample":"Extra audit date excluded from weekly totals"}. Raw → restricted violations · convexity ${s.before.butterfly} → ${s.after.butterfly}, calendar ${s.slices.length>1?s.before.calendar+" → "+s.after.calendar:"unavailable with one expiry"}.</p>`);
  };
  el("b3date").onchange=show;
  show();
}
function start(data){
  const ramps=()=>{
    const e=Number(val("exposure"));
    el("ex-value").textContent=e.toFixed(3);
    html("ramps",table(["Ramp","Adjustment kept"],[["Narrow",pct(Math.min(1,e/0.1))],["Broad",pct(e)]]));
  };
  el("exposure").oninput=ramps;
  ramps();
  options("history-length",[60,100,150,200],60);
  options("cap-level",[50,75,100],50,"%");
  options("history-block",[10,20,40,60],20," sessions");
  options("book-name",Object.keys(data.books),"Calendar");
  fetch("data/b3_svi.json").then(r=>r.json()).then(historical).catch(()=>html("b3results","B3 results unavailable."));
  options("budget",Object.keys(data.cases["Merton-moneyness"]["40"].choices).map(Number).sort((a,b)=>a-b),2," USD");
  options("size",[10,25,50,100,150,200],100);
  options("tenor",data.tenors,45," days");
  html("legs",table(["Option","Strike","Days","Units"],data.legs.map(([side,k,d,q],i)=>[side>0?"Call":"Put",k,d,`<input aria-label="Units for leg ${i+1}" type="number" min="-1000" max="1000" value="${q}">`])));
  const inputs=Array.from(el("legs").querySelectorAll("input"));
  function stress(){
    const book=data.legStress.map(legs=>[0,1,2,3].map(j=>legs.reduce((sum,leg,i)=>sum+leg[j]*Number(inputs[i].value),0)));
    const [value,delta,gamma,vega]=book[7];
    html("greeks",stats([["Delta",f(delta)],["Gamma",f(gamma)],["Vega / 1 pt",f(vega/100)]]));
    html("stress",table(["Spot","−5 pts","Flat","+5 pts"],[85,95,100,105,115].map((s,i)=>[s,...book.slice(3*i,3*i+3).map(v=>f(v[0]-value))])));
  }
  inputs.forEach(input=>input.oninput=()=>{if(!input.validity.valid)input.value=Math.max(-1000,Math.min(1000,Math.round(input.value)));stress();});
  el("reset").onclick=()=>{inputs.forEach((input,i)=>input.value=data.legs[i][3]);stress();};
  stress();
  const rmse=Math.sqrt(data.fitted.flat().reduce((sum,x,i)=>sum+(x-data.quotes.flat()[i])**2,0)/77);
  html("quality",`Raw SVI · 77 synthetic quotes · RMSE ${(rmse*100).toFixed(3)} vol points. Initial grid violations: ${data.checks.calendar} calendar, ${data.checks.vertical} vertical, ${data.checks.butterfly} butterfly. Grid checks cover a finite range.`);
  const bench=Object.entries(data.benchmark.median_ms);
  html("bench",table(["Model","NumPy","Torch","C++ ×1","C++ ×4"],bench.map(([m,b])=>[m,b.numpy,b.torch,b.cpp1,b.cpp4])));
  html("memory",table(["MiB","NumPy","Torch","C++ ×1","C++ ×4"],[["Peak",...Object.values(data.benchmark.rss_mib)]]));
  html("machine",`Recorded on ${data.benchmark.machine}. Maximum absolute difference from NumPy: ${Math.max(...bench.map(([,b])=>Math.max(b.torch_error,b.cpp1_error,b.cpp4_error))).toExponential(2)}.`);
  function refresh(){portfolio(data);surface(data);book(data);}
  el("desk").onchange=refresh;
  refresh();
  el("loading").hidden=true;
  el("desk").hidden=false;
  if(["#history","#budgets"].includes(location.hash))el(location.hash.slice(1)).scrollIntoView();
}
const files=["desk","transfer_books","ablation","effects","scaled","desk_history","pipeline","budget","retrain","retest"];
Promise.all(files.map(key=>fetch("data/"+key+".json").then(r=>r.json())))
  .then(([data,transferStudy,ablation,effects,scaled,history,pipeline,caps,repeat,retest])=>start({...data,transferStudy,ablation,effects,scaled,history,pipeline,caps,repeat,retest}))
  .catch(e=>{el("loading").textContent="Could not load the study. "+e.message;});
