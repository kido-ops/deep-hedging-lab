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
  html("fit-report",`Linear multiplies net delta by ${f(a)} and adds ${b} shares. Linear band allows a deviation of ${w} shares. Smile delta reprices the options after a small stock move. Individual fits ranged from ${usd(fits[0])} to ${usd(fits.at(-1))}, median ${usd((fits[9]+fits[10])/2)}. ${row.training ? "Mean individual CVaR "+usd(row.training.mean)+" (SD "+usd(row.training.sd)+"). Resampling training seeds gives a 95% interval of "+row.training.meanInterval.map(usd).join(" to ")+" for that mean on fixed test paths." : ""}`);
  const m=val("market"), transfer=data.transfer[m];
  html("transfer-intro",`${m} · We kept the original rules and model weights fixed, then changed the positions. All six checks use sticky moneyness and 20,000 fresh paths per book, shared across books.`);
  html("transfer",table(["Book","Linear","Joint net","95% gap"],Object.entries(transfer).map(([name,r])=>[name,f(r.test.Linear.risk),f(r.test["Joint net"].risk),interval(r.ci.Linear)])));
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
  options("b3date",snapshots.map(s=>s.date),snapshots[0].date);
  const show=()=>{
    const s=snapshots.find(x=>x.date===val("b3date"));
    html("b3results",table(["Sessions","Fit","Held out","SVI","Flat"],s.slices.map(x=>[x.days,x.fit,x.hold,f(x.rmse),f(x.flat)])));
  };
  el("b3date").onchange=show;
  show();
}
function start(data){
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
}
fetch("data/desk.json").then(r=>r.json()).then(start).catch(e=>{el("loading").textContent="Could not load the study. "+e.message;});
