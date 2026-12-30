let snapshot;
export async function portfolio(el) {
  if (el.querySelector(".book-card")) return;
  el.innerHTML = '<div class="book-card">Loading portfolio results…</div>';
  const card = el.firstElementChild;
  try {
    snapshot ??= fetch("data/desk.json").then(r => r.json());
    const {cases} = await snapshot;
    card.innerHTML = `
      <label>Market <select><option selected>Merton</option><option>GBM</option><option>Heston</option></select></label>
      <div aria-live="polite"></div>
      <small>USD per portfolio over 10 sessions · 20,000 simulated paths per market · 40 shares per price level · sticky moneyness</small>
      <a class="btn primary" href="desk.html">Open portfolio desk →</a>`;
    const select = card.querySelector("select");
    function update() {
      const market = select.value;
      const results = cases[market + "-moneyness"]["40"].test;
      const names = ["Separate", "Net delta", "Joint net", "Delta + vega"];
      const max = Math.max(...names.map(n => results[n].risk));
      const rows = names.map(name => {
        const {cost, risk} = results[name];
        return `<tr><th scope="row">${name}</th><td>$${cost.toFixed(2)}</td>
          <td>$${risk.toFixed(2)}<i style="width:${100*risk/max}%"></i></td></tr>`;
      }).join("");
      const diff = results["Joint net"].risk - results["Net delta"].risk;
      card.querySelector("div").innerHTML = `
        <table><caption>Average trading cost and average loss in the worst 5% of outcomes, including costs</caption>
        <thead><tr><th>Hedge</th><th>Cost</th><th>Worst 5%</th></tr></thead><tbody>${rows}</tbody></table>
        <p>In ${market}, the network’s severe losses averaged $${Math.abs(diff).toFixed(2)} ${diff > 0 ? "more" : "less"} than net delta’s.</p>`;
    }
    select.onchange = update;
    update();
  } catch {
    snapshot = undefined;
    card.innerHTML = 'Portfolio results unavailable. <a href="desk.html">Open the desk</a>';
  }
}
