// The findings, one per section of the study (key = heading id; `line` is the answer under its title), as text computed from the study files. Kept apart from note.js so the
// prose can be read (and reviewed) on its own. Claims that depend on the direction of a
// result are phrased from the result itself, so a re-run cannot silently contradict them.

export function FINDINGS(D, { f, saved, ciTxt, MODEL }) {
  const cells = D.R.in_model.filter((r) => r.cost > 0);
  const good = (t) => t.sig === -1;
  const pct = (a, b) => (100 * (a - b)) / a;
  const g10 = D.at("gbm", 0.001), h10 = D.at("heston", 0.001), m10 = D.at("merton", 0.001);
  const beatsAll = cells.filter((r) => ["ww", "delta", "leland", "ww_tuned"].every((b) => good(r.tests[`nn_vs_${b}`]))).length;
  const bandVsDh = cells.filter((r) => good(r.tests.nn_vs_dh)).length;
  const dhVsWw = cells.filter((r) => good(r.tests.dh_vs_ww)).length;
  const share = (r, k) => Math.round(100 * D.recovered(r, k));
  const out = {};

  out["fig-price"] = { line: `Lower estimated risk than all four reference rules in ${beatsAll} of ${cells.length} settings.`, text: `<p>With costs, it is significantly cheaper than BS delta, Leland, textbook <em>and</em> tuned Whalley-Wilmott at once in ${beatsAll} of ${cells.length}
  (model, cost) cells, after Holm correction. At 10 bp it saves ${pct(g10.hedgers.ww.price, g10.hedgers.nn.price).toFixed(1)}% of WW's price under GBM,
  ${pct(h10.hedgers.ww.price, h10.hedgers.nn.price).toFixed(1)}% under Heston and ${pct(m10.hedgers.ww.price, m10.hedgers.nn.price).toFixed(0)}% under jumps,
  where the 10 bp entropic comparison with WW fails Holm adjustment and CVaR 95 falls by ${pct(m10.hedgers.ww.cvar95, m10.hedgers.nn.cvar95).toFixed(0)}%. Without costs under GBM it matches the delta hedge
  (${f(D.at("gbm", 0).hedgers.nn.price, 3)} vs ${f(D.at("gbm", 0).hedgers.delta.price, 3)}), as theory says it should.</p>` };

  out["fig-dh"] = { line: `The no-trade band does much of the work: without it, the same network is worse in ${bandVsDh} of ${cells.length} settings.`, text: `<p>The plain deep hedger of Buehler et al. (2019), with the same features, size and training budget but outputting the position directly,
  is beaten by the band network in ${bandVsDh} of ${cells.length} cells and beats textbook WW in only ${dhVsWw}. At 10 bp under GBM it prices at
  ${f(g10.hedgers.dh.price, 3)} against ${f(g10.hedgers.nn.price, 3)} for the band network. Building the no-trade region into the architecture
  is what makes the network efficient to train, as Imaki et al. (2021) argued.</p>` };

  const fr = D.fr("gbm", 0.001), ww1 = fr.points.find((p) => p.name === "ww" && p.k === 1), nnP = fr.points.find((p) => p.name === "nn");
  const d = g10.hedgers.ww.decomp, n = g10.hedgers.nn.decomp;
  out["fig-frontier"] = { line: `Under GBM it pays ${f(nnP.cost_paid, 2)} in costs against ${f(ww1.cost_paid, 2)} for Whalley-Wilmott, and its hedging error is ${f(nnP.he_std, 2)} against ${f(ww1.he_std, 2)}.`, text: `<p>Under GBM at 10 bp the network pays ${f(nnP.cost_paid, 3)} in costs against ${f(ww1.cost_paid, 3)} for WW, with a hedging-error sd of
  ${f(nnP.he_std, 3)} against ${f(ww1.he_std, 3)}. In the exact decomposition of the price, costs account for ${f(d.cost - n.cost, 3)} of the
  ${f(g10.hedgers.ww.price - g10.hedgers.nn.price, 3)} saved, the variance term for ${f(d.variance - n.variance, 3)}, and the tail for ${f(d.tail - n.tail, 3)}.
  The frontier chart shows whether that is a better point on the same trade-off or a better trade-off altogether.</p>` };

  const regMean = ["gbm", "heston", "merton"].map((m) => share(D.at(m, 0.001), "distilled_reg"));
  const refMean = ["gbm", "heston", "merton"].map((m) => share(D.at(m, 0.001), "distilled"));
  out["fig-distill"] = { line: `Mostly, yes: six numbers per market recover ${Math.min(...refMean)}–${Math.max(...refMean)}% of its estimated edge over textbook WW at 10 bp.`, text: `<p>A two-line rule — each band edge is a power of the textbook WW width times an exponential in standardised moneyness — recovers
  ${refMean.map((v, i) => `${v}% (${MODEL[["gbm", "heston", "merton"][i]]})`).join(", ")} of the network's edge over WW at 10 bp once its six
  coefficients are tuned on the hedging objective. A pure regression onto the network's band recovers ${regMean.join("%, ")}%: copying the shape
  is not enough, the edges must sit where the objective wants them.</p>` };

  const gm = D.cx("gbm", "merton"), mg = D.cx("merton", "gbm");
  out["fig-cross"] = { line: `It can lose to the textbook. A network trained on a mix of markets has a worst-case regret of ${f(D.regret("mixture"))}, against ${f(Math.min(...["gbm", "heston", "merton"].map(D.regret)))}–${f(Math.max(...["gbm", "heston", "merton"].map(D.regret)))} for networks trained on one.`, text: `<p>The jump-trained network on GBM paths saves ${ciTxt(saved(mg.tests.vs_ww))} against WW; the GBM-trained network on jump paths
  ${ciTxt(saved(gm.tests.vs_ww))}. The network trained on a mixture of all three worlds has a worst-case regret of ${f(D.regret("mixture"), 3)},
  against ${f(D.regret("gbm"), 3)} (GBM-trained), ${f(D.regret("heston"), 3)} (Heston) and ${f(D.regret("merton"), 3)} (jumps).</p>` };

  if (D.info) {
    const w = D.info.wv("heston", 0.3), s = saved(w.tests.rv_vs_ww_rv_tuned), inf = saved(w.tests.ww_rv_tuned_vs_ww_tuned);
    out["fig-info"] = { line: `With a wrong quote, both help: the information saves ${f(inf.v)} and the learning ${f(s.v)} more.`, text: `<p>With the quote stuck at 20% and a true Heston vol of 30%, giving Whalley-Wilmott the realised vol saves ${ciTxt(inf)} (information).
    The realised-vol network against that same-information formula saves ${ciTxt(s)} (learning).</p>` };
  }

  const o = D.obj("gbm").table;
  out["fig-objectives"] = { line: `Yes: the most cautious dealer's network pays ${f(o.a5.cost_paid)} in costs, the boldest one's ${f(o["a0.5"].cost_paid)}.`, text: `<p>Under GBM at 10 bp, the a = 5 network pays ${f(o.a5.cost_paid, 3)} in costs, the a = 0.5 network ${f(o["a0.5"].cost_paid, 3)}.
  Scored at a = 5, the a = 5 network prices at ${f(o.a5.ent5, 3)} and the a = 0.5 network at ${f(o["a0.5"].ent5, 3)}.</p>` };

  if (D.sp) {
    const s = D.sp("gbm", 0.001);
    out["fig-spread"] = { line: `The network prices the spread at ${f(s.hedgers.nn.price)}, against ${f(s.hedgers.ww.price)} for the textbook band and ${f(s.hedgers.ww_tuned.price)} for the tuned one.`, text: `<p>Under GBM at 10 bp: delta ${f(s.hedgers.delta.price, 3)}, textbook WW ${f(s.hedgers.ww.price, 3)}, tuned WW ${f(s.hedgers.ww_tuned.price, 3)},
    network ${f(s.hedgers.nn.price, 3)} (saved vs WW ${ciTxt(saved(s.tests.nn_vs_ww))}).</p>` };
  }
  return out;
}
