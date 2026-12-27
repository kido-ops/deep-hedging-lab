"""Print the study's headline tables as Markdown (used for the README and results/results.md).

Network numbers are means over the three training seeds; brackets are paired bootstrap
95% CIs; a star marks a difference that survives Holm correction within its table.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text())
ext_path = ROOT / "results" / "extensions.json"
E = json.loads(ext_path.read_text()) if ext_path.exists() else None
real_path = ROOT / "results" / "realdata.json"
RD = json.loads(real_path.read_text()) if real_path.exists() else None
wf_path = ROOT / "results" / "walkforward.json"
WF = json.loads(wf_path.read_text()) if wf_path.exists() else None
NAME = {"gbm": "GBM", "merton": "Merton", "heston": "Heston", "mixture": "Mixture"}
MODELS = ["gbm", "heston", "merton"]


def saved(t, n=3):
    """A test is 'a minus b' in price; report b - a (positive: a is cheaper), star if Holm-significant."""
    v, lo, hi = -t["d"][0], -t["d"][2], -t["d"][1]
    return f"{v:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]{'*' if t['sig'] else ''}"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|---|" + "---:|" * (len(header) - 1))
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")
    print()


HEDGERS = ["delta", "leland", "ww", "ww_tuned", "dh", "nn", "nn_mix", "distilled"]
print("### In-model: finite-sample entropic score (lower is better), vol 20%\n")
rows = []
for r in R["in_model"]:
    h = r["hedgers"]
    best = min(HEDGERS, key=lambda k: h[k]["price"])
    p = {k: (f"**{h[k]['price']:.3f}**" if k == best else f"{h[k]['price']:.3f}") for k in HEDGERS}
    rows.append([NAME[r["model"]], round(r["cost"] * 1e4), *[p[k] for k in HEDGERS[:3]], f"{p['ww_tuned']} (×{r['ww_scale']})",
                 *[p[k] for k in HEDGERS[4:]], saved(r["tests"]["nn_vs_ww"]), saved(r["tests"]["nn_vs_ww_tuned"]), saved(r["tests"]["nn_vs_dh"])])
table(["Model", "Cost (bp)", "BS delta", "Leland", "WW", "WW tuned", "Deep hedger", "Band net", "Band net, mixture", "Two-line rule",
       "Net saved vs WW", "vs tuned WW", "vs deep hedger"], rows)

print("### Decomposition of the saving vs WW at 10 bp (WW part minus network part)\n")
rows = []
for m in MODELS:
    r = next(x for x in R["in_model"] if x["model"] == m and x["cost"] == 0.001)
    w, n = r["hedgers"]["ww"]["decomp"], r["hedgers"]["nn"]["decomp"]
    rows.append([NAME[m], *[f"{w[k] - n[k]:+.3f}" for k in ("cost", "hedge", "variance", "tail")], f"{r['hedgers']['ww']['price'] - r['hedgers']['nn']['price']:+.3f}"])
table(["Model", "Costs", "Hedging loss", "Variance", "Tail", "Total"], rows)

print("### Distilled rule: share of the network's edge over WW recovered\n")
rows = []
for m in MODELS:
    d = R["distilled"][m]
    cells = []
    for c in (0.001, 0.003):
        h = next(x for x in R["in_model"] if x["model"] == m and x["cost"] == c)["hedgers"]
        for k in ("distilled_reg", "distilled", "distilled_common"):
            cells.append(f"{100 * (h['ww']['price'] - h[k]['price']) / (h['ww']['price'] - h['nn']['price']):.0f}%")
    rows.append([NAME[m], f"{d['regression']['r2_up']:.2f} / {d['regression']['r2_lo']:.2f}", *cells])
table(["Model", "Regression R² (upper / lower)", "10 bp regression", "10 bp refined", "10 bp one rule for all",
       "30 bp regression", "30 bp refined", "30 bp one rule for all"], rows)

print("### Heston with the variance observed: Kallsen-Muhle-Karbe band\n")
rows = []
for r in R["in_model"]:
    if r["model"] == "heston" and "kmk" in r["hedgers"]:
        h = r["hedgers"]
        rows.append([round(r["cost"] * 1e4), *[f"{h[k]['price']:.3f}" for k in ("ww", "ww_tuned", "kmk", "nn")],
                     saved(r["tests"]["kmk_vs_ww"]), saved(r["tests"]["nn_vs_kmk"])])
table(["Cost (bp)", "WW", "WW tuned", "KMK", "Band net", "KMK saved vs WW", "Net saved vs KMK"], rows)

if R.get("grid", {}).get("cells"):
    G = R["grid"]
    print("### Sensitivity: network's saving vs WW, % of WW's price (cost × true vol)\n")
    for m in MODELS:
        cells = [c for c in G["cells"] if c["model"] == m]
        rows = [[f"{round(c * 1e4)} bp", *[f"{x['saving_pct']:+.1f}{'*' if x['test']['sig'] else ''}"
                 for v in G["vols"] for x in cells if x["cost"] == c and x["vol"] == v]] for c in G["costs"]]
        print(f"{NAME[m]}:\n")
        table(["Cost", *[f"{round(v * 100)}%" for v in G["vols"]]], rows)

if R.get("horizons"):
    print("### Horizons (10 bp): each contract with networks trained for it\n")
    LBL = {"30d": "30 days, daily", "60d": "60 days, daily", "30d2x": "30 days, twice a day"}
    rows = []
    for r in R["horizons"]:
        h = r["hedgers"]
        rows.append([NAME[r["model"]], LBL[r["horizon"]], *[f"{h[k]['price']:.3f}" for k in ("delta", "leland", "ww", "ww_tuned", "nn")],
                     saved(r["tests"]["nn_vs_ww"]), saved(r["tests"]["nn_vs_ww_tuned"])])
    table(["Model", "Contract", "Delta", "Leland", "WW", "WW tuned", "Band net", "Net saved vs WW", "vs tuned WW"], rows)

cx = {(c["train"], c["eval"]): c for c in R["cross"]}
print(f"### Cross-model misspecification ({round(R['config']['cross_cost'] * 1e4)} bp): price saved vs WW, worst-case regret\n")
rows = []
for t in ["gbm", "heston", "merton", "mixture"]:
    regret = max(cx[(t, e)]["nn"]["price"] - cx[(t, e)]["oracle_price"] for e in MODELS)
    rows.append([NAME[t], *[saved(cx[(t, e)]["tests"]["vs_ww"]) for e in MODELS], f"{regret:.3f}"])
table(["trained \\ tested", *[NAME[m] for m in MODELS], "Worst regret"], rows)

print("### Objectives (10 bp): every network scored under every criterion\n")
COLS = [("ent0.5", "a=0.5"), ("entropic", "a=1"), ("ent2", "a=2"), ("ent5", "a=5"), ("cvar95", "CVaR 95")]
ROWS = [("a0.5", "Net a=0.5"), ("base", "Net a=1"), ("a2", "Net a=2"), ("a5", "Net a=5"), ("cvar", "Net CVaR"),
        ("ww_a0.5", "WW a=0.5"), ("ww_a1.0", "WW a=1"), ("ww_a2.0", "WW a=2"), ("ww_a5.0", "WW a=5"), ("delta", "BS delta")]
for o in R["objectives"]:
    T = o["table"]
    rows = []
    for k, l in ROWS:
        cells = []
        for st, _ in COLS:
            best = min(T[kk][st] for kk, _ in ROWS)
            cells.append(f"**{T[k][st]:.3f}**" if T[k][st] == best else f"{T[k][st]:.3f}")
        rows.append([l, *cells, f"{T[k]['cost_paid']:.3f}"])
    print(f"{NAME[o['model']]}:\n")
    table(["Hedger", *[c for _, c in COLS], "Cost paid"], rows)

if E:
    print("### Information: quote stuck at 20%, true vol 30% (10 bp)\n")
    K = ["delta", "delta_rv", "ww_tuned", "ww_rv_tuned", "nn", "robust", "rv"]
    rows = []
    for m in MODELS:
        r = next(x for x in E["information"]["wrong_vol"] if x["model"] == m and x["true_vol"] == 0.3)
        rows.append([NAME[m], *[f"{r['hedgers'][k]['price']:.3f}" for k in K], f"{r['hedgers']['informed']['price']:.3f}",
                     saved(r["tests"]["ww_rv_tuned_vs_ww_tuned"]), saved(r["tests"]["rv_vs_ww_rv_tuned"])])
    table(["Model", "Delta", "Delta +RV", "WW tuned", "WW +RV tuned", "Net", "Net robust", "Net +RV", "Net told true vol",
           "Information (WW+RV vs WW)", "Learning (Net+RV vs WW+RV)"], rows)

    print("### Call spread 100/105: finite-sample entropic score\n")
    rows = []
    for r in E["spread"]:
        h = r["hedgers"]
        rows.append([NAME[r["model"]], round(r["cost"] * 1e4), *[f"{h[k]['price']:.3f}" for k in ("delta", "ww", "ww_tuned", "nn")],
                     saved(r["tests"]["nn_vs_ww"]), saved(r["tests"]["nn_vs_ww_tuned"])])
    table(["Model", "Cost (bp)", "Delta", "WW", "WW tuned", "Band net", "Net saved vs WW", "vs tuned WW"], rows)

if RD and RD.get("rows"):
    M = RD["meta"]
    print(f"### Real US stock market, {M['first_window']} to {M['last_window']} ({M['n_windows']} overlapping 30-day windows)\n")
    K = ["delta", "ww", "ww_tuned", "nn_mixture", "rv_mixture", "distilled_common"]
    for stat, key, title in (("price", "tests", "Entropic price"), ("cvar95", "tests_cvar95", "CVaR 95")):
        table([title, "Cost (bp)", "Windows", "Delta", "WW", "WW tuned", "Net mixture", "Net +RV mixture", "One rule", "Mixture net saved vs tuned WW"],
              [[r["sample"], round(r["cost"] * 1e4), r["n"], *[f"{r['hedgers'][k][stat]:.3f}" for k in K], saved(r[key]["nn_mixture_vs_ww_tuned"])] for r in RD["rows"]])
    print(RD["note"] + ".\n")

AP = ROOT / "results" / "advanced.json"
A = json.loads(AP.read_text()) if AP.exists() else None
if A:
    p = lambda h, k: f"{h[k]['price']:.3f}" if k in h else "–"  # noqa: E731
    pc = lambda x: "–" if x is None else f"{100 * x:.0f}%"  # noqa: E731
    print("## Harder questions\n")
    print("### 1. Against the grid benchmark (GBM, dynamic programming)\n")
    table(["Cost (bp)", "WW", "WW tuned", "Two-line rule", "Net (3 seeds)", "Net (10 seeds)", "Optimum (MC)", "Optimum (grid)", "Net's share of possible gain", "WW tuned's share"],
          [[round(r["cost"] * 1e4), *[p(r["hedgers"], k) for k in ("ww", "ww_tuned", "distilled", "nn", "nn_10", "optimal")], f"{r['grid_price']:.3f}",
            pc(r["capture"].get("nn")), pc(r["capture"].get("ww_tuned"))] for r in A["optimum"]["rows"]])
    print("### 2. Rough Bergomi (no network trained on it)\n")
    table(["Cost (bp)", "WW", "WW tuned (GBM)", "WW tuned on rough (oracle)", "Net GBM", "Net Heston", "Net mixture", "Net adversarial", "Mixture saved vs WW", "vs oracle WW"],
          [[round(r["cost"] * 1e4), *[p(r["hedgers"], k) for k in ("ww", "ww_tuned", "ww_oracle", "nn_gbm", "nn_heston", "nn_mixture", "adv")],
            saved(r["tests"]["nn_mixture_vs_ww"]), saved(r["tests"]["nn_mixture_vs_ww_oracle"])] for r in A["rough"]])
    print("### 3. Near-digital\n")
    table(["Model", "Cost (bp)", "Delta", "WW", "WW tuned", "Net", "Net saved vs tuned WW"],
          [[NAME[r["model"]], round(r["cost"] * 1e4), *[p(r["hedgers"], k) for k in ("delta", "ww", "ww_tuned", "nn")],
            saved(r["tests"]["nn_vs_ww_tuned"]) if "nn_vs_ww_tuned" in r["tests"] else "–"] for r in A["digital"]])
    print("### 4. Fixed cost + quadratic impact\n")
    table(["Model", "Cost (bp)", "WW tuned", "Double band (tuned)", "Net (prop. costs)", "Net (these costs)", "Two-band net", "Two-band saved vs double band"],
          [[NAME[r["model"]], round(r["cost"] * 1e4), *[p(r["hedgers"], k) for k in ("ww_tuned", "double", "nn", "fx", "fx2")],
            saved(r["tests"]["fx2_vs_double"]) if "fx2_vs_double" in r["tests"] else "–"] for r in A["fixed_costs"]])
    print("### 5. Heston with a variance swap\n")
    table(["Cost (bp)", "KMK", "Net (stock only)", "Delta-vega", "Delta-vega tuned", "Two-instrument net", "Net saved vs tuned delta-vega"],
          [[round(r["cost"] * 1e4), *[p(r["hedgers"], k) for k in ("kmk", "nn", "dv", "dv_tuned", "vs")],
            saved(r["tests"]["vs_vs_dv_tuned"]) if "vs_vs_dv_tuned" in r["tests"] else "–"] for r in A["two_instruments"]])
    print("### 6. Adversarial vs mixture training: regret at 10 bp\n")
    W = A["adversarial"]["worst_regret"]
    table(["Hedger", "Worst regret", "Mean regret"], [[k, f"{v['worst']:.3f}", f"{v['mean']:.3f}"] for k, v in W.items()])
    print("### 7. Seeds\n")
    table(["Trained", "Tested", "Seeds", "WW", "Mean (3)", "Mean (all)", "Seed sd", "Range", "Single seeds sig. cheaper than WW"],
          [[NAME[r["trained"]], NAME[r["model"]], r["n_seeds"], f"{r['ww']:.3f}", f"{r['mean3']['price']:.3f}" if r["mean3"] else "–",
            f"{r['mean_all']['price']:.3f}", f"{r['seed_sd']:.4f}" if r["seed_sd"] is not None else "–",
            f"{r['seed_range'][0]:.3f}–{r['seed_range'][1]:.3f}", pc(r["share_beating_ww"])] for r in A["seeds"]])
    if A.get("ensemble"):
        print("### 8. Ten seeds as one policy (average band edges)\n")
        table(["Trained", "Tested", "Cost (bp)", "WW", "Mean single", "Best single", "Ensemble of 3", "Ensemble of all", "Ensemble saved vs mean single", "Optimum", "Share of gain: single → ensemble"],
              [[NAME[r["trained"]], NAME[r["model"]], round(r["cost"] * 1e4), f"{r['ww']:.4f}", f"{r['mean_single']:.4f}", f"{r['best_single']:.4f}",
                f"{r['ens3']['price']:.4f}", f"{r['ens']['price']:.4f}", saved(r["tests"]["ens_vs_mean_single"], 4),
                f"{r['optimal']:.4f}" if r.get("optimal") else "–",
                f"{pc(r['capture']['mean_single'])} → {pc(r['capture']['ens'])}" if r.get("capture") else "–"] for r in A["ensemble"]])
    if A.get("memory"):
        print("### 9. Memory under rough volatility (networks trained on rough Bergomi)\n")
        table(["Cost (bp)", "WW", "WW tuned on rough", "Net mixture", "Band (rough)", "Band +RV (rough)", "GRU band (rough)", "GRU saved vs band", "GRU saved vs +RV"],
              [[round(r["cost"] * 1e4), *[p(r["hedgers"], k) for k in ("ww", "ww_oracle", "nn_mixture", "nn_rough", "rv_rough", "gru_rough")],
                saved(r["tests"]["gru_rough_vs_nn_rough"]) if "gru_rough_vs_nn_rough" in r["tests"] else "–",
                saved(r["tests"]["gru_rough_vs_rv_rough"]) if "gru_rough_vs_rv_rough" in r["tests"] else "–"] for r in A["memory"]])
    if A.get("symbolic") and A["symbolic"].get("rows"):
        S = A["symbolic"]
        print("### 10. Symbolic regression of the band\n")
        table(["Market", "Edge", "Discovered formula", "R²", "Two-line R²"],
              [[NAME[m], e, f"`{F['formula_' + e]}`", f"{F['r2_' + e]:.2f}", f"{S['two_line_r2'].get(m, {}).get('r2_' + e, float('nan')):.2f}"]
               for m, F in S["formulas"].items() for e in ("up", "lo")])
        table(["Market", "Cost (bp)", "WW", "Two-line (fit)", "Two-line (tuned)", "Discovered (fit)", "Discovered (tuned)", "Network", "Edge kept: two-line → discovered", "Discovered saved vs two-line"],
              [[NAME[r["model"]], round(r["cost"] * 1e4), *[p(r["hedgers"], k) for k in ("ww", "distilled_reg", "distilled", "symbolic_fit", "symbolic", "nn")],
                f"{pc(r['recovered']['distilled'])} → {pc(r['recovered']['symbolic'])}", saved(r["tests"]["symbolic_vs_distilled"])] for r in S["rows"]])
    if A.get("heston_optimum") and A["heston_optimum"].get("rows"):
        print("### 11. Finite-grid benchmark under Heston (variance observed)\n")
        table(["Cost (bp)", "WW", "WW tuned", "KMK (sees v)", "Net", "Net seeing v", "Optimum (MC)", "Optimum (grid)", "Share of gain: net / net seeing v / KMK"],
              [[round(r["cost"] * 1e4), *[p(r["hedgers"], k) for k in ("ww", "ww_tuned", "kmk", "nn", "nn_sv", "optimal")], f"{r['grid_price']:.3f}",
                f"{pc(r['capture'].get('nn'))} / {pc(r['capture'].get('nn_sv'))} / {pc(r['capture'].get('kmk'))}"] for r in A["heston_optimum"]["rows"]])
    if A.get("path"):
        print("### 12. Path-dependent claims (GBM, vol 20%)\n")
        table(["Contract", "Cost (bp)", "Delta", "WW", "WW tuned", "Net, no state", "GRU, no state", "Net told the state", "Told, pinned to delta", "GRU saved vs no state", "Told saved vs no state", "GRU saved vs told"],
              [[r["product"], round(r["cost"] * 1e4), *[p(r["hedgers"], k) for k in ("delta", "ww", "ww_tuned", "markov", "gru", "state", "told")],
                saved(r["tests"]["gru_vs_markov"]) if "gru_vs_markov" in r["tests"] else "–", saved(r["tests"]["state_vs_markov"]) if "state_vs_markov" in r["tests"] else "–", saved(r["tests"]["gru_vs_state"]) if "gru_vs_state" in r["tests"] else "–"] for r in A["path"]])
    if A.get("budget"):
        print("### 13. Training budget (rough Bergomi)\n")
        table(["Cost (bp)", "Steps", "Band", "Band + RV", "GRU", "GRU saved vs band", "GRU saved vs band + RV"],
              [[round(b["cost"] * 1e4), x["steps"], *[(f"{x['hedgers'][k]['price']:.3f}" if x["hedgers"].get(k) else "–") for k in ("base", "rv", "gru")],
                saved(x["tests"]["gru_vs_base"]) if "gru_vs_base" in x["tests"] else "–", saved(x["tests"]["gru_vs_rv"]) if "gru_vs_rv" in x["tests"] else "–"]
               for b in A["budget"] for x in b["rows"]])

if WF:
    LABEL = {"us": "US stocks", "brl": "Dollar/real", "brl_carry": "Dollar/real, 6% a year carry removed"}
    print("## Real markets, walk-forward (% of the option premium)\n")
    print("Networks trained on simulations and then on real US returns from before each test period, against the best classical hedger chosen on the same past.\n")
    pct = lambda t: "{:.1f} [{:.1f}, {:.1f}]".format(-100 * t["d"][0], -100 * t["d"][2], -100 * t["d"][1]) + ("*" if t["sig"] else "")  # noqa: E731
    table(["Market", "Sample", "Cost (bp)", "Windows", "BS delta", "Classical choice", "Net, simulated only", "Net + real past", "Saved (price)", "Saved (CVaR 95)"],
          [[LABEL[r["market"]], r["sample"] if r["sample"] == "all" else "–".join((WF["folds"][r["sample"]][0], str(int(WF["folds"][r["sample"]][1]) - 1))).replace("–9998", " on"),
            round(r["cost"] * 1e4), r["n"], *[f"{100 * r['hedgers'][k]['price']:.1f}" for k in ("delta", "classical", "wide", "hist")],
            pct(r["tests"]["hist_vs_classical"]), pct(r["tests_cvar95"]["hist_vs_classical"])] for r in WF["rows"]])
