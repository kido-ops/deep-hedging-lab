# Deep Hedging Lab

[Interactive lab](https://deep-hedging-lab.vercel.app) · [Six-chapter overview](https://deep-hedging-lab.vercel.app/tour.html?quick=1) · [Full tour](https://deep-hedging-lab.vercel.app/tour.html) · [Reproduce](#reproduce)

**When is a neural hedge worth the trading cost?** We compare average losses in each strategy’s worst 5% of outcomes (CVaR 95%).

- **One option.** On 100,000 fresh Merton paths, 20 networks cut tail loss by **0.66%** versus the registered fixed-band benchmark. An adaptive rule erased the clear lead. [Study](RESEARCH.md)
- **Portfolios.** At half the usual trading budget, the network beat scaled delta in **29/36** cases. Against scaled delta with an optional no-trade band, it won **5/36**. The classical rule cut both risk and cost in seven cases. [Budget tests](DESK.md#shared-cost-limits)
- **Brazilian options.** On 322 spreads the network cut estimated tail loss by **R$3.24** versus delta. The interval includes zero. [Replay](https://deep-hedging-lab.vercel.app/desk.html#history)

## Can a hedge make losses worse?

[Portfolio desk](https://deep-hedging-lab.vercel.app/desk.html) · [Guided example](https://deep-hedging-lab.vercel.app/tour.html#portfolio) · [Experiments and code](DESK.md)

**Yes.** A network ensemble trained on one four-leg portfolio increased tail losses on both calendar spreads and butterflies in all three simulated markets. The table shows average losses in the worst 5% over ten sessions, in USD. Each cell compares no hedge → original ensemble.

| Held-out book | GBM | Merton | Heston |
|---|---:|---:|---:|
| Calendar | 56.26 → 63.90 | 69.68 → 93.43 | 56.61 → 66.68 |
| Butterfly | 20.89 → 22.19 | 23.88 → 35.57 | 19.73 → 28.93 |

**Near zero exposure**, neural corrections and linear offsets now shrink continuously. The generalist trains on varied books and tapers earlier. It reduced CVaR versus no hedge in 18/18 standard comparisons. Its performance against net delta depends on the market.

| Market | Standard · lower CVaR | Lower cost | Reversed · lower CVaR | Lower cost |
|---|---:|---:|---:|---:|
| GBM | 1/6 | 6/6 | 4/6 | 5/6 |
| Merton | 6/6 | 6/6 | 4/6 | 5/6 |
| Heston | 5/6 | 6/6 | 4/6 | 6/6 |

Against delta, the generalist reduced both CVaR and mean trading cost in 12/18 standard and 10/18 reversed comparisons. Reversal flips every option position and uses different test paths. These exploratory comparisons share paths within each market. In a separate [80-fit controlled experiment](DESK.md#matched-training-study), varied training reduced tail loss in 15/18 comparisons at both exposure settings. Median reductions were 16.86% and 12.88%. The worst case increased loss by 11.33%.

**What if each book gets its own calibration?** On separate simulations, a single multiplier chosen on validation paths beat the frozen generalist on CVaR in **23/36** comparisons. The network had lower mean trading costs in **30/36**. Only the multiplier was tuned per market, book and direction. [Results and paired intervals](DESK.md#per-book-delta)

**Can a simple rule save money by trading less often?** On the same test paths, allowing a no-trade band changed the ranking. Each policy chooses its size under a common validation cost limit. The band search also tunes width. Costs can exceed the limit on new paths.

| Cost limit relative to ordinary delta | Network wins vs scaled delta | Network wins vs scaled delta with optional band |
|---|---:|---:|
| 50% | 29/36 | 5/36 |
| 75% | 30/36 | 22/36 |
| 100% | 22/36 | 19/36 |

At 50%, 27 paired intervals favored the classical rule, four favored the network and five included zero. These are exploratory pointwise comparisons on shared paths. [Selection and intervals](DESK.md#shared-cost-limits)

**Who reduced both risk and trading cost?** Each row compares the classical rule with the network on 36 cases. A trade-off means the policy with lower CVaR spent more. Width zero follows scaled delta.

| Limit | Positive / zero widths | Rule lower on both | Network lower on both | Trade-off |
|---|---:|---:|---:|---:|
| 50% | 27 / 9 | 7 | 4 | 25 |
| 75% | 25 / 11 | 4 | 11 | 21 |
| 100% | 9 / 27 | 1 | 14 | 21 |

At 50%, 26 of the rule’s 31 CVaR wins used a positive width. The other five used zero. We froze every choice and replayed all 108 comparisons on 60,000 new simulated paths. The network again won 46 cases overall. At 50% the rule cut both risk and cost in eight retests. [Explore both samples](https://deep-hedging-lab.vercel.app/desk.html#budgets) · [Retest design and results](DESK.md#frozen-policy-retest)

**Why 108 comparisons but 104 distinct configurations?** For four standard Merton books, raising the budget from 75% to 100% left both the optional-band rule and the network settings unchanged. We keep both rows in the per-budget tables. Counting each configuration once reduces the network’s CVaR wins from **46/108 (42.59%) to 42/104 (40.38%)** in both samples. The rule keeps 62 wins and the same ten cases change winner on retest.

Across the 104 configurations, the network cut both risk and cost in 27 cases versus 12 for the rule. On retest those counts were 29 and 14. Cases within a market share paths. [Four repeated settings](DESK.md#repeated-settings-across-budgets) · [Sensitivity check](DESK.md#counting-each-configuration-once)

**Two patterns across the three budgets** ([breakdown](DESK.md#what-changed-in-the-retest))

- In all **61 cases with a positive width**, the calibrated band used a larger delta multiplier than the same rule fitted without a band. At the tightest budget the median multiplier rose from 0.50 to 1.00 in those 27 cases. The multiplier sets the target. Actual holdings can differ.
- **All 10 CVaR winner changes** came from the 13 comparisons whose original paired 95% interval included zero. The other 95 comparisons kept their winner. This describes one retest with frozen settings.

**How stable is the ranking?** Against ordinary delta, six independent ensembles of 20 networks consistently won 12 standard cases and consistently lost five. Only the Heston calendar changed winner. [Uncertainty across fits](DESK.md#repeated-training)

## Historical transfer to BOVA11 call spreads

The frozen generalist scored R$286.98 versus R$290.22 for delta and R$423.49 without a hedge on 322 overlapping spreads. The estimated reduction versus delta was **R$3.24 per spread**, with a 95% interval of **−R$2.83 to +R$8.86** using 20-session blocks. Only 17 losses form each tail. All four block lengths leave the direction uncertain. This exploratory replay uses prior-session signals and closing quotes, with 37 delayed option exits. [Assumptions](DESK.md#historical-call-spread-replay) · [Interactive replay](https://deep-hedging-lab.vercel.app/desk.html#history)

Each network now observes the shared ETF holding after fills. Rounding both hedges gives a R$3.48 gap. Dropping delayed exits gives R$2.84. Omitting one expiry at a time gives R$1.22–4.21. Both tails share 16 of 17 trades. On the 257 later entries with enough closed trades for calibration, differences against ordinary delta, scaled delta, a band and their combination all include zero at 20-session blocks.

Varying the minimum history from 60 to 200 closed spreads changes the evaluation dates. We also fixed the same 113 later entries and varied the calibration window. Rankings moved, with every 95% gap interval spanning zero. Across three ways of counting the worst 5%, the full-sample delta gap ranged from R$3.08 to R$3.24. [History and rounding checks](DESK.md#calibration-history)

## Does the volatility assumption matter?

On the original book, the linear benchmark scales net delta and tapers its offset near zero exposure. Below, positive numbers favor the original ensemble. Each gap is linear minus ensemble CVaR in USD with a paired 95% interval. Depth is 40 shares per level.

| Market | Smile follows moneyness | Smile stays at strike |
|---|---:|---:|
| GBM | −31.32 [−32.46, −30.18] | −20.68 [−21.72, −19.71] |
| Merton | +0.07 [−1.68, +1.82] | −4.96 [−7.12, −2.76] |
| Heston | +0.80 [+0.11, +1.42] | −0.64 [−1.69, +0.45] |

The Heston advantage disappears when the smile stays at strike. The desk compares 19 policies across 18 settings, using 5,000 validation and 20,000 test paths per market. Costs and fills are simulated. Intervals condition on fitted policies and are unadjusted for multiple comparisons. [Data](site/data/desk.json) · [Transfer results](site/data/transfer_books.json)

## Brazilian volatility curves

On 105 weekly BOVA11 dates in 2024–25, 93 had eligible curves. Independent SVI fits failed convexity checks on 54 of 117 curves and calendar checks on 22 of 24 adjacent pairs. The constrained fit passed both checks at a cost. Its error on 476 reserved strikes was **4.17 volatility points** with weighted isotonic regression, versus 3.86 for a more flexible blend, 2.51 for raw SVI, 2.67 for linear interpolation and 4.83 for flat volatility. The blend passes finite grid checks only. This separate check measures same-day interpolation. The desk still uses synthetic quotes. [Calibration](DESK.md#empirical-volatility-check)

## How the portfolio desk works

```mermaid
flowchart LR
  A["C++17 · simulated paths"] --> B["Portfolio prices and Greeks"]
  B --> C["PyTorch and classical hedges"]
  C --> D["Order fills and costs"]
  D --> E["CVaR and paired intervals"]
  E --> F["JSON → interactive desk"]
  G["B3 quotes + Selic"] --> H["Separate SVI check"]
  H --> F
  G --> I["Frozen generalist vs delta"]
  I --> F
```

## Reproduce

Python 3.12, C++17 and Node.js. From the project root on macOS or Linux:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python scripts/build_desk.py
.venv/bin/python -m pytest -q
.venv/bin/python scripts/serve.py
```

Open [localhost:5217](http://localhost:5217). The static site reads committed snapshots. C++ handles path simulation, pricing and order matching. Python and PyTorch run the research pipelines. The [end-to-end benchmark](DESK.md#end-to-end-cpu-benchmark) found no consistent batch speedup from C++ across markets. Network inference took most of the time.

- [Full research report, results, limitations and references](RESEARCH.md)
- [Original study and reproduction commands](RESEARCH.md#reproduce)
- [Registered protocol](PROTOCOL.md) · [CVaR, FX and B3 replay](FOLLOWUP.md)
- [Portfolio methods, seed design and calibration](DESK.md) · [Native kernels](native/desk.cpp)

MIT · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
