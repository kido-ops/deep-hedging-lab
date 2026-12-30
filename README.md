# Deep Hedging Lab

[Interactive lab](https://deep-hedging-lab.vercel.app) · [Six-chapter overview](https://deep-hedging-lab.vercel.app/tour.html?quick=1) · [Full tour](https://deep-hedging-lab.vercel.app/tour.html) · [Reproduce](#reproduce)

**When does a neural hedge beat a simpler rule after trading costs?** We sold a call in simulation and measured average loss in each strategy’s worst 5% of outcomes (CVaR 95%).

- **Registered test.** On 100,000 new Merton paths, 20 networks trading together reduced tail loss by **0.66%** against a fixed-width jump hedge selected from 18 candidates.
- **Stronger benchmark.** Neither group of 20 clearly beat an adaptive rule that knows the jump law. A separate Merton specialist beat it in a later exploratory test.
- **Brazilian options.** With tighter prior quotes, all three classical rules had lower estimated tail loss at the five-session target. At expiry the differences remained uncertain. [Liquidity analysis](#b3-liquidity)

### Portfolio desk · exploratory extension

[Open the desk](https://deep-hedging-lab.vercel.app/desk.html) · [Guided example](https://deep-hedging-lab.vercel.app/tour.html#portfolio) · [Methods and build instructions](DESK.md) · [Data and fitted weights](site/data/desk.json) · [C++ kernels](native/desk.cpp)

**A two-parameter rule closes most of the gap in Merton.** The rule scales the net stock hedge and adds a fixed position. We compared 19 policies in 18 settings, including a positive-width band around this rule and a delta that reprices the volatility smile. The ensemble averages positions from 20 fits before trading.

| Simulated market | Net delta | Linear | Ensemble | Linear minus ensemble [95% interval] |
|---|---:|---:|---:|---:|
| GBM | 50.01 | 49.40 | 80.72 | −31.32 [−32.46, −30.18] |
| Merton | 192.16 | 161.00 | 160.94 | +0.07 [−1.68, +1.82] |
| Heston | 101.36 | 87.87 | 87.07 | +0.80 [+0.11, +1.42] |

USD per four-leg portfolio, ten sessions, 40 shares per level, sticky moneyness. CVaR 95% on 20,000 fresh paths per market. Differences use unrounded scores. Paired intervals condition on fitted policies and are unadjusted for multiple comparisons. The linear rule was tuned separately by market. On six additional books the ensemble lost to the linear rule in all six GBM comparisons and results were mixed elsewhere.

The desk uses simulated liquidity. Unsold hedge calls stay in inventory when positive bids run out. Editing positions changes only the instant stress test. A separate [BOVA11 calibration](site/data/b3_svi.json) found lower held-out volatility error for SVI than flat volatility on four of six expiry slices. This checks same-day interpolation, with no inference about executable returns.

After installing the development dependencies, run `python scripts/build_desk.py` to compile the C++17 kernels, then `PYTHONPATH=src python scripts/desk_study.py` to regenerate the snapshot. Run `python scripts/serve.py` and open [the local desk](http://localhost:5217/desk.html). The checked-in snapshot also works without a compiler.

<details>
<summary>Research questions, tools and data sources</summary>

A systematic study of hedging a short European call (and a call spread) under proportional transaction costs, Merton jumps
and Heston stochastic volatility. It asks four questions a quant would ask of any neural hedger:

- **Is it better than a well-tuned classical rule?** Against BS delta, Leland, Whalley-Wilmott, a WW band with a tuned width and,
  under Heston, the Kallsen–Muhle-Karbe band that sees the variance; with a cost–risk frontier, an exact decomposition of where
  the saving comes from, a (cost × vol) sensitivity grid, and longer / more frequently rebalanced contracts.
- **Is it the architecture or just the network?** The no-transaction band network against a plain deep hedger with the same budget.
- **Can it be written down?** A six-number closed-form band distilled from the network (one per market, and one shared by all
  three), and how much of the edge it keeps.
- **Does it survive the wrong world?** Train under one model, hedge under another; a wrong vol quote; realised vol as an input, with a
  classical hedger given the same information so that information and learning can be told apart; and real markets: US stocks since 1926 and thirteen exchange rates since 2000.

The original study averages three fitted seeds. The new tail-loss study trades the mean position of twenty networks. Intervals resample paths or dates conditional on those fits. Holm adjusts p-values within specified families. Selected original
networks are exported as plain JSON weights to a static site where you can run smaller simulations in your browser, play
the hedger yourself, or take a guided tour written for readers with no finance background (`site/tour.html`).

Built on **[pfhedge](https://github.com/pfnet-research/pfhedge)** (Preferred Networks, MIT), used as a dependency:
its GBM, Merton and Heston (Andersen QE) generators, Black-Scholes greeks, Whalley-Wilmott band width, P&L function,
risk measures and MLP module. This repo adds the study layer: cost/vol-conditioned band networks, the experiment grid,
misspecification tests, statistics, the export path and the website. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Initial training uses simulations. Selected historical experiments then fine-tune networks on past US returns. The real-data tests read the daily US market return from the
[Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) into memory and write only
aggregate hedging statistics: the returns are not stored or redistributed. Exchange rates come from the Federal
Reserve Board's [H.10 release](https://www.federalreserve.gov/releases/h10/hist/). S&P 500 data are licensed, so none are included; anyone who
has them can run the same test locally (`--csv prices.csv`) or in the site, where the file stays in the browser.

</details>

## New study · mean loss in the worst 5%

**A small gain in the registered simulation was not confirmed on Brazilian option quotes.** We trained 20 independently initialized networks and averaged their positions before trading. CVaR 95 measures average loss within each strategy’s worst 5%. Lower is better. Positive differences mean lower tail loss for the ensemble. They do not measure trading profits.

| Sample | Comparator | Ensemble | Tail-loss reduction [95% interval] |
|---|---:|---:|---:|
| Merton, 100,000 new paths · USD per call | Jump projection band 5.640 | 5.602 | +0.037 [+0.022, +0.052] |
| 12 reused currencies · % of synthetic premium | Delta 236.10 | 218.36 | +17.75 [+13.86, +22.07] |
| BOVA11 · expiry | Delta 2.860 | 2.928 | -0.069 [-0.319, +0.078] |
| BOVA11 · expiry | IV delta 2.914 | 2.928 | -0.015 [-0.346, +0.178] |
| BOVA11 · expiry | WW 2.988 | 2.928 | +0.060 [-0.294, +0.433] |
| BOVA11 · day 5 target | Delta 3.842 | 3.963 | -0.121 [-0.254, +0.038] |
| BOVA11 · day 5 target | IV delta 3.809 | 3.963 | -0.154 [-0.305, -0.011] |
| BOVA11 · day 5 target | WW 3.895 | 3.963 | -0.068 [-0.142, +0.039] |

**Only the first row is confirmatory.** We registered the [protocol](https://github.com/kido-ops/deep-hedging-lab/commit/f9eb39d) before training. A variance-minimizing jump hedge with a 0.075-share half-width won among 18 candidates on separate tuning paths. The ensemble reduced CVaR by about 0.66% relative to that rule. Individual scores ranged from 5.559 to 5.662. Intervals hold the trained models fixed.

**A stronger comparison, exploratory.** On 100,000 other jump paths the fixed band scored 5.6324, a four-parameter band fitted directly to CVaR scored 5.5908 and the two independently trained groups of 20 scored 5.5944 and 5.5957. Tail-loss reductions against the adaptive band were -0.004 [-0.022, +0.014] and -0.005 [-0.023, +0.013] dollars. These intervals resample paths with training held fixed. Two groups cannot establish reliability over repeated training.

**Transfer test, 2024–25.** B3 values are reais per ETF unit. We applied the original 20 frozen simulation policies to 2,447 contract entries across 260 dates. At expiry all three tail-loss difference intervals include zero. With a planned exit after five sessions the implied-volatility delta had lower estimated loss. The unadjusted 20-date interval excludes zero but the 40-date interval includes it. Option and ETF spreads accounted for 69% of the network’s average tail loss on that horizon. Missing quotes delayed 71 exits. Hypothetical fills, a proxy for settlement and overlapping positions limit inference. [Sample rules, costs and assumptions](FOLLOWUP.md#b3-option-replay).

**Currency replay.** The FX comparison uses 40 past-US fine-tunes, historical FX and synthetic options. A one-day delay reduced the estimated tail-loss reduction to 11.10 points of the reference premium. The objective, training and comparator changed together.

**The original outlier.** On 15 January 2015, two of the old networks sold everything in the worst CHF window. The third retained 0.699 units because of its wide band. The next day accounts for 2.88 extra reference premiums of loss in that window. [Daily trades](results/seed_trace.json) · [Full method, results and replication](FOLLOWUP.md) · [Interactive comparison](https://deep-hedging-lab.vercel.app/#tails) · [Tour](https://deep-hedging-lab.vercel.app/tour.html#tail)

### B3 liquidity

[Try the filters in the tour](https://deep-hedging-lab.vercel.app/tour.html#liquidity)

We screened the option spread ((ask − bid) / midpoint) at the **previous close**. Tighter screens change which trades enter the sample. They cannot isolate the causal effect of liquidity. The full sample remains the reference.

CVaR 95% in reais per ETF unit. Lower is better. Dates count distinct entry sessions. The last column is IV delta minus network with an exploratory 95% interval.

| Exit | Max spread | Entries | Dates | Delta | IV delta | WW | Network | Difference [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Day 5 target | all | 2447 | 260 | 3.842 | 3.809 | 3.895 | 3.963 | -0.154 [-0.305, -0.011] |
| Day 5 target | 30% | 2179 | 257 | 3.372 | 3.338 | 3.461 | 3.533 | -0.196 [-0.363, -0.029] |
| Day 5 target | 20% | 1948 | 257 | 3.258 | 3.217 | 3.375 | 3.437 | -0.220 [-0.371, -0.042] |
| Day 5 target | 10% | 1337 | 256 | 2.785 | 2.745 | 2.964 | 3.070 | -0.325 [-0.506, -0.133] |
| Expiry | all | 2447 | 260 | 2.860 | 2.914 | 2.988 | 2.928 | -0.015 [-0.346, +0.178] |
| Expiry | 30% | 2179 | 257 | 2.601 | 2.724 | 2.730 | 2.610 | +0.115 [-0.298, +0.306] |
| Expiry | 20% | 1948 | 257 | 2.482 | 2.618 | 2.662 | 2.498 | +0.120 [-0.283, +0.296] |
| Expiry | 10% | 1337 | 256 | 2.397 | 2.534 | 2.540 | 2.401 | +0.133 [-0.284, +0.301] |

**Does the block length matter?** At the 10% cap with buyback at the ask, all three classical rules had lower estimated tail losses than the network at the five-session target. Their individual 95% intervals exclude zero for blocks of 5, 10, 20, 40 and 60 entry dates. At expiry all include zero. The table uses 20 dates. These exploratory checks reuse the same trades with 2,000 paired draws per block length and no multiplicity adjustment.

**What drives the network’s worst losses?** At the same 10% cap, the option spread accounts for 59.7% of the network’s average loss in its worst 67 trades at the five-session target. The 67 trades span 47 entry dates there and 41 at expiry. A tight prior quote does not guarantee a tight exit.

| Network · R$ per unit | Repricing and hedge | Option spread | ETF spread | Funding | CVaR 95% |
|---|---:|---:|---:|---:|---:|
| Day 5 target | 0.917 | 1.834 | 0.077 | 0.242 | 3.070 |
| Expiry | 0.357 | 0.605 | 0.427 | 1.012 | 2.401 |

[All four hedges and block lengths](FOLLOWUP.md#filtered-tail-diagnostics) · [All differences](FOLLOWUP.md#prior-quote-liquidity-screen)

**Does the buyback price change the ranking?** On the 1,337 entries with a prior spread up to 10%, vary only the option repurchase price at the day-five target, including delayed exits. Settlement at expiry stays unchanged. The table reports CVaR 95% in R$ per unit.

| Repurchase price | Delta | IV delta | WW | Network |
|---|---:|---:|---:|---:|
| Ask (reference) | 2.785 | 2.745 | 2.964 | 3.070 |
| Halfway from midpoint to ask | 2.338 | 2.283 | 2.493 | 2.591 |
| Midpoint (optimistic) | 1.971 | 1.913 | 2.090 | 2.159 |

The network had the highest estimated tail loss in all three cases. At the hypothetical midpoint, IV delta’s estimated tail loss was R$0.246 lower per unit than the network’s. **The evidence is sensitive to block length.** With 40,000 paired resamples per block length, the individual 95% interval for IV delta minus network narrowly excludes zero with 20 dates [−0.4820, −0.0065] and includes it with 40 dates [−0.5181, +0.0106].

The original 2,000-draw interval used 20 dates. Of 20 consecutive batches of that size, five included zero. This measures numerical variation on the same data. More draws add no new market observations. [All five block lengths](FOLLOWUP.md#midpoint-sensitivity) · [Paired intervals and assumptions](FOLLOWUP.md#option-buyback-prices)

**Missing ETF quotes can reverse rankings.** Of all 2,447 entries, 207 required an estimated ETF trading cost at expiry. WW moves from lowest to highest tail loss among the four policies when the assumed liquidation half-spread rises from 25 to 200 bp. The main case uses 100 bp. [Sensitivity table](FOLLOWUP.md#b3-sensitivity)

### Does one expiry drive the result?

The 2,447 BOVA11 entries span only 26 contractual expiries. With the 10% prior spread cap, 1,337 entries span 22 expiries. In the network’s 67 worst trades, the two most frequent expiries account for **23 trades (34.3%)** at the day-five target and **38 (56.7%)** at expiry. These percentages count trades, not the amount lost.

We removed all entries for one expiry at a time and reranked losses for each hedge. With quoted spreads and the 10% cap, each classical rule had lower CVaR than the network in all 22 day-five reruns. At expiry each comparison changed sign across omissions.

| Exit | Delta | IV delta | WW |
|---|---:|---:|---:|
| Day 5 target · classical CVaR lower | 22/22 | 22/22 | 22/22 |
| At expiry · classical CVaR lower | 16/22 | 1/22 | 1/22 |

These overlapping reruns measure sensitivity to individual expiries. The counts do not estimate win probabilities or statistical significance. [Ranges and method](FOLLOWUP.md#expiry-concentration) · [Tour](https://deep-hedging-lab.vercel.app/tour.html#liquidity) → View → Expiry check

## Does specialization travel?

**Exploratory.** We compared five fits per group using equal training budgets and 50,000 new paths per market. Each band here adjusts around Black–Scholes delta. The separate projection rule above uses the jump law. Values are average loss in the worst 5% in dollars per call.

| Test market | Broad network | Broad band | Jump network | Jump band | Broad minus jump network [95%] |
|---|---:|---:|---:|---:|---:|
| Merton | 5.579 | 5.824 | 5.385 | 5.662 | +0.194 [+0.172, +0.216] |
| GBM | 4.348 | 4.274 | 4.523 | 4.762 | −0.175 [−0.188, −0.164] |
| Heston | 4.338 | 4.379 | 4.427 | 4.550 | −0.090 [−0.104, −0.076] |

On these Merton paths the projection rule scored 5.582. The specialist reduced tail loss by $0.197 [0.174, 0.220] against it. Training changed both the mix of markets and quote noise. These unadjusted intervals condition on the fitted policies. Inconclusive comparisons do not establish equivalence. [Methods, execution stress and timings](FOLLOWUP.md#specialization-and-transfer) · [Tour chapter](https://deep-hedging-lab.vercel.app/tour.html#transfer)

### Six further transfer checks

We kept the same two groups of five networks and generated 20,000 new paths per case. Each policy starts from Black–Scholes delta and learns band widths from hedging losses. These networks can also shift the centre. The table reports CVaR 95 in dollars per call. Positive tail-loss reductions favour the Merton specialist.

| Simulation | Volatility | Expected jumps/year | Broad | Specialist | Tail-loss reduction [95% interval] |
|---|---:|---:|---:|---:|---:|
| Merton | 20% | 8 | 5.608 | 5.445 | +0.163 [+0.126, +0.200] |
| Merton | 20% | 4 | 5.115 | 5.007 | +0.108 [+0.079, +0.138] |
| Merton | 20% | 12 | 5.865 | 5.628 | +0.237 [+0.202, +0.276] |
| Merton | 15% | 8 | 5.215 | 5.037 | +0.178 [+0.144, +0.212] |
| Merton | 30% | 8 | 6.831 | 6.829 | +0.002 [-0.041, +0.042] |
| Rough Bergomi | 20% | — | 5.064 | 4.530 | +0.534 [+0.503, +0.561] |

The specialist’s advantage persisted at both alternative jump rates. At 30% volatility the interval includes zero. The largest estimated reduction came in Rough Bergomi, a continuous model unseen in training. We measured losses across all simulated paths, including those without jumps. This comparison cannot isolate the effect of individual jumps.

These six exploratory intervals are unadjusted and conditional on the fitted networks. [Protocol distinction and reproduction](FOLLOWUP.md#six-transfer-checks) · [Full numbers](results/transfer_stress.json) · [Guided chart](https://deep-hedging-lab.vercel.app/tour.html#stress)

### Classical hedges on the same six samples

CVaR 95 in USD per call. Lower is better. The Merton projection uses the true jump law for each scenario and retains the four width parameters from the earlier calibration. These exploratory comparisons reuse the 120,000 paths above.

| Market · vol · jumps/year | BS delta | WW | Projection | Specialist | Projection minus specialist [95%] |
|---|---:|---:|---:|---:|---:|
| Merton · 20% · 8 | 6.180 | 6.003 | 5.638 | 5.445 | +0.194 [+0.152, +0.232] |
| Merton · 20% · 4 | 5.481 | 5.367 | 5.221 | 5.007 | +0.214 [+0.178, +0.253] |
| Merton · 20% · 12 | 6.548 | 6.332 | 5.810 | 5.628 | +0.182 [+0.140, +0.222] |
| Merton · 15% · 8 | 6.076 | 5.669 | 5.077 | 5.037 | +0.040 [-0.004, +0.084] |
| Merton · 30% · 8 | 7.000 | 6.943 | 6.940 | 6.829 | +0.111 [+0.066, +0.156] |
| Rough Bergomi · 20% | 5.034 | 4.995 | — | 4.530 | — |

At 15% volatility the difference against the projection is inconclusive. At 30% the specialist saved $0.111 against the projection but only $0.002 against the generalist. The comparator matters.

Rough Bergomi has no price jumps. We also tested rules that update volatility from past returns. Their scores were 5.420 for delta and 5.560 for Whalley–Wilmott (WW). Against standard WW the specialist saved $0.465 [0.423, 0.506], about 9.3% of WW’s tail loss. All intervals are marginal and conditional on the frozen fits.

[Interactive comparison](https://deep-hedging-lab.vercel.app/tour.html#classics) · [All 19 paired comparisons](FOLLOWUP.md#classical-comparisons)

### Trading costs and the worst 1%

In Merton the specialist reduced CVaR 99% by 12.9% relative to textbook Whalley–Wilmott (WW), while mean trading costs rose 4.7% and the standard deviation of losses rose 3.9%. In GBM, WW had the lowest CVaR 95% and the generalist had the lowest CVaR 99%.

USD per call. Mean loss includes trading costs and excludes the option premium. SD measures dispersion across all paths. CVaR 95% and 99% average each strategy’s worst 5% and 1% of losses, respectively.

| Simulation | Hedge | Mean cost | Mean loss | Loss SD | CVaR 95% | CVaR 99% |
|---|---|---:|---:|---:|---:|---:|
| Merton | WW | 0.1114 | 2.8098 | 1.1069 | 6.0030 | 7.8634 |
| Merton | Adaptive projection | 0.1019 | 2.7945 | 1.1091 | 5.6382 | 7.1834 |
| Merton | Generalist | 0.1179 | 2.8141 | 1.1114 | 5.6080 | 7.0454 |
| Merton | Specialist | 0.1166 | 2.8115 | 1.1505 | 5.4447 | 6.8510 |
| Rough Bergomi | WW | 0.1097 | 2.5434 | 0.9607 | 4.9945 | 6.2868 |
| Rough Bergomi | Generalist | 0.1132 | 2.5526 | 1.0059 | 5.0635 | 6.0358 |
| Rough Bergomi | Specialist | 0.1071 | 2.5500 | 0.9513 | 4.5297 | 5.4314 |
| GBM | WW | 0.1196 | 2.8817 | 0.6283 | 4.2216 | 4.7742 |
| GBM | Generalist | 0.1284 | 2.8941 | 0.7466 | 4.3482 | 4.6783 |
| GBM | Specialist | 0.1318 | 2.9004 | 0.8697 | 4.5235 | 4.7724 |
| Heston | WW | 0.1182 | 2.8236 | 0.7367 | 4.5016 | 5.3295 |
| Heston | Generalist | 0.1260 | 2.8317 | 0.8068 | 4.3376 | 4.7342 |
| Heston | Specialist | 0.1260 | 2.8328 | 0.8728 | 4.4274 | 4.8752 |

These descriptive estimates reuse the 20,000-path transfer samples for Merton and Rough Bergomi and the 50,000-path matched-budget samples for GBM and Heston. Both networks are groups of five. Compare policies within each market. Small differences in sample averages may be noise. [Interactive comparison](https://deep-hedging-lab.vercel.app/tour.html#risk) · [Definitions and replication](FOLLOWUP.md#risk-profiles) · [Full precision](results/risk_profile.json)

#### How much does the benchmark matter?

Against the adaptive projection in Merton, the specialist **increased mean loss by $0.0170** but **reduced CVaR 99% by $0.3324** per call. The latter gap was $1.0124 against WW. These five-network comparisons use a different sample and tail threshold from the registered test.

Loss reductions in USD per call equal benchmark minus network. Positive values favor the network. Brackets give individual 95% confidence intervals from 2,000 paired path resamples. These exploratory intervals cover simulation noise with fixed policies. They exclude retraining uncertainty and have no adjustment for multiple comparisons.

| Market | Benchmark | Network | Mean loss reduction [95% CI] | CVaR 99% reduction [95% CI] |
|---|---|---|---:|---:|
| Merton | WW | Generalist | -0.004 [-0.011, +0.002] | +0.818 [+0.712, +0.930] |
| Merton | WW | Specialist | -0.002 [-0.011, +0.008] | +1.012 [+0.864, +1.167] |
| Merton | Adaptive projection | Generalist | -0.020 [-0.025, -0.014] | +0.138 [+0.025, +0.253] |
| Merton | Adaptive projection | Specialist | -0.017 [-0.022, -0.012] | +0.332 [+0.226, +0.446] |
| Rough Bergomi | WW | Generalist | -0.009 [-0.015, -0.003] | +0.251 [+0.145, +0.359] |
| Rough Bergomi | WW | Specialist | -0.007 [-0.014, +0.002] | +0.855 [+0.752, +0.962] |
| GBM | WW | Generalist | -0.012 [-0.016, -0.008] | +0.096 [+0.054, +0.138] |
| GBM | WW | Specialist | -0.019 [-0.024, -0.013] | +0.002 [-0.038, +0.041] |
| Heston | WW | Generalist | -0.008 [-0.012, -0.004] | +0.595 [+0.548, +0.641] |
| Heston | WW | Specialist | -0.009 [-0.015, -0.004] | +0.454 [+0.402, +0.508] |

## Reading the original results

**Eight of twelve** positive-cost settings pass the reported Holm tests against all four rules (delta, Leland, textbook WW and tuned WW). Four are GBM, four Heston and none Merton. The estimates reuse paths across costs. This count is descriptive, not twelve independent trials.

**What is measured.** The entropic score is a finite-sample loss, not a market quote. With a short call, holding less than one share before an unbounded lognormal final move can give infinite population exponential loss. Neither a finite grid nor a bootstrap resolves this. Read CVaR 95 (mean loss in the worst 5%) alongside the original score. Original historical premiums are zero-rate Black–Scholes estimates from trailing volatility, not traded option prices.

**Exploratory replay** of the 12 currencies reproduces both planned comparisons. Savings across individual seeds were +0.8%, +0.4% and −39.9% of the reference premium. Applying the cap only at execution recovered 19.6 points of the 21.4 observed. The extra benefit of retraining was 1.8 points [−0.3, 3.9]. [Audit, methods and reproduction](AUDIT.md).

## Original results

<!-- results:start -->
Finite-sample scores (entropic risk, a = 1; lower is better), 100,000 test paths, means over three training seeds, paired bootstrap
95% marginal intervals. Only p-values receive Holm adjustment. The full tables are in [results/results.md](results/results.md).

| At 10 bp, vol 20% | BS delta | WW | WW tuned | Deep hedger | Band net | Net saved vs tuned WW |
|---|---:|---:|---:|---:|---:|---:|
| GBM | 3.099 | 3.085 | 3.051 | 3.052 | **3.044** | +0.007 [+0.006, +0.008] |
| Heston | 3.165 | 3.130 | 3.110 | 3.069 | **3.062** | +0.048 [+0.043, +0.051] |
| Merton | 7.232 | 6.374 | 6.158 | **3.735** | 3.788 | +2.370 [+0.904, +3.249] |

- **Comparison with a finite grid.** Under GBM, where the grid benchmark can be computed by dynamic programming, the band network
  takes 94–99% of the improvement from Whalley-Wilmott to the grid policy; WW with a tuned width takes 62–87%. Ten seeds played as one
  ensemble take 97–100%. Under Heston, against a grid policy that observes the variance, the network takes 78–85% without seeing it
  and 98–100% when it does; the KMK band, which sees it too, takes 20% at 5 bp and loses to WW at 30 bp.
- **Under this training budget.** The no-transaction band beats a plain deep hedger with the same budget wherever costs matter, except
  under jumps, where the plain hedger is slightly cheaper.
- **Most of it fits in a formula.** Six coefficients per market, refined on simulated hedging losses, recover an estimated 82–95% of the gain over textbook WW at 10 bp. Symbolic regression
  finds formulas that fit the network better (per market R² 0.77–0.91, against 0.48–0.77 for the two-line form), but after tuning the hand-chosen two-line form wins
  in 3 of 4 settings.
- **The wrong world hurts, a mixed world helps.** Trained under the wrong model a network can lose to WW; trained on a mixture of
  the three models its worst regret across them is 0.21, the smallest of any network. Under harsher stresses (rough vol, 3× the jumps, 2× the
  vol of vol, a wrong vol quote) training against the worst case cuts the worst regret from 1.05 to 0.19.
- **Off-model.** Under rough Bergomi, which no network trained on in the main study, the mixture network is cheaper than WW by
  0.70 at 10 bp. Networks trained on rough paths: a GRU that reads the whole path beats the band without memory (not
  significantly), and a plain band fed realised vol beats both. Training 16 times longer (500 to 8,000 steps) halves the GRU's gap to
  that band, from 0.154 to 0.076 at 10 bp, but does not close it.
- **Contracts with memory.** On an Asian call a GRU that is not told the running average hedges as well as a network that is (1.834
  each at 10 bp, 1.851 without the state). On an up-and-out call it gets about 0.03 of the 0.10 that knowing the barrier state is worth.
  There the design matters more: a network told the state but pinned to the analytic delta (2.390) loses to a free one told nothing (2.125).
- **More instruments, other costs.** With a variance swap, the two-instrument network beats a tuned delta-vega hedge by 0.055 at
  10 bp; with fixed + impact costs a two-band network beats the tuned classical double band at every cost.
- **Bid and ask** (`dhlab.quotes`, plan committed first). Nine more networks hedge a call the dealer *owns*, which gives both sides of the quote. The
  network's ask-bid gap is significantly narrower than Whalley-Wilmott's, textbook and tuned per side, in all 12 (market, cost) cells. At 10 bp it is
  0.548 against 0.640 (textbook) and 0.563 (tuned) under GBM, and 0.677 against 0.810 and 0.753 under Heston. Under jumps it is 1.72 against 3.22 and 3.20, almost all of it on
  the ask: a dealer who owns the call has little to fear from a jump.
- **On real markets, no reliable edge.** Networks trained on a wide simulated mix and then on real US returns from before each test
  period, against the classical rule chosen on the same past (plan committed before the results). At 10 bp, in % of the option
  premium, the network saves −7.8 [−21.9, 5.6] on US stocks 1950–2026 and 11.4 [−8.1, 21.7] on dollar/real 2000–2026, which it never
  trained on: neither is significant. It beats the classical choice in 1970–89 only (13.0 [9.2, 16.6]), where plain BS delta was cheaper than
  both. On simulated markets the simulation-only network under the same scoring gives 15.4 [8.3, 23.4]. This is a second look at US history; dollar/real is the fresh test.
- **Why no reliable edge? Four checks** (`dhlab.diagnostics`, plan committed first; exploratory, because the result above was known).
  *Single-test normal approximation before Holm, with the observed standard error:* a true saving must reach 21% of the premium on US stocks and 27% on dollar/real to be found 80% of the time; the simulated 15.4 would be
  found 53% and 35% of the time. *Overlap:* treating overlapping windows as independent would give a "clear" answer in both markets, in opposite
  directions; with blocks of 20 windows or more neither is. *Fixed fraction of delta* allowed to the classical hedger, and *training without the past average
  return*: no significant difference (Holm). The 90% model confidence set keeps all six hedgers in both markets.
- **A lead, found afterwards.** The network fine-tuned on real data holds more than 1.01 shares per call on 9–10% of window-days, adding directional exposure.
  Limiting it to [0, 1] saves 4.7 [−0.5, 10.4] on US stocks and 4.7 [2.0, 8.4] on dollar/real. Post hoc, so it was tested afresh:
- **Held to one share, on twelve fresh currencies** (`dhlab.limits`, plan committed first). Networks fine-tuned on past US returns with positions in [0, 1], evaluated on the euro, yen, pound,
  Swiss franc and eight others, 2000–2026 (80,508 windows, 10 bp, % of premium). Against the network without the limit it saves 21.4 [0.7, 33.3]: lower in 11 of 12 currencies, but p = 0.055 after the
  planned Holm correction, just short. Against the classical rule it saves −12.9 [−33.0, 8.8]: no proven edge. Without the Swiss franc the two figures are 8.2 [0.5, 18.3] and 3.4 [−1.4, 10.2]. Estimated 80% sensitivity is 34.5% for a single normal test or 37.9% at the first Holm threshold. Both assume stable standard errors.
- **The first real test, simulated training only: not proven.** On 6,828 windows of the US stock market (1928–2026, trailing vol within the training range) the
  mixture network is 0.70 cheaper than tuned WW at 10 bp, but the 95% interval is [−0.10, 0.89]: 30 windows, all from 1929–37, 1987 and
  2020, carry 84% of the weight in tuned WW's price. By CVaR 95 the two are level (0.05 worse, not significant), and since 1950 there is no saving.
- **Seeds.** Over ten seeds the seed-to-seed sd of the price is 0.0003–0.009: the conclusions are not initialisation luck.
<!-- results:end -->

## Setup

| | |
|---|---|
| Contract | Dealer is short 1 European call, S₀ = K = 100, 30 trading days, daily rebalancing (dt = 1/250) |
| P&L | Σ δₜ(Sₜ₊₁ − Sₜ) − c Σ \|δₜ − δₜ₋₁\| Sₜ − (S_T − K)⁺ (pfhedge `pl`; opening trade pays cost, no trade at maturity) |
| Objective / price | Entropic risk ρ(X) = log E[e^{−aX}]/a with a = 1. We report the empirical score. Cash invariance alone does not establish a finite population indifference price. |
| Other metrics | mean, std, CVaR 95 (expected shortfall over the worst 5%), turnover (shares traded), cost paid |
| GBM | σ = vol |
| Merton | 8 jumps/yr, log-jump N(−2%, 4%²), compensated; diffusive σ set so total variance = vol² |
| Heston | v₀ = θ = vol², κ = 5.07, ξ = 0.48, ρ = −0.767: S&P 500 estimates of Aït-Sahalia & Kimmel (2007), physical measure (Andersen QE scheme) |
| Call spread | short the 100 call, long the 105 call: capped payoff, gamma changes sign near 103 |
| Information | Hedgers observe spot, time to maturity, a quoted vol and the cost rate. Nobody sees the Heston variance or jump times |

**Hedgers**

- **BS delta**: rebalance to N(d₁) every day.
- **Leland (1985)**: rebalance daily to the delta at the cost-adjusted vol σ²(1 + √(2/π)·2c/(σ√dt)).
- **Whalley-Wilmott**: keep δ inside N(d₁) ± (3cΓ²S / 2a)^{1/3}, the asymptotic optimum for small costs under exponential utility.
- **WW, tuned width**: the same band times a factor k ∈ [0.25, 3] picked on 30,000 separate tuning paths of the model the hedger
  believes in. It answers the question Ruf & Wang (2022) raise for neural hedging: would a better-calibrated simple rule do just as well?
- **+RV variants** (information study): BS delta and WW recomputed every day at the path's EWMA realised vol (λ = 0.9) instead of the quote.
- **Neural band**: the *no-transaction band network* of Imaki et al. (2021). A 3×32 ReLU MLP maps
  (log-moneyness / (σ√τ), √(τ/T), σ/0.2 − 1, √(c/30 bp)) to two softplus distances below and above the BS delta. The
  position is clamped into that band, so the network learns *where not to trade*. One network per market model is
  conditioned on cost and vol, so a single set of weights covers the whole slider range on the site.
- **Neural band, mixture-trained**: the same architecture trained on paths drawn at random from all three models (domain
  randomisation): a cheap robustness baseline next to robust deep hedging (Lütkebohmert et al. 2022) and adversarial training (He et al. 2025).
- **Deep hedger (ablation)**: the plain architecture of Buehler et al. (2019). The same MLP outputs the position directly from the same
  features plus the previous position; same training budget.
- **Robust / +RV networks**: trained with a noisy vol quote (lognormal, sd 25%) and a third output that shifts the band centre; the +RV
  network also sees log(realised vol / quote).
- **Objective variants**: band networks trained for entropic risk with a = 0.5, 2, 5 and for CVaR 95, each scored under every criterion.
- **Kallsen–Muhle-Karbe band** (Heston only, sees the current variance v): the option is valued with Black-Scholes at the expected
  average variance v̄ over its remaining life; the centre is the minimum-variance hedge φ = ∂C/∂S + ρξ·(∂C/∂v)/S and the half-width
  is (3c·S·r/(2a))^{1/3}, where r = d⟨φ⟩/d⟨S⟩ is the ratio of the quadratic variations of the hedge and of the stock
  (Kallsen & Muhle-Karbe 2015; derivatives by finite differences). With ξ = 0 it is exactly WW (tested).
- **Two-line rule**: upper = Δ + e^{u₀} W^{u₁} e^{u₂ z}, lower = Δ − e^{l₀} W^{l₁} e^{l₂ z}, with W the textbook WW half-width and
  z = log(S/K)/(σ√τ). Fitted by regression on the states the network visits (`dhlab.distill`), then its six numbers are tuned on the
  hedging objective for 300 Adam steps. A shared rule is fitted the same way to the mixture-trained network on paths from all
  three markets.

**Training**: each Adam step draws 8 (cost, vol) conditions (cost 0 w.p. 0.15, else U(0, 30 bp); vol U(15%, 35%)),
1,024 paths each, and minimises the mean objective (entropic risk, a = 1, unless stated); 2,000 steps, cosine LR from 2e-3,
gradient clipping. Seeds 0, 1 and 2 for each original network, plus seeds 3–9 for the base GBM, Heston and mixture calls: 135 jobs
in the first training queue (`scripts/jobs_all.txt`), including GBM and Heston networks trained for a 60-day option and for the 30-day option
rebalanced twice a day, and the networks of the harder-questions study below.

**Evaluation**: 100,000 fresh paths per scenario (seeds disjoint from training and tuning), every hedger on the same paths,
the same paths at every cost level. Network numbers are means over the three seeds. 95% paired percentile bootstrap CIs
(2,000 resamples) of those means; two-sided p-values from the bootstrap standard error; Holm (1979) correction within each
table. The entropic price is split exactly into expected cost + expected hedging loss + aσ²/2 + tail. The sensitivity grid
uses 30,000 paths per (model, vol) cell. On real data the windows overlap, so intervals use a moving-block bootstrap (blocks of 60).

## Thirteen harder questions (`python -m dhlab.advanced` → results/advanced.json)

1. **Finite-grid benchmark.** Under GBM, exponential utility separates the problem from wealth, and
   dynamic programming over (log-moneyness, position) with Gauss-Hermite expectations gives a band and score on a finite grid
   (Hodges–Neuberger, solved numerically as in Clewlow–Hodges 1997; `optimal.py`). The grid price agrees with a Monte Carlo replay
   of the band, and at zero cost the band collapses to the BS delta (both are tests). Reported: each hedger's share of the
   observed improvement from WW to the grid policy, with a comparison of the two bands.
2. **Rough volatility.** Rough Bergomi (Bayer–Friz–Gatheral 2016; H = 0.1, η = 1.9, ρ = −0.9; hybrid scheme of
   Bennedsen–Lunde–Pakkanen 2017 on an 8× finer grid), never used in training. WW tuned on GBM is the fair benchmark,
   WW tuned on rough paths an oracle.
3. **Near-digital.** Ten 99.5/100.5 call spreads (a $10 digital smoothed over one dollar), networks trained on it.
4. **Fixed cost + impact.** $0.01 per trade plus 0.002·S·(shares)². A two-band network (hold inside the outer band, trade back to
   an inner one; Korn 1998, Zakamouline 2006) against a classical double band with both widths tuned by grid search.
5. **Two instruments.** Heston with the variance swap of Buehler et al. (2019, §5) as a second instrument (5× the stock's cost rate);
   delta-vega hedging (daily or with a tuned stock band) against a network with one band per instrument.
6. **Adversarial training.** Each condition draws four perturbed markets and trains on the worst; compared with the
   average-case mixture on seven markets, including 3× the jumps, 2× the vol of vol and a 10-point vol shock.
7. **Seeds.** Ten training seeds for GBM, Heston and the mixture: seed-to-seed spread and whether three are enough.
8. **Ensemble.** The ten seeds played as one policy, with the band edges averaged, against each seed alone and the grid benchmark.
9. **Memory.** Networks trained on rough Bergomi itself: the usual band, the band with an EWMA of realised vol, and a band with a
   GRU that reads every daily return (`GRUBand`). Does memory pay where the market is not Markov?
10. **Symbolic rule.** Genetic programming (gplearn) searches the *form* of the band formula on the same states the two-line rule
   is fitted to; its constants are then tuned on the hedging goal like the two-line rule's (`symbolic.py` → results/symbolic.json).
11. **Finite grid under Heston.** The grid benchmark with the variance observed, by dynamic programming over (price, variance,
   position) (`optimal.solve_heston`, cached in results/heston_optimum.npz by `scripts/solve_heston.py`), against the network,
   a network that sees the variance, and the KMK band.
12. **Path-dependent claims.** An Asian call and an up-and-out call (`pathdep.py`): a network told the path state, the same one
   without it, a GRU that must rebuild it from the returns, and a told network whose band must contain the analytic delta. Analytic references: Levy's moment matching and the method of images
   with the Broadie–Glasserman–Kou correction; the barrier formula and the Heston simulator are checked against QuantLib in the tests.
13. **Training budget.** The three rough-vol networks retrained at 500–8,000 steps: did the GRU only need more training?

## Repository

```
src/dhlab/
  markets.py     GBM / Merton / Heston at a common vol level (pfhedge generators), rough Bergomi (hybrid scheme),
                 the Heston variance swap; call, call-spread and near-digital payoffs
  hedgers.py     BS delta, Leland, Whalley-Wilmott (+RV), band network, deep hedger, distilled rule, path-wise rollout
  metrics.py     P&L (pfhedge), entropic risk, CVaR, decomposition, seed-mean paired bootstrap, Holm
  train.py       cost/vol-conditioned training of every variant (base, robust, rv, dh, a0.5/a2/a5, cvar; call or spread)
  distill.py     fits and refines the two-line rule → results/distilled.json
  study.py       in-model grid (+KMK), frontier, cross-model matrix, wrong-vol sweep, objectives, sensitivity grid, horizons
                 → results/results.json
  optimal.py     grid-optimal band and price under GBM by dynamic programming
  advanced.py    the thirteen harder questions → results/advanced.json
  symbolic.py    symbolic regression of the band (gplearn) → results/symbolic.json
  pathdep.py     Asian and up-and-out calls: analytic references, path-aware hedgers and networks
  realdata.py    every hedger on the real US market since 1926, or on your own CSV → results/realdata.json (aggregates)
  walkforward.py networks fine-tuned on past real returns, tested on later US decades and on dollar/real → results/walkforward.json
  diagnostics.py why no reliable edge there: power, block length, tilted delta, drift removal, regimes → results/diagnostics.json
  quotes.py      bid and ask: networks that hedge a call the dealer owns → results/quotes.json
  limits.py      networks held between 0 and 1 share, tested on twelve fresh currencies → results/limits.json
  extensions.py  information study (realised vol) and call spread → results/extensions.json
  export.py      weights → site/data/networks.json (plain JSON)
site/            static site: index.html, tour.html (guided tour), js/engine.js (JS port), worker.js, app.js, note.js, advanced.js,
                 findings.js, charts.js, csv.js, tour.js, hero.js (opening animation), play.js (hedge-it-yourself game),
                 learned.js (band heatmaps), density.js, schema.js, diag.js, quotes.js,
                 currencies.js, summary.js (main results), fold.js (questions that open)
tests/         unit tests + JS-vs-Python parity tests (simulators, hedgers, network)
models/        trained weights (.pt) and loss histories
results/       results.json, results.md
```

## Reproduce

Start in a clean checkout from the repository root with Python 3.12, Node.js for parity tests and a Unix shell. The following checks use the committed results and weights. They do not train anything.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,symbolic]'
.venv/bin/python -m pytest -q
.venv/bin/python scripts/check_followup.py
```

**Choose a pipeline.** Use a separate checkout for retraining. Runs write result files and site exports. Training also overwrites checkpoints. The historical steps need network access.

1. **Original study.** Run `scripts/reproduce.sh` for the original simulations, historical studies, distillation, exports and tests. This can take most of a day on a laptop CPU. The registered CVaR comparison and B3 replay run separately.
2. **Replay CVaR and B3 using saved weights.** Follow the [input download commands](FOLLOWUP.md#reproduction) to set `INPUTS` to an absolute directory containing `b32024.zip`, `b32025.zip` and `selic.json`. Run `scripts/run_followup.sh "$INPUTS"`. This also fetches US and FX histories. For just the registered comparison, run `PYTHONPATH=src:scripts .venv/bin/python scripts/cvar_eval.py`.
3. **Retrain the CVaR extension.** With the same inputs, run `TRAIN=1 scripts/run_followup.sh "$INPUTS"`. This regenerates the extension’s weights and ten fitted classical bands before completing the replay. Keep the original checkpoints for historical diagnostics.

**Checkpoint inventory.** The repository contains 331 neural weight files, including fine-tunes. This counts saved policies across experiments. The registered ensemble uses only 20. The 20 additional desk fits are stored together in desk.json and excluded from this file count.

| Pipeline | Checkpoints | Breakdown |
|---|---:|---|
| Original | 246 | 135 in `jobs_all.txt`, 63 in `jobs_iter7.txt`, 15 walk-forward, 12 diagnostics, 9 long calls, 12 position limits |
| CVaR extension | 85 | 40 broad fits (20 primary and 20 replication), 40 US fine-tunes (two cutoffs × 20), 5 specialists |

Verify with `git ls-files 'models/bandnet_*.pt' | wc -l` and `git ls-files 'models/cvar/*.pt' | wc -l`. The ten classical bands are excluded. [Environment and data notes](FOLLOWUP.md#reproduction)

For a personal price series use `.venv/bin/python -m dhlab.realdata --csv prices.csv` (writes the ignored file `results/realdata_local.json`). Preview the site with `.venv/bin/python scripts/serve.py`.

## The browser engine

`site/js/engine.js` re-implements the study in about 200 lines of JavaScript: pfhedge's GBM, Merton and Heston/QE
schemes, BS delta/gamma, the WW band, the MLP forward pass, realised vol, the distilled rule and the pfhedge P&L convention.
A Web Worker runs it, so 5,000 paths × 30 days × 6 hedgers take about a second on a laptop. `tests/test_js_parity.py` runs the
engine under Node and checks that the network bands match torch to 2e-5, that the JS simulators match pfhedge's terminal
mean, vol and kurtosis, that JS prices, std and turnover for delta and WW match the Python study within a few percent, and
that the realised-vol, shifted-band, spread and distilled hedgers give the same positions as Python on the same paths.

## Limitations

- Mostly one contract (30 days, daily); the horizon study covers 60 days and twice-daily rebalancing for GBM and Heston only.
  Proportional costs only, except in the fixed-cost study.
- For a short call hedged with less than one share, the exact entropic risk is infinite under lognormal prices (the loss grows like the price, and its
  exponential has no mean). Every finite number here, including the benchmark, comes from a finite sample or grid. At 20% vol over 30 days the
  region that matters is far beyond any simulated path for the hedgers (not for an unhedged call, whose price is set by the largest paths), but it is one more reason to read CVaR too.
- Under jumps the entropic risk is dominated by a few crash paths. Its intervals are wide and skewed, so read CVaR alongside it.
- WW is an asymptotic result for small costs under GBM. At 30 bp it is outside the regime it was derived for (hence the tuned width).
- The Heston parameters are published S&P 500 estimates, but nothing is fitted to option prices. The original real-data tests use US stocks
  and thirteen exchange rates against the dollar (which move together), one vol quote (trailing realised vol, no implied vol) and overlapping windows of one history each, in which a few crashes weigh
  heavily on the entropic price. In the first test 70% of the windows are calmer than the 15–35% training range.
- GBM and Heston benchmarks are numerical approximations on bounded grids.
  The variance swap is marked with the physical Heston dynamics (no variance risk premium) and costs are an assumption.
- The browser lab matches the Python study statistically, not path for path (different RNG); the hedgers themselves match path by path.
- The baseline networks do not see the Heston variance, while the KMK benchmark does, so KMK is given an information advantage.
  Its band uses the small-cost asymptotics and a v̄-frozen approximation of the delta's dynamics, not the exact Heston solution.

## References

- Aït-Sahalia, Kimmel (2007). *Maximum likelihood estimation of stochastic volatility models*. Journal of Financial Economics 83(2), 413–452
- Holm (1979). *A simple sequentially rejective multiple test procedure*. Scandinavian Journal of Statistics 6(2), 65–70
- Hoggard, Whalley, Wilmott (1994). *Hedging option portfolios in the presence of transaction costs*. Advances in Futures and Options Research 7, 21–35
- Buehler, Gonon, Teichmann, Wood (2019). *Deep hedging*. Quantitative Finance 19(8), 1271–1291. arXiv:1802.03042
- Imaki, Imajo, Ito, Minami, Nakagawa (2021). *No-transaction band network: a neural network architecture for efficient deep hedging*. arXiv:2103.01775
- Schmidt, Lipson (2009). *Distilling free-form natural laws from experimental data*. Science 324(5923), 81–85.
- Whalley, Wilmott (1997). *An asymptotic analysis of an optimal hedging model for option pricing with transaction costs*. Mathematical Finance 7, 307–324
- Leland (1985). *Option pricing and replication with transactions costs*. Journal of Finance 40(5), 1283–1301
- Hodges, Neuberger (1989). *Optimal replication of contingent claims under transaction costs*. Review of Futures Markets
- Davis, Panas, Zariphopoulou (1993). *European option pricing with transaction costs*. SIAM J. Control Optim. 31(2), 470–493
- Zakamouline (2006). *European option pricing and hedging with both fixed and proportional transaction costs*. JEDC 30(1), 1–25
- Kallsen, Muhle-Karbe (2015). *Option pricing and hedging with small transaction costs*. Mathematical Finance 25(4), 702–723. arXiv:1209.2555
- Cao, Chen, Hull, Poulos (2021). *Deep hedging of derivatives using reinforcement learning*. J. Financial Data Science 3(1), 10–27. arXiv:2103.16409
- Horvath, Teichmann, Žurič (2021). *Deep hedging under rough volatility*. Risks 9(7), 138. arXiv:2102.01962
- Koza (1992). *Genetic Programming*. MIT Press.
- Lakshminarayanan, Pritzel, Blundell (2017). *Simple and scalable predictive uncertainty estimation using deep ensembles*. NeurIPS 30. arXiv:1612.01474
- Levy (1992). *Pricing European average rate currency options*. J. International Money and Finance 11(5), 474–491.
- Lütkebohmert, Schmidt, Sester (2022). *Robust deep hedging*. Quantitative Finance 22(8), 1465–1480. arXiv:2106.10024
- He, Sutter, Gonon (2025). *Distributional adversarial attacks and training in deep hedging*. NeurIPS 2025. arXiv:2508.14757
- Buehler, Murray, Pakkanen, Wood (2021). *Learning to remove the drift under trading frictions…* arXiv:2111.07844
- Carbonneau, Godin (2021). *Equal risk pricing of derivatives with deep hedging*. Quantitative Finance 21(4), 593–608. arXiv:2002.08492
- Chen, Cheng, Hull, Li, Poulos, Shi, Veneris, Wang (2026). *Risk-sensitive RL for an options market maker*. arXiv:2611.10956
- Hansen, Lunde, Nason (2011). *The model confidence set*. Econometrica 79(2), 453–497
- Zernikov (2026). *What does deep hedging actually learn?* arXiv:2605.21696
- Ruf, Wang (2020). *Neural networks for option pricing and hedging: a literature review*. J. Computational Finance. arXiv:1911.05620
- Ruf, Wang (2022). *Hedging with linear regressions and neural networks*. JBES 40(4), 1442–1454. arXiv:2004.08891
- Merton (1976). *Option pricing when underlying stock returns are discontinuous*. J. Financial Economics 3, 125–144
- Heston (1993). *A closed-form solution for options with stochastic volatility*. Review of Financial Studies 6(2), 327–343
- Andersen (2008). *Simple and efficient simulation of the Heston stochastic volatility model*. J. Computational Finance 11(3)
- Broadie, Glasserman, Kou (1997). *A continuity correction for discrete barrier options*. Mathematical Finance 7(4), 325–349.
- Clewlow, Hodges (1997). *Optimal delta-hedging under transactions costs*. JEDC 21(8–9), 1353–1376
- Korn (1998). *Portfolio optimisation with strictly positive transaction costs and impulse control*. Finance and Stochastics 2(2), 85–114
- Almgren, Chriss (2001). *Optimal execution of portfolio transactions*. Journal of Risk 3(2), 5–39
- Bayer, Friz, Gatheral (2016). *Pricing under rough volatility*. Quantitative Finance 16(6), 887–904
- Gatheral, Jaisson, Rosenbaum (2018). *Volatility is rough*. Quantitative Finance 18(6), 933–949. arXiv:1410.3394
- Bennedsen, Lunde, Pakkanen (2017). *Hybrid scheme for Brownian semistationary processes*. Finance and Stochastics 21(4), 931–965. arXiv:1507.03004
- McCrickerd, Pakkanen (2018). *Turbocharging Monte Carlo pricing for the rough Bergomi model*. Quantitative Finance 18(11), 1877–1886. arXiv:1708.02563

## License

MIT (this repo). pfhedge is MIT-licensed by pfnet-research.
