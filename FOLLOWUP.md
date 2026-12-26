# Tail loss, training stability and traded options

The [public protocol](https://github.com/kido-ops/deep-hedging-lab/commit/f9eb39d) preceded training and evaluation. It specifies one primary comparison on independent Merton paths. Decisions about the research question drew on the earlier study. All historical checks and individual seed results are exploratory. The original entropic study and its two registered currency tests remain unchanged.

## Numerical results

**Registered Merton comparison.** Lowest tuning loss selected `projection_0.075`. On the independent test, CVaR was 5.6397 for that rule and 5.6024 for the position ensemble. Savings were +0.0373 [+0.0223, +0.0522] dollars per call. The individual simulation models ranged from 5.5590 to 5.6617, sample SD 0.0301. The individual CVaRs are for separate policies. Their mean generally differs from trading the mean position.

| Classical rule | Tuning CVaR | Test CVaR |
|---|---:|---:|
| delta | 6.1639 | 6.1446 |
| leland | 6.1049 | 6.0841 |
| ww_0.25 | 6.0959 | 6.0692 |
| ww_0.35 | 6.0767 | 6.0475 |
| ww_0.5 | 6.0528 | 6.0195 |
| ww_0.7 | 6.0268 | 5.9895 |
| ww_1 | 5.9957 | 5.9549 |
| ww_1.4 | 5.9654 | 5.9235 |
| ww_2 | 5.9528 | 5.9176 |
| projection_0 | 5.7971 | 5.7992 |
| projection_0.01 | 5.7581 | 5.7580 |
| projection_0.025 | 5.7098 | 5.7107 |
| projection_0.05 | 5.6588 | 5.6549 |
| projection_0.075 | 5.6385 | 5.6397 |
| projection_0.1 | 5.6728 | 5.6837 |
| projection_0.15 | 5.9134 | 5.9479 |
| projection_0.2 | 6.3280 | 6.4010 |
| projection_0.3 | 7.4552 | 7.5961 |

**Currencies.** All amounts in the next table are percentage points of the same proxy premium. Individual fine-tuned CVaRs in premium units ranged from 2.1809 to 2.1969, sample SD 0.0041. The 60-date exploratory savings interval and point estimate are +17.7461 [+13.8587, +22.0712]. Both cutoffs selected BS delta.

| Execution | Rule | Ensemble | Saving |
|---|---:|---:|---:|
| 10 bp, zero rates | 236.10 | 218.36 | +17.75 |
| 10 bp, delay | 270.43 | 259.33 | +11.10 |
| 10 bp, 5% domestic and 2% foreign | 255.62 | 243.97 | +11.65 |
| 10 bp, 5% domestic and 8% foreign | 216.93 | 194.81 | +22.11 |
| 20 bp, delay, 5% domestic and 2% foreign | 320.47 | 299.88 | +20.59 |

**BOVA11.** 2,640 candidates, 2,575 with entry quotes, 2,167 complete observations on 232 distinct entry dates (2024-02-15 to 2025-12-19). Median option entry plus exit half-spreads total R$ 0.245. Median ETF spread is R$ 0.050. The prior-day tight-spread subset has 1,152 observations. Values below are reais per ETF unit.

| Timing | Execution | Method | Mean P&L | CVaR | Tight subset CVaR | 2024 CVaR | 2025 CVaR |
|---|---|---|---:|---:|---:|---:|---:|
| Prior close | spread | delta | -0.5228 | 3.6257 | 2.6449 | 3.1279 | 3.8405 |
| Prior close | spread | ww | -0.5301 | 3.6960 | 2.8682 | 3.1170 | 3.9304 |
| Prior close | spread | ensemble | -0.5340 | 3.7621 | 2.9737 | 3.0425 | 4.0379 |
| Prior close | mid | delta | 0.0499 | 1.3883 | 1.1623 | 1.3393 | 1.4171 |
| Prior close | mid | ww | 0.0330 | 1.5581 | 1.3616 | 1.2979 | 1.6866 |
| Prior close | mid | ensemble | 0.0272 | 1.5924 | 1.4359 | 1.2394 | 1.7469 |
| Same close | spread | delta | -0.5292 | 3.6268 | 2.6023 | 3.1816 | 3.8560 |
| Same close | spread | ww | -0.5419 | 3.6674 | 2.7259 | 3.1660 | 3.9046 |
| Same close | spread | ensemble | -0.5370 | 3.7201 | 2.8734 | 3.0625 | 4.0086 |
| Same close | mid | delta | 0.0426 | 1.3415 | 1.1216 | 1.3749 | 1.3180 |
| Same close | mid | ww | 0.0201 | 1.4378 | 1.2422 | 1.4213 | 1.4435 |
| Same close | mid | ensemble | 0.0234 | 1.4980 | 1.3354 | 1.2452 | 1.5882 |

Under prior-close signals and quoted spreads the ensemble saves -0.1365 [-0.2827, +0.0296] vs delta and -0.0662 [-0.1429, +0.0350] vs textbook WW. The exploratory intervals are unadjusted.

## What was trained

Seeds 100–119 each initialize a new shifted band network with realized volatility. The output position is constrained to [0, 1]. Each seed uses its own initialization, simulator and sampling streams. Training uses 600 Adam steps with one independently drawn market condition per batch of 512 paths. The gradient is based on the largest 26 losses after normalization by each path's reference premium. All orders are charged 10 bp. The protocol fixes learning rates, clipping and the cosine schedule. The ensemble averages positions from each network running its own inventory history and then pays on net trades. No seed is selected by performance.

To test transfer to FX, each simulation fit is separately fine-tuned on US windows ending before 1990 and before 2010, 250 steps each. Only these cutoffs are required for FX starting in 2000. These 40 fits are descendants of the 20 independent simulations. The shorter budget and the training loss both differ from the original study. No direct causal comparison between objectives follows.

## Registered test

Each method gets its own worst 5,000 losses among the same 100,000 new paths. Scores are in dollars per call, before premium. Positive savings favour the ensemble. The 95% percentile interval uses 2,000 paired resamples with new tail rankings and holds the fitted policies and selected comparator fixed. This interval measures sampling uncertainty under one simulator. It does not include model error, training randomness or selection uncertainty. We use one registered interval decision, with no extra claims from multiple secondary comparisons.

The classical contest has 18 candidates. Select the smallest CVaR on 30,000 separate paths. Nine use delta, Leland or scaled WW and nine use the jump projection with different constant half-widths. The projection knows the jump distribution, while the networks train across several models. Selection is by CVaR even though the unbanded projection optimizes quadratic error. The earlier jump delta used a price derivative, a different target.

### Why the jump benchmark is different

In this zero-drift model, the next return R = S(t+1)/S(t) has mean one conditional on current information. Future stock increments are orthogonal to current gains. The least-squares coefficient for terminal call payoff H is

    h(t) = [E(R H | t) − E(H | t)] / [S(t) Var(R | t)].

Weighting by R changes just the first increment. Its Brownian log mean shifts by σ²Δt. For log jumps N(m,s²), its Poisson rate becomes λ exp(m+s²/2) and the jump mean becomes m+s². Remaining increments stay unchanged. The code integrates conditional lognormal calls, truncating at 18 total jumps and 9 first-step jumps, and interpolates over a one-cent spot grid. Off-grid points are computed directly. The zero-width rule approximates the frictionless discrete minimum-variance hedge. The positive widths are heuristics under costs. See [Hubalek, Kallsen and Krawczyk](https://arxiv.org/abs/math/0607112) for the quadratic hedging setting.

## What went wrong in seed 2 of the earlier experiment

In the CHF per USD window starting 2 December 2014, all three original limited networks held one unit from 14 to 15 January 2015. Spot fell from 104.65 to 91.87 on the rebased scale. One day remained, strike 100. The original volatility estimate was 7.83% and the updated annualized EWMA was 65.52%. The standardized log-moneyness input was −17.12. The log volatility ratio was clipped to 1.5.

The upper edges were −0.199, −0.142 and +0.699. After the position constraint, the first two sold everything. Seed 2 sold 0.301 and retained 0.699. On the next 4.55-point drop that inventory cost about 2.88 extra premiums after fees. Its total loss was 12.12 premiums versus 9.24 and 9.22. It did not initiate a new long position. Given zero prior inventory it would have held zero. Replacing the realized volatility feature with the initial estimate still leaves 0.718. This isolates an unusually wide band at an extreme state. It does not establish why the optimizer learned it.

Windows exposed to the 16 January move account for 43.94% of seed 2's exponential weight across all currencies. Removing these windows from all three reduces their scores to 1.348, 1.353 and 1.357, from 1.523, 1.528 and 1.931. This is a diagnostic chosen after observing the loss. The original results include all events. The separate January 15 deletion in [the earlier audit](AUDIT.md) addresses a different date.

[Daily attribution for five worst windows](results/seed_trace.json) · [Band inputs and counterfactuals](results/seed_state.json)

## Historical currency stress

The 12 [Fed H.10 histories](https://www.federalreserve.gov/releases/h10/hist/) must match the parsed input hashes in the prior audit. We reuse their published directions. The reference is now selected by normalized CVaR from 16 rules using past [US excess returns](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The same 6,709 dates and 80,508 overlapping windows are used. The exploratory paired bootstrap draws all currencies together in 60-date blocks. Its target is conditional on the policies and this historical mix.

We freeze target schedules and vary execution, leaving the denominator at the same zero-rate model premium. A delayed order uses the last target, starting flat, without a final rehedge. For domestic and foreign continuous rates d and f, each unit held contributes S(t+1) exp(fΔt) − S(t) exp(dΔt) at the end of the step. We discount gains and payoff, charging one-way costs when each trade occurs. No terminal stock liquidation in the FX experiment, consistent with the existing convention. These rates are scenarios, not historical estimates for each pair.

## B3 option replay

We use [B3 historical quotations](https://www.b3.com.br/pt_br/market-data-e-indices/servicos-de-dados/market-data/historico/mercado-a-vista/cotacoes-historicas/) and the [file layout](https://www.b3.com.br/data/files/C8/F3/08/B4/297BE410F816C9E492D828A8/SeriesHistoricas_Layout.pdf), plus [daily Selic, Banco Central do Brasil series 11](https://dadosabertos.bcb.gov.br/dataset/11-taxa-de-juros---selic). Only aggregate results and input hashes are distributed for this replay.

* Select BOVA11 and traded calls with the same underlying ISIN, quotation factor 1 and B3 market codes 010 and 070. Match symbol, expiration and strike. At the previous close require 10 trades, a positive uncrossed quote, strike within 4% of BOVA11 and 25–42 calendar days remaining at entry. A sensitivity subset requires a prior relative spread of at most 10%.
* Require reported trades and two-sided quotes at entry and exit and valid ETF quotes from the prior signal date through exit. The first pass accepted 2,201 observations but produced nonfinite values because the prior ETF quote was not checked. Applying the same quote rule to that day removes 34 observations for every strategy and scenario. This complete-case filter uses future availability. It may exclude expensive failures to exit. Every contract-date gets equal weight. These are overlapping replays, not a self-financing portfolio of independent trades.
* Sell at the daily best bid and cover at the ask five sessions later. Buy ETF units at ask and sell at bid, including the final unwind. Accrue net cash at daily Selic between sessions. The midpoint version removes spreads on both legs. The lagged version uses ETF signals through the previous session. The same-close alternative is optimistic. Starting volatility uses the prior 21 returns. Prices enter via forward log-moneyness using the prior Selic estimate and approximate time remaining. The frozen policies assume 10 bp for decisions, but cash accounting uses the observed spread instead. They do not use implied volatility or learn on the B3 test.
* Report per-unit P&L in reais, including option premium. The paired sensitivity interval uses 2,000 moving-block draws of 20 observed entry dates per block, grouping all strikes. The sample is short, with repeated exposures. Closing quotes can be stale or asynchronous. There is no depth, queue, early assignment, tax, fee, borrow or market impact model. Actual trading profitability cannot be inferred. This is a five-session closeout study, distinct from the simulated hold to maturity.

## Reproduction

Use Python 3.12 with the development dependencies (our run used torch 2.16.0, pfhedge 0.23.0 and NumPy 1.26.4). Start from the repository root. The default reuses the committed weights. TRAIN=1 regenerates all 60 fits and overwrites the corresponding checkpoints. Use a separate checkout for retraining. Upstream revisions, random generators and hardware can affect reruns. The FX replay aborts on changed H.10 input hashes. The scripts record the US training data hash and B3 input hashes.

```sh
INPUTS=$(mktemp -d)
for year in 2024 2025; do
  curl -fSL "https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A$year.ZIP" -o "$INPUTS/b3$year.zip"
done
curl -fSL 'https://api.bcb.gov.br/dados/serie/bcdata.sgs.11/dados?formato=json&dataInicial=01/01/2024&dataFinal=31/12/2025' -o "$INPUTS/selic.json"
PY=.venv/bin/python scripts/run_followup.sh "$INPUTS"
PYTHONPATH=src .venv/bin/python -m pytest -q
```

[Per-seed weights and losses](models/cvar) · [Merton results](results/cvar_primary.json) · [FX results](results/cvar_fx.json) · [B3 results](results/traded.json)
