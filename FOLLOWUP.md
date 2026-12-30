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

**A stronger comparison, exploratory.** On 100,000 other jump paths the fixed band scored 5.6324, a four-parameter band fitted directly to CVaR scored 5.5908 and the two independently trained groups of 20 scored 5.5944 and 5.5957. Savings against the adaptive band were -0.004 [-0.022, +0.014] and -0.005 [-0.023, +0.013] dollars. These intervals resample paths with training held fixed. Two groups cannot establish reliability over repeated training.

The additional simulation uses 30,000 tuning paths (830001) and 100,000 shared test paths (830002). Coordinate search minimizes empirical CVaR around the jump projection d. Buy and sell half-widths are multiplied by (1 + time × (2i/29 − 1)) × (1 + sensitivity × (4d(1−d) − 0.5)). Fitted buy, sell, time and sensitivity were [0.090625, 0.053125, 0.65625, 0.75]. The fixed band is nested. Both rules know the simulation law. This fit targets one scenario while the network trains across conditions.

Seeds 120–139 repeat the wide recipe independently of 100–119. For each group size we split the 40 ordered seeds into disjoint groups and charge costs on net trades. The rows reuse seeds and paths. [All scores](results/challenge.json).

| Networks | Groups | Mean CVaR | Min | Max |
|---:|---:|---:|---:|---:|
| 1 | 40 | 5.6014 | 5.5519 | 5.6660 |
| 2 | 20 | 5.5981 | 5.5577 | 5.6267 |
| 5 | 8 | 5.5959 | 5.5803 | 5.6135 |
| 10 | 4 | 5.5954 | 5.5868 | 5.6028 |
| 20 | 2 | 5.5951 | 5.5944 | 5.5957 |

**BOVA11 transfer.** Each row averages loss components over that strategy’s own 123 worst observations. The mark includes option repricing and ETF gains at midpoints before financing. Financing includes the effect of funding actual spreads. Positive terms increase loss. Amounts in BRL per ETF unit, prior signals and quoted spreads.

| Exit | Rule | Tail dates | Mark | Option spread | ETF spread | Funding | CVaR |
|---|---|---:|---:|---:|---:|---:|---:|
| expiry | delta | 67 | 0.341 | 1.056 | 0.314 | 1.149 | 2.860 |
| expiry | iv | 62 | 0.533 | 1.027 | 0.264 | 1.090 | 2.914 |
| expiry | ww | 55 | 0.094 | 1.019 | 0.574 | 1.301 | 2.988 |
| expiry | ensemble | 72 | 0.189 | 1.224 | 0.320 | 1.196 | 2.928 |
| day 5 target | delta | 93 | 0.768 | 2.651 | 0.147 | 0.275 | 3.842 |
| day 5 target | iv | 92 | 0.732 | 2.651 | 0.148 | 0.278 | 3.809 |
| day 5 target | ww | 87 | 0.927 | 2.593 | 0.130 | 0.245 | 3.895 |
| day 5 target | ensemble | 84 | 0.983 | 2.613 | 0.111 | 0.255 | 3.963 |

[Paired differences and intervals](RESEARCH.md#new-study--mean-loss-in-the-worst-5) · [Previous complete-case study](https://github.com/kido-ops/deep-hedging-lab/blob/b486213/FOLLOWUP.md).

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

* Select BOVA11 and traded calls with the same underlying ISIN, quotation factor 1 and B3 market codes 010 and 070. Match symbol, expiration and strike. At the previous close require 10 trades, a positive uncrossed quote, strike within 4% of BOVA11 and 25–42 calendar days remaining at entry.
* Of 2,640 candidates, 65 lack valid entry quotes. We apply a fixed end-of-file maturity cutoff to both horizons (128 exclusions). All 2,447 admitted trades stay in both replays on 260 entry dates. On day five, 71 lack an eligible exit. Keep hedging until the next valid traded quote or expiry, up to 21 additional sessions. No selection on subsequent liquidity.
* Sell at bid. Repurchase at ask or pay positive intrinsic value using the ETF last price at expiry. This European cash equivalent omits exercise mechanics and early assignment. Close fractional ETF positions at exit. Missing ETF quotes affect 656 windows through maturity including signal days. Use last price for signals and suspend rebalancing until quotes return. Virtual target histories continue. For forced unwinds without quotes (88 short, 207 expiry), use last price with an assumed 1% half-spread. Midpoint scenarios omit spreads. As a sensitivity, trading at that proxy throughout gaps changes expiry CVaR from 2.928 to 2.955 for the network and from 2.860 to 2.932 for delta. WW changes from 2.988 to 2.886, reversing its ranking against the network.
* Signals use actual calendar days from the prior session to expiry divided by 365, including weekends. Annualize trailing 21-return volatility and current daily Selic on 252 sessions. Use flat carry in forward moneyness and realized daily Selic for cash. Same-close signals are optimistic. The network and WW retain their simulation scale and 10 bp input. ETF costs use observed quotes when available.
* Invert the European call midpoint at each signal date with zero distributions and volatility between 1% and 300%. Missing or infeasible prices retain the last usable estimate (initially trailing volatility) for 6,828 of 58,242 prior-close decisions through expiry. Only IV delta uses this extra input.
* These overlapping hypothetical trades have equal weight. Paired moving-block bootstrap uses 2,000 draws of blocks of 20 entry dates with strikes grouped. Intervals are exploratory and unadjusted. Closing quotes may be stale or asynchronous. Depth, queue, taxes, fees, borrow and impact are omitted. Training holds to maturity without final stock liquidation. Transfer changes execution and funding, and the shorter exit adds repricing risk.

## Specialization and transfer

These are post-protocol diagnostics. Seeds 100–104 are the first five wide fits in order. Five new Merton networks use the same architecture and initialization seeds. For each recipe we also train five new bands centered on BS delta using the same four width controls as in the projection experiment. The networks see realized volatility and inventory. The simple rules use delta, time and inventory. Only the separate projection benchmark knows the jump law explicitly.

Each fit uses 600 batches of 512, Adam starting at 0.002 with cosine decay, gradient clipping at 1 and mean loss in the worst 5% after division by the quoted BS premium. Bands use projected parameter bounds after each step. Broad fits sample market and volatility with noisy quotes. Specialists simulate Merton at 20% with the correct quote. Specialization and removal of quote noise are confounded. We average positions separately in each group of five before charging 10 bp on net orders.

Evaluate on 50,000 fresh ATM paths per market at 20%, seeds 840001–840003 in the order Merton, GBM, Heston. Same 30 steps and no terminal unwind as the primary simulation. Report dollars per call before premium. The projection comparison reuses the previously tuned parameters on the new Merton paths. Intervals use 2,000 paired path draws with fixed policies and no multiplicity adjustment. [Full results](results/matched.json) · [Summary](RESEARCH.md#does-specialization-travel)

### Six transfer checks

These exploratory scenarios were first examined during review, after the registered test. The published rerun uses the same six evaluation seeds as that review. The 120,000 paths are separate from the earlier 50,000 per market. No model selection or retraining occurs. See the [table](RESEARCH.md#six-further-transfer-checks) and [machine-readable estimates](results/transfer_stress.json).

* Run `PYTHONPATH=src:scripts python scripts/transfer_stress.py` from the root with the pinned numerical dependencies. The follow-up pipeline also runs this step before exporting the site.
* Use seeds 916000–916005 in table order and checkpoints 100–104 in both groups. Each network uses its own position history. The ensemble averages positions and pays 10 bp on net trades, with no terminal stock liquidation. All options start at the money and run for 30 steps.
* In Merton, change one input at a time from 20% annual total log-return volatility and eight expected jumps per year. The simulator recalculates diffusion volatility as the square root of total variance less the jump contribution. Jump sizes retain their original distribution. At fixed total volatility, changing jump frequency also changes the diffusion component. No filtering by realized jumps occurs.
* Rough Bergomi uses a flat initial variance curve of 0.04, H = 0.1, vol-of-vol parameter 1.9, correlation −0.9 and eight simulation substeps per hedge step. No jumps enter its price process. All hedgers receive the scenario's quoted volatility.
* Compute each group's mean loss before premium over its own 1,000 worst paths. Subtract the specialist score from the generalist score. Recompute both tails for each of 2,000 shared path resamples (bootstrap seed 820027). Report marginal 2.5th and 97.5th percentiles. These intervals omit training variability and multiple-comparison adjustment. Differences in training markets, volatility ranges and quote noise remain confounded.

### Classical comparisons

These are post hoc diagnostics on the six samples above. The checkpoint groups, path seeds, costs, payoff, time grid and treatment of the final position are unchanged. Each row compares a rule with the same five-network Merton specialist ensemble on identical paths. Positive savings mean lower specialist CVaR. Scores and savings use unrounded values before display. Intervals use the same 2,000 paired resamples per scenario, without multiplicity correction across the 19 contrasts.

* Delta and textbook Whalley–Wilmott use the scenario volatility. Rough Bergomi also includes variants using the running realized volatility estimate in `rollout`, initialized at the quote. This is a continuous model, so the Merton projection is omitted.
* For Merton, `targets(s, market)` recomputes the one-step variance-minimizing hedge under the scenario’s true law. The adaptive band uses the four coefficients from `results/challenge.json` without recalibration. Knowing the law is an informational advantage. This tests transfer of the width rule, not optimal calibration in every market.
* Reproduce both sets of results with the same [script](scripts/transfer_stress.py). The extra contrasts do not increase the path count or replicate training.

| Seed | Rule | Rule CVaR | Specialist CVaR | Saving [95%] |
|---|---|---:|---:|---:|
| 916000 | delta | 6.1800 | 5.4447 | +0.7354 [+0.6633, +0.8071] |
| 916000 | ww | 6.0030 | 5.4447 | +0.5584 [+0.4949, +0.6241] |
| 916000 | projection | 5.6382 | 5.4447 | +0.1935 [+0.1522, +0.2320] |
| 916001 | delta | 5.4811 | 5.0068 | +0.4742 [+0.4104, +0.5406] |
| 916001 | ww | 5.3672 | 5.0068 | +0.3603 [+0.3023, +0.4170] |
| 916001 | projection | 5.2210 | 5.0068 | +0.2142 [+0.1775, +0.2527] |
| 916002 | delta | 6.5482 | 5.6276 | +0.9206 [+0.8544, +0.9867] |
| 916002 | ww | 6.3318 | 5.6276 | +0.7042 [+0.6404, +0.7697] |
| 916002 | projection | 5.8099 | 5.6276 | +0.1823 [+0.1398, +0.2218] |
| 916003 | delta | 6.0759 | 5.0368 | +1.0390 [+0.9741, +1.1059] |
| 916003 | ww | 5.6691 | 5.0368 | +0.6322 [+0.5746, +0.6925] |
| 916003 | projection | 5.0770 | 5.0368 | +0.0402 [-0.0042, +0.0837] |
| 916004 | delta | 6.9995 | 6.8286 | +0.1709 [+0.0986, +0.2436] |
| 916004 | ww | 6.9427 | 6.8286 | +0.1140 [+0.0495, +0.1757] |
| 916004 | projection | 6.9397 | 6.8286 | +0.1110 [+0.0660, +0.1563] |
| 916005 | delta | 5.0343 | 4.5297 | +0.5046 [+0.4588, +0.5489] |
| 916005 | ww | 4.9945 | 4.5297 | +0.4648 [+0.4225, +0.5060] |
| 916005 | rv_delta | 5.4201 | 4.5297 | +0.8903 [+0.8343, +0.9456] |
| 916005 | rv_ww | 5.5605 | 4.5297 | +1.0307 [+0.9637, +1.0943] |

### Risk profiles

Run `PYTHONPATH=src:scripts python scripts/risk_profile.py` from the repository root after the fits are available. The [table](RESEARCH.md#trading-costs-and-the-worst-1) reuses these draws. It is a descriptive comparison with no new hypothesis tests or additional independent observations.

| Simulation | Seed | Paths | Worst 5% | Worst 1% |
|---|---:|---:|---:|---:|
| Merton (8 expected jumps/year) | 916000 | 20,000 | 1,000 | 200 |
| Rough Bergomi | 916005 | 20,000 | 1,000 | 200 |
| GBM | 840002 | 50,000 | 2,500 | 500 |
| Heston | 840003 | 50,000 | 2,500 | 500 |

All cases use the 20% scenario input, a short 30-step ATM call, zero rates and a 10 bp proportional fee. Each network group uses seeds 100–104 and trades its mean position. All markets use textbook WW as a reference. Merton also uses the adaptive jump projection with the fitted parameters from [the challenge](results/challenge.json), held fixed on replay. Costs include opening the hedge and subsequent changes in net inventory, with no terminal stock liquidation. Loss equals the call payoff minus stock trading gains plus costs, before receiving a premium. Mean cost is already part of mean loss.

The standard deviation uses the path count as divisor. Each CVaR uses its own highest losses, so the composition of the tail can differ by strategy. Rankings here are point estimates. A lower CVaR can coexist with more dispersed outcomes or higher average cost. The loss in the worst 1% relies on just 200 or 500 paths per strategy. [Replay code](scripts/risk_profile.py) · [Results](results/risk_profile.json)

For both network groups we report benchmark minus network in USD per call for mean loss and CVaR 99%. Each triple contains the observed difference followed by the 2.5th and 97.5th percentiles of 2,000 paired bootstrap differences. Within each market we reset the generator to seed 17523, sample full paths with replacement using common indices across strategies and recompute each strategy’s own tail on every draw. This estimates a difference of tail averages, not the tail of paired differences.

All 20 intervals are exploratory and marginal, without a multiplicity adjustment. We chose these comparisons after seeing the samples. They measure path sampling uncertainty conditional on the simulator, fitted benchmark and trained networks. They do not include uncertainty from fitting or selecting policies. The registered endpoint remains unchanged.

### B3 sensitivity

Unadjusted 95% moving-block intervals in BRL per unit for IV delta minus network CVaR, with prior signals and spreads. The point differences are −0.154 and −0.015. The 20-date case remains the reference. Changing the block length changes the assumed dependence. None of the five is an independent replication.

| Block length | Target day five | Expiry |
|---:|---:|---:|
| 5 | [-0.279, -0.027] | [-0.255, +0.175] |
| 10 | [-0.289, -0.022] | [-0.323, +0.196] |
| 20 | [-0.305, -0.011] | [-0.346, +0.178] |
| 40 | [-0.321, +0.003] | [-0.323, +0.177] |
| 60 | [-0.307, -0.022] | [-0.296, +0.187] |

At the short horizon the network scored 3.373 versus IV delta 3.413 in 2024 and 4.272 versus 4.050 in 2025. These overlapping yearly subsets suggest caution. The panel covers only 260 entry dates. We did not extend the history or add new underlyings.

Forced liquidation sensitivity changes only the ETF half-spread when the exit quote is missing. The final trade has no subsequent funding period. Rankings depend on this cost. Lower is better.

| Horizon | Method | 25 bp | 50 bp | 100 bp | 200 bp |
|---|---|---:|---:|---:|---:|
| Day five target | delta | 3.795 | 3.808 | 3.842 | 3.963 |
| Day five target | iv | 3.761 | 3.773 | 3.809 | 3.942 |
| Day five target | ww | 3.855 | 3.865 | 3.895 | 3.989 |
| Day five target | ensemble | 3.927 | 3.937 | 3.963 | 4.043 |
| Expiry | delta | 2.751 | 2.781 | 2.860 | 3.192 |
| Expiry | iv | 2.834 | 2.856 | 2.914 | 3.213 |
| Expiry | ww | 2.694 | 2.768 | 2.988 | 3.698 |
| Expiry | ensemble | 2.816 | 2.846 | 2.928 | 3.567 |

### Prior-quote liquidity screen

This post hoc check uses the same eligible entries, prior signals, quoted spreads, financing, 1% fallback half-spread and delayed exits as the main replay. Apply 2 × (ask − bid) / (ask + bid) at the previous close, inclusive at the threshold using integer cents. The screen uses no future quote. A tight prior spread does not guarantee a fill. The subsets overlap and can differ in strikes, expiries and market conditions.

For each subset and exit, pool entries equally. Recompute each policy’s worst ceil(5% × entries) losses separately on each of 2,000 paired resamples of 20 consecutive retained entry dates with all strikes grouped (seed 820030). Dates are distinct, not independent. The number of retained dates per block is fixed, so elapsed time can vary. These marginal percentile intervals condition on the fits and omit multiple-comparison adjustment. The 20-date block is a choice, not a guarantee of independence.

Classical minus ensemble CVaR 95% in BRL per unit. Negative values favor the classical rule. Tail counts apply to each strategy in the original subset.

| Exit | Cap | Entries | Dates | Tail | Delta [95% CI] | IV delta [95% CI] | WW [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Day 5 target | all | 2447 | 260 | 123 | -0.121 [-0.254, +0.038] | -0.154 [-0.305, -0.011] | -0.068 [-0.142, +0.039] |
| Day 5 target | 30% | 2179 | 257 | 109 | -0.161 [-0.319, +0.004] | -0.196 [-0.363, -0.029] | -0.072 [-0.142, +0.020] |
| Day 5 target | 20% | 1948 | 257 | 98 | -0.179 [-0.324, -0.008] | -0.220 [-0.371, -0.042] | -0.062 [-0.127, +0.025] |
| Day 5 target | 10% | 1337 | 256 | 67 | -0.285 [-0.443, -0.100] | -0.325 [-0.506, -0.133] | -0.106 [-0.160, -0.055] |
| Expiry | all | 2447 | 260 | 123 | -0.069 [-0.319, +0.078] | -0.015 [-0.346, +0.178] | +0.060 [-0.294, +0.433] |
| Expiry | 30% | 2179 | 257 | 109 | -0.008 [-0.258, +0.120] | +0.115 [-0.298, +0.306] | +0.120 [-0.223, +0.574] |
| Expiry | 20% | 1948 | 257 | 98 | -0.016 [-0.251, +0.110] | +0.120 [-0.283, +0.296] | +0.164 [-0.206, +0.606] |
| Expiry | 10% | 1337 | 256 | 67 | -0.004 [-0.278, +0.126] | +0.133 [-0.284, +0.301] | +0.139 [-0.241, +0.601] |

[Absolute scores](RESEARCH.md#b3-liquidity) · [Full precision](results/traded.json)

### Filtered tail diagnostics

The following tables use the 10% prior option spread cap (1,337 trades across 256 entry dates). The [interactive comparison](https://deep-hedging-lab.vercel.app/tour.html#liquidity) and [aggregates](results/traded.json) include every cutoff. For each exit and screen, only the block length varies across bootstrap runs. The point estimates and trades stay fixed. These are sensitivity checks on the same sample. The 20-date result remains the reference.

Individual 95% intervals for classical minus network CVaR 95% in BRL per ETF unit. Negative favors the classical hedge.

| Exit | Block (entry dates) | Delta | IV delta | WW |
|---|---:|---:|---:|---:|
| Day 5 target | 5 | [-0.421, -0.103] | [-0.476, -0.134] | [-0.169, -0.037] |
| Day 5 target | 10 | [-0.421, -0.100] | [-0.482, -0.134] | [-0.165, -0.038] |
| Day 5 target | 20 | [-0.443, -0.100] | [-0.506, -0.133] | [-0.160, -0.055] |
| Day 5 target | 40 | [-0.444, -0.082] | [-0.533, -0.125] | [-0.163, -0.055] |
| Day 5 target | 60 | [-0.448, -0.125] | [-0.550, -0.162] | [-0.166, -0.065] |
| Expiry | 5 | [-0.183, +0.116] | [-0.154, +0.295] | [-0.200, +0.478] |
| Expiry | 10 | [-0.246, +0.128] | [-0.241, +0.320] | [-0.239, +0.573] |
| Expiry | 20 | [-0.278, +0.126] | [-0.284, +0.301] | [-0.241, +0.601] |
| Expiry | 40 | [-0.235, +0.122] | [-0.266, +0.295] | [-0.224, +0.620] |
| Expiry | 60 | [-0.192, +0.134] | [-0.264, +0.305] | [-0.176, +0.524] |

Rank the filtered trades by total loss separately for each hedge and exit. Average all four components over the same 67 worst observations for that strategy. The mark combines option repricing and ETF trading gains or losses at midpoints. Option spread includes entry and any buyback. ETF spread includes liquidation. Funding is the net financing cost on actual cash balances. Components sum to CVaR before rounding. Differences between components cannot isolate causal effects because tail membership varies. Dates count distinct entry dates in each tail.

| Exit | Policy | Dates | Mark | Option spread | ETF spread | Funding | CVaR |
|---|---|---:|---:|---:|---:|---:|---:|
| Day 5 target | Delta | 48 | 0.506 | 1.832 | 0.157 | 0.290 | 2.785 |
| Day 5 target | IV delta | 50 | 0.400 | 1.910 | 0.153 | 0.282 | 2.745 |
| Day 5 target | WW | 46 | 0.790 | 1.823 | 0.087 | 0.263 | 2.964 |
| Day 5 target | Network | 47 | 0.917 | 1.834 | 0.077 | 0.242 | 3.070 |
| Expiry | Delta | 38 | 0.623 | 0.547 | 0.206 | 1.020 | 2.397 |
| Expiry | IV delta | 34 | 0.767 | 0.550 | 0.196 | 1.021 | 2.534 |
| Expiry | WW | 37 | 0.403 | 0.493 | 0.461 | 1.183 | 2.540 |
| Expiry | Network | 41 | 0.357 | 0.605 | 0.427 | 1.012 | 2.401 |

### Option buyback prices

This exploratory check uses the 10% prior spread cap and day-five target only. Hold entry at bid, hedge trades, ETF costs, funding and actual exit dates fixed. At each buyback subtract zero, half or all of (ask − bid) / 2 from the reference loss. Settlement at expiry has no buyback spread. The terminal adjustment earns no further interest. This differs from the site’s global midpoint switch, which changes entry and ETF execution too.

Re-rank losses separately for each strategy and price on each of 2,000 paired 20-entry-date block draws. Classical minus network CVaR 95% in R$ per unit with marginal 95% intervals. Negative favors the classical rule. No adjustment for multiple comparisons. Price improvements are assumptions, not observed fills.

| Buyback | Delta | IV delta | WW |
|---|---:|---:|---:|
| Ask | −0.285 [−0.443, −0.100] | −0.325 [−0.506, −0.133] | −0.106 [−0.160, −0.055] |
| Halfway | −0.253 [−0.440, −0.032] | −0.307 [−0.517, −0.082] | −0.098 [−0.152, −0.030] |
| Midpoint | −0.188 [−0.418, +0.032] | −0.246 [−0.485, −0.006] | −0.069 [−0.135, +0.009] |

### Midpoint sensitivity

This exploratory follow-up isolates IV delta minus the network for the hypothetical midpoint buyback on the same 1,337 trades (10% prior spread cap, five-session target). The point estimate stays at −0.2461 BRL per ETF unit. The original quoted-ask block grid above is a separate execution scenario.

Individual 95% paired percentile intervals for the CVaR 95% difference. The first column of intervals uses the published 2,000 draws for 20 dates and the review’s 5,000 for each other block. The extended column uses 40,000 draws per block length, including those initial draws.

| Entry dates per block | Initial interval | Extended interval |
|---:|---:|---:|
| 5 | [-0.4404, -0.0418] | [-0.4377, -0.0395] |
| 10 | [-0.4542, -0.0262] | [-0.4551, -0.0292] |
| 20 | [-0.4848, -0.0059] | [-0.4820, -0.0065] |
| 40 | [-0.5203, +0.0090] | [-0.5181, +0.0106] |
| 60 | [-0.5231, -0.0531] | [-0.5264, -0.0523] |

The 20-date upper endpoint is close to zero. Five of the 20 consecutive 2,000-draw batches included zero. This describes bootstrap Monte Carlo variability, not the probability of a trading advantage. Changing block length changes the dependence assumed by the resampling scheme. The 40-date interval includes zero even after increasing the draw count. Comparisons reuse observations and have no multiplicity adjustment.

[Replay code](scripts/b3_options.py) uses one NumPy generator seeded at 820030. It draws 40,000 paired samples for 20 dates, then 5,000 each for 5, 10, 40 and 60 dates in that order, then 35,000 more for each of those four in the same order. Each draw keeps strikes together and reranks both tails. The first 2,000 draws reproduce the original 20-date IV interval. [Full precision](results/traded.json) is under `liquidity.10.midpoint_iv`. Run `PYTHONPATH=src:scripts .venv/bin/python scripts/b3_options.py "$INPUTS"` with the [inputs below](#reproduction) to regenerate the B3 file.

### Expiry concentration

The unit of omission is the contractual expiry date, even for trades repurchased early. Use the prior signal and quoted-spread replay, including delayed exits and the original ETF liquidation assumptions. The midpoint scenarios stay separate. For each screen count distinct strike–expiry pairs across all entries. Repeated entries in a pair share the same expiry.

| Prior spread cap | Entries | Strike–expiry pairs | Expiries |
|---|---:|---:|---:|
| All | 2,447 | 326 | 26 |
| 30% | 2,179 | 313 | 23 |
| 20% | 1,948 | 304 | 23 |
| 10% | 1,337 | 275 | 22 |

For each policy, first count expiry dates among its own worst 5% before any omission. At the 10% cap the network’s 67 worst trades span 17 expiries at the five-session target and 13 at maturity. The two largest counts are 16 (2025-04-17) and 7 (2025-12-19) for the short exit and 20 (2025-03-21) and 18 (2024-07-19) at maturity.

Then remove every strike and entry for a single expiry from the entire screened sample. Keep policies frozen and recompute the mean of the worst ceil(0.05 × remaining entries) losses separately per policy. Restore the sample before each omission. Below, negative differences favor the classical method. Ranges are extrema across omissions in BRL per ETF unit, not confidence intervals.

| Exit · 10% cap | Rule | Original difference | Minimum | Maximum | Negative |
|---|---|---:|---:|---:|---:|
| Day 5 target | Delta | −0.285 | −0.305 | −0.189 | 22/22 |
| Day 5 target | IV delta | −0.325 | −0.348 | −0.224 | 22/22 |
| Day 5 target | WW | −0.106 | −0.121 | −0.088 | 22/22 |
| Expiry | Delta | −0.004 | −0.103 | +0.047 | 16/22 |
| Expiry | IV delta | +0.133 | −0.151 | +0.181 | 1/22 |
| Expiry | WW | +0.139 | −0.161 | +0.200 | 1/22 |

The samples overlap heavily. This exploratory check does not address dependence across expiries or provide independent replications. [Aggregate results](results/traded.json) under `liquidity` and `expiry_liquidity` → cap → `expiry_check.rows` store original tail counts and recomputed scores for each omitted date. The [B3 replay](scripts/b3_options.py) generates both.

### Computation and uncertainty

One local CPU thread, Apple Silicon, 512 simulated paths × 30 steps. Median milliseconds per batch after warmup (seven repeats, three for projection). Delta 1.86, WW 4.54, one network 4.41, five 22.01, twenty 96.46. Building the projection grid and looking up targets took 1,367.81 ms. Applying the adaptive band to prepared targets took 0.47 ms. A cached grid changes the comparison. This measures batch computation only. [Machine record](results/timing.json)

The original tour now resamples the relative saving itself. Each draw uses shared path indices and recomputes both the classical score and the three-seed mean. The 95% bars are marginal percentile intervals. Holm labels still refer to the original absolute contrasts. In particular, an unadjusted interval can exclude zero while a Holm test fails. These describe finite samples under the original entropic score. [Ratios](results/tour_ratios.json)

## Reproduction

The recorded [macOS arm64 dependency versions](requirements-macos-arm64.txt) cover the numerical runs on Python 3.12.16. Install with `python -m pip install -r requirements-macos-arm64.txt` then `python -m pip install --no-deps -e .`. Optional symbolic search requires its own extras. Run `PYTHONPATH=src:scripts python scripts/timing.py` separately for machine-specific timings.

Use Python 3.12 with the development dependencies (our run used torch 2.16.0, pfhedge 0.23.0 and NumPy 1.26.4). Start from the repository root. The default reuses the committed weights. TRAIN=1 regenerates the 85 neural checkpoints (40 broad, 40 fine-tuned and five specialist) plus ten classical delta bands and overwrites the corresponding checkpoints. Use a separate checkout for retraining. Upstream revisions, random generators and hardware can affect reruns. The FX replay aborts on changed H.10 input hashes. The scripts record the US training data hash and B3 input hashes.

```sh
# Download the inputs once. Keep this shell open for the commands below.
INPUTS=$(mktemp -d)
for year in 2024 2025; do
  curl -fSL "https://bvmf.bmfbovespa.com.br/InstDados/SerHist/COTAHIST_A$year.ZIP" -o "$INPUTS/b3$year.zip"
done
curl -fSL 'https://api.bcb.gov.br/dados/serie/bcdata.sgs.11/dados?formato=json&dataInicial=01/01/2024&dataFinal=31/12/2025' -o "$INPUTS/selic.json"
```

Choose one command in the same shell after [environment setup](RESEARCH.md#reproduce).

```sh
scripts/run_followup.sh "$INPUTS"          # replay from saved weights
# TRAIN=1 scripts/run_followup.sh "$INPUTS"  # alternative, retrain and replay
```

Check the replay against the exported data and run tests.

```sh
.venv/bin/python scripts/check_followup.py
PYTHONPATH=src .venv/bin/python -m pytest -q
```

[Per-seed weights and losses](models/cvar) · [Merton results](results/cvar_primary.json) · [FX results](results/cvar_fx.json) · [B3 results](results/traded.json)
