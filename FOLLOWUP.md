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

[Paired differences and intervals](README.md#new-study--mean-loss-in-the-worst-5) · [Previous complete-case study](https://github.com/kido-ops/deep-hedging-lab/blob/b486213/FOLLOWUP.md).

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

## Reproduction

Use Python 3.12 with the development dependencies (our run used torch 2.16.0, pfhedge 0.23.0 and NumPy 1.26.4). Start from the repository root. The default reuses the committed weights. TRAIN=1 regenerates all 80 fits and overwrites the corresponding checkpoints. Use a separate checkout for retraining. Upstream revisions, random generators and hardware can affect reruns. The FX replay aborts on changed H.10 input hashes. The scripts record the US training data hash and B3 input hashes.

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
