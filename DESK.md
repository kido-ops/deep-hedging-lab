# Portfolio desk

This is an exploratory simulation separate from the registered single-call study. The hedge experiment uses simulated order flow and a synthetic volatility surface. Separate B3 studies calibrate surfaces and replay historical spreads. The static interface reads [the generated snapshot](site/data/desk.json). It switches among existing runs and recomputes the stress panel for edited quantities. Editing the stress panel leaves the policy study fixed.

## Build and run

Use Python 3.12, a C++17 compiler and Python development headers on macOS or Linux. Node.js is needed by the original parity tests. The native module uses the pybind11 headers distributed with PyTorch. Run from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python scripts/build_desk.py
.venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python scripts/desk_study.py
PYTHONPATH=src .venv/bin/python scripts/desk_transfer.py
PYTHONPATH=src:scripts .venv/bin/python scripts/desk_ablation.py
PYTHONPATH=src:scripts .venv/bin/python scripts/desk_scaled.py
PYTHONPATH=src:scripts .venv/bin/python scripts/desk_budget.py
PYTHONPATH=src:scripts .venv/bin/python scripts/desk_retest.py
PYTHONPATH=src:scripts .venv/bin/python scripts/desk_retrain.py
PYTHONPATH=src:scripts .venv/bin/python scripts/desk_pipeline.py
.venv/bin/python scripts/serve.py
```

Open http://localhost:5217/desk.html. The site works from the checked-in snapshot even without compiling. Without a native build, pytest skips the desk module. CI builds it before testing. The three study scripts regenerate desk.json, transfer_books.json and ablation.json under site/data. The first two snapshots each contain 20 fits outside the original inventory of .pt checkpoints. The ablation exports scores only. Timings and memory are hardware-dependent.

## Experiment

Initial spot 100, USD, zero interest and dividends. Hold −100 calls K100 and +50 calls K105 with 30 sessions left, −80 puts K95 with 60 and +30 puts K90 with 90. Units have multiplier one. These are existing positions. Measure changes in marked value over ten sessions, trading hedge assets at times 0–9 and attempting liquidation at time 10 and marking residual calls at mid. The underlying option portfolio remains marked. There is no option-entry fee on that existing portfolio.

Loss = initial book value − final book value − cumulative gains on hedge holdings + execution costs. The Greeks are frozen-IV Black–Scholes partial derivatives. Vega on the page is per one percentage point. The initial stress reprices each leg at five spot levels and three parallel volatility shocks with strike fixed. It excludes hedge trades, passage of time and financing.

### Market dynamics and surface

[native/desk.cpp](native/desk.cpp) takes four shocks per step, supplied by NumPy. Spot has zero drift in levels. Use 250 sessions per year. GBM uses 20% volatility. Merton has eight jumps/year, log jumps N(−0.02, 0.04²), a compensated drift and 0.024 annual diffusion variance. Heston uses full-truncation Euler with log spot, initial and long-run variance 0.04, reversion 4, vol of variance 0.45 and correlation −0.7. This is a separate discretization from the original study. Variance is observable in this simulation.

[market.py](src/dhlab/desk/market.py) generates 77 synthetic quotes on seven tenors and eleven strikes. For each maturity fit raw SVI total variance w(k) = a + b[ρ(k−m) + √((k−m)²+σ²)] with k = log(K/S). Search over m and σ, solving linear least squares for a, bρ and b. Reject invalid slopes and nonpositive minimum variance. Interpolate linearly in total variance between expiries. Check initial calendar monotonicity, call slopes in [−1,0] and convexity at 71 strikes and 111 tenors. Passing a finite grid does not ensure global or dynamic arbitrage freedom.

Sticky strike uses initial spot for the surface coordinate. Sticky moneyness updates it each step. Heston also scales the smile by 1 + (√v − 0.2) exp(−3T)/0.2, clipped to [0.5,2]. This repricing convention is deliberately stylized. The marked options need not be martingales under these dynamics. Reported P&L cannot establish tradable alpha.

### Policies and selection

[study.py](src/dhlab/desk/study.py) evaluates 19 policies. Separate delta orders trade on each side without crossing internally. Net delta aggregates the signed position. The 11 constant-width bands project the current stock holding into a region around net delta. An alternative uses the underlying and a 60-day K100 call to offset vega first, then delta. It caps option units at 80. Aggregate stock hedges are bounded at 200 shares. Delta plus vega has an extra instrument, so performance differences cannot isolate algorithm quality.

The joint neural hedge is a separate 7–24–2 tanh network. It observes current spot, volatility state, portfolio delta, gamma, vega, remaining horizon and its previous stock position. It chooses a bounded center shift and half-width, then projects inventory into the band. Each fit uses 4,096 paths per model, 300 Adam steps of 512 paths, top 26 losses per batch, learning rate 0.004 and clipped gradients. It trains at depth 40 with sticky moneyness. Other depths and conventions are transfer checks.

For GBM, Merton and Heston in order, use seeds 82000–82002 for validation and 83000–83002 for testing. Reuse innovations across conventions and policies within a split. For each market, smile and depth, remove dominated policies on 5,000 validation paths. Among feasible policies minimize CVaR 95% subject to mean hedge cost at most the budget, breaking ties by cost. No mixing or interpolation between policies. Test separately on 20,000 paths, taking the worst 1,000 for each strategy. Realized mean cost may exceed the budget. This is a finite menu with no adjusted inference and no claim of a global optimum.

### Added controls and uncertainty

The [earlier snapshot](https://github.com/kido-ops/deep-hedging-lab/tree/2147d88) used one fit. This revision replaces only the exploratory desk. The single-call experiments retain their original samples. The desk uses a new validation and test split after inspecting the previous study.

* Linear targets −a × book delta + b × narrow ramp, clipped to ±200. Select a from 0.60 to 1.40 in steps of 0.05 and b from −16 to +16 in steps of two shares by validation CVaR per market, depth and smile. A nonzero intercept introduces directional exposure. The market label is known to the tuner.
* Linear band scales its radius by the same narrow ramp, holds the fitted centre rule fixed and searches the same 11 positive widths as the delta bands. In a preliminary validation run allowing zero, all 18 settings chose zero. Zero remains available as Linear. The separate band entry shows the best strictly positive width. This is a two-stage search.
* Smile delta uses the central difference of full marks at spot ±0.01 with volatility state fixed. Sticky strike gives a numerical control against frozen-IV delta. Heston variance shocks remain unhedged.
* Cross five initialization seeds (320–324) with four data and minibatch seeds (340–343). Path seed = 10000 + 10 × data seed + market index starting at zero. Average the 20 positions before execution. Individual scores, descriptive SD, marginal seed means and a 5,000-draw crossed bootstrap of the mean individual CVaR appear under `fits` and `training`. Resample both axes independently with replacement on fixed test paths. With only four data seeds this is a sensitivity check. It does not estimate uncertainty of the ensemble.
* For each paired gap, resample whole paths with replacement 1,000 times and rerank losses separately. Report 2.5% and 97.5% percentiles for comparator minus ensemble. These pointwise intervals condition on training and validation, without multiplicity correction.
* Reuse the original book’s linear coefficients, band widths and network weights without refitting on short straddle, iron condor, calendar, butterfly, half-size and double-size books. See `books` for positions and `transfer` for results. Seeds 84000–84002, 20,000 paths per market shared across books, depth 40 and sticky moneyness. Two checks vary scale only. This measures transfer from one training portfolio.

### What failed on transfer?

In the [previous version](https://github.com/kido-ops/deep-hedging-lab/tree/5728a85), a millionth of the base book could trigger a 1.57-share opening position in the single-book model. Let E = |delta|/100 + |gamma|/10 + |vega|/1500 using vega per unit volatility. Both models multiply the centre correction and band radius by min(1, E / threshold). The original model uses a narrow transition with threshold 0.1 and the generalist uses 1.0. The linear intercept and its band radius use the narrow transition. These fixed heuristic thresholds ensure continuity even with prior inventory. They do not guarantee proportional positions at every size. Three zero Greeks do not rule out higher-order risk.

At one millionth scale the Merton opening positions are now 0.000046 shares (single-book), −0.000167 (linear) and 0.000019 (generalist). They vanish at zero. All desk scores were regenerated, including the original transfer sample. The original name refers to the single-book architecture with the updated guard.

On the original transfer paths, the single-book ensemble lost more than an unhedged portfolio in six cases. These were identified after inspecting results. CVaR gaps below are unhedged minus ensemble, with 1,000 paired draws. Negative favors staying flat.

| Market | Book | No hedge | Net delta | Original | Gap [95% interval] |
|---|---|---:|---:|---:|---:|
| GBM | Calendar | 56.26 | 18.03 | 63.90 | -7.64 [-8.28, -6.98] |
| GBM | Butterfly | 20.89 | 5.80 | 22.19 | -1.30 [-1.82, -0.74] |
| Merton | Calendar | 69.68 | 52.63 | 93.43 | -23.75 [-25.26, -22.17] |
| Merton | Butterfly | 23.88 | 18.73 | 35.57 | -11.68 [-12.66, -10.71] |
| Heston | Calendar | 56.61 | 18.06 | 66.68 | -10.07 [-10.88, -9.24] |
| Heston | Butterfly | 19.73 | 9.60 | 28.93 | -9.20 [-9.78, -8.63] |

[Transfer script](scripts/desk_transfer.py) verifies the original risk numbers against the saved snapshot. Then it compares both ensembles on seeds 94000–94002 and repeats with all option quantities negated on seeds 95000–95002. These two samples already appeared in an exploratory review. Different paths mean changes across samples cannot isolate the effect of reversing signs. Depth 40, sticky moneyness, 20,000 paths per market shared across books. The [export](site/data/transfer_books.json) includes all three samples, mean trading costs, all scores, paired intervals and generalist weights. Interval seeds equal the sample seed plus 100. These are exploratory, conditional on fits.

The generalist crosses the same five initialization seeds and four data seeds. Each data seed generates one empty book and seven each of single options, verticals and opposite-side two-strike positions. Positions have signed sizes 25, 55 or 90. No test book is used for training. Each book gets 512 paths per market with seed 200000 + 1000 × data seed + 100 × market index + book index. Each of 300 Adam steps samples a book and market uniformly and resamples 512 paths from that group. The generalist scales the band radius and centre correction by min(1, |delta|/100 + |gamma|/10 + |vega|/1500), using vega per unit of volatility. This is a heuristic. Changing the guard, training mix and batching together prevents attributing results to one change.

### Matched training study

[Script](scripts/desk_ablation.py) · [Aggregate scores](site/data/ablation.json)

Cross one training composition versus varied books with a narrow versus broad exposure transition. Each cell has 20 fits with the same five initializations and four data seeds, using identical market shocks and minibatch indices. The single-book arm replaces each of the 21 nonempty training slots by the original book. Both arms include one empty slot. Each fit uses 33,792 paths (22 × 512 × 3) and 300 Adam updates of 512 draws from one market and slot per update. The broad mixed arm reproduces the generalist recipe. The matched single-book arms use this same budget and batching instead of the original 12,288-path recipe.

Average positions across fits before trading. Compare 20,000 test paths per market, seeds 96000–96002, shared across six standard books, depth 40 and sticky moneyness. Lower CVaR is better. Counts compare point estimates on shared paths, without inference about independent trials. The four cells isolate training mix at each ramp and ramp at each mix. No test scores select a model.

| Change at fixed budget | Lower CVaR (GBM / Merton / Heston) | Lower mean cost |
|---|---|---:|
| Single to mixed, narrow | 5 / 5 / 5 | 9/18 |
| Single to mixed, broad | 5 / 5 / 5 | 8/18 |
| Narrow to broad, single | 4 / 6 / 6 | 8/18 |
| Narrow to broad, mixed | 3 / 5 / 6 | 3/18 |

Each market has six books. For mixed training, widening the transition reduced tail loss in 14 of 18 cases but lowered cost in just three. The controls indicate that both changes can help, with different costs. The study does not establish the best threshold or measure training uncertainty.

#### Magnitudes and paired uncertainty

[Effects and scores](site/data/effects.json) · [Resampling code](src/dhlab/desk/inference.py). For each comparison compute 100 × (1 − new CVaR / reference CVaR). A positive number favors the change. Draw 1,000 bootstrap samples of whole paths with replacement and recompute each tail. Within each market the same indices apply to all books and training choices, with independent streams across markets (126000–126002). Each draw also recomputes the median of 18 percentage reductions. Percentiles 2.5 and 97.5 are pointwise, conditional on fitted networks and these fixed books. They omit retraining, model selection and uncertainty about other markets. Worst cases are selected descriptively.

| Change | Median reduction [95% interval] | Worst reduction | Market and book |
|---|---:|---:|---|
| Vary books, narrow | 16.86% [15.91, 17.83] | −10.38% | Heston, double size |
| Vary books, broad | 12.88% [12.03, 13.63] | −11.33% | GBM, short straddle |
| Widen ramp, single | 5.00% [4.76, 5.40] | −1.03% | GBM, double size |
| Widen ramp, mixed | 2.13% [1.78, 2.35] | −5.13% | Merton, butterfly |

### Per-book delta

[Calibration script](scripts/desk_scaled.py) · [All 36 scores, multipliers and intervals](site/data/scaled.json). This reproduces the exploratory audit on seeds 97000–97002 (5,000 validation paths) and 98000–98002 (20,000 test paths). For each book, direction and market, minimize validation CVaR over 21 multiples of the net delta from 0.50 to 1.50 by 0.05, breaking ties toward the smaller multiplier. Clip at ±200 shares. Use no intercept, depth 40 and sticky moneyness. Evaluate the selected coefficient and frozen generalist on common test shocks. Both signs now share paths, unlike the earlier transfer comparison. Only the multiplier receives scenario-specific tuning. This comparison asks what a calibrated alternative can achieve if the user can simulate each book before trading.

| Generalist wins against scaled delta | GBM | Merton | Heston | Total |
|---|---:|---:|---:|---:|
| Lower CVaR, standard | 1 | 4 | 4 | 9/18 |
| Lower CVaR, reversed | 1 | 1 | 2 | 4/18 |
| Lower cost, standard | 6 | 3 | 4 | 13/18 |
| Lower cost, reversed | 6 | 6 | 5 | 17/18 |

The export includes unadjusted percentile intervals on scaled minus generalist CVaR from 1,000 paired test draws (128000–128002), conditioning on the chosen multiplier and weights. Two of 36 intervals cross zero. Counts use point estimates. These shared-path comparisons are dependent and reuse previously reviewed simulations.

### Historical call spread replay

[Code](scripts/desk_history.py) · [Results and input hashes](site/data/desk_history.json). After [downloading the B3 and Selic inputs](FOLLOWUP.md#reproduction), run `PYTHONPATH=src:scripts .venv/bin/python scripts/desk_history.py "$INPUTS"`. This exploratory 2024–25 test uses the 20 frozen generalists, separate from the registered single-call study. It reuses previously examined dates.

* Screen 455 ETF sessions after a 22-session warm-up and reserving 24 sessions at the end. Pick at most one vertical spread per day from prior-session quotes. Require 10–24 sessions to a common expiry, at least five trades per leg, positive two-sided quotes, relative spread ≤30%, lower strike within 2% of ETF midpoint and width 1–5% of spot. Rank by distance to 15 sessions, then to ATM, then to 3% width, with deterministic contract tie-breaking. Of 325 signals, three lacked entry quotes.
* Sell 100 lower-strike units at bid and buy 100 higher-strike units at ask. Rebalance fractional ETF shares on sessions 0–9 at the displayed sides. Both strategies use information through the previous close. Normalize spot to 100 at the signal before entry. Use 21-return ETF volatility annualized at 252 and clipped to 5–60% as the volatility state. Estimate each leg’s IV from the midpoint using a European approximation, zero distributions, session time and that day's annualized Selic. Carry the last valid IV or initialize from trailing volatility (121 fallbacks across 6,440 leg decisions). Compute Greeks on normalized prices and discounted strikes. No surface fit enters this test.
* Accrue signed cash using realized daily Selic. The ETF midpoint falls back to the last trade. Suspend ETF trades on missing quotes, feeding the unchanged, executed ETF holding to all 20 networks at their next decision, and force ETF close at session 10 with a 1% half-spread fallback. There were 100 unavailable ETF quote observations including exits across overlapping windows. Close both calls on opposite sides at session 10 or the first later two-sided session. Remaining options after day 10 have no ETF hedge. At expiry approximate cash settlement using ETF close. Of 322 entries, 37 had delayed exits and 43 reached expiry including scheduled expiries. No queue, fees beyond spreads, stock borrow, early exercise, quote synchronization or guaranteed fills.
* Report nominal BRL losses per 100-unit spread. Each CVaR averages 17 worst observations. Use a moving-block bootstrap by drawing consecutive eligible session indices, retaining empty dates and matching positions across policies. Each of 2,000 draws concatenates blocks to the calendar length and recomputes both tails. The 322 entries overlap and span only 24 expiries. Pointwise intervals condition on this sample, the execution proxy and training.

| Hedge | CVaR 95% | Mean loss | Mean ETF spread cost |
|---|---:|---:|---:|
| None | 423.49 | 36.04 | 0.00 |
| Delta | 290.22 | 46.22 | 4.64 |
| Generalist | 286.98 | 45.42 | 4.59 |

Delta minus generalist is R$3.24. The 95% intervals are [−2.45, 8.65], [−2.83, 8.86], [−3.63, 6.98] and [−3.76, 5.90] for blocks of 10, 20, 40 and 60 sessions. Both hedges increased mean loss versus no hedge.

The previous replay averaged 20 independently evolving virtual targets (R$3.1086 gap). Sharing the mean virtual position gives R$3.2413. Feeding back the shared executed holding changes 36 entry losses and gives R$3.2378. We average network proposals before each fill. Simulated transfer panels retain their original independent virtual policies.

Rounding both hedges to whole ETF units before fills gives R$3.48. Keeping the 285 on-time exits gives R$2.84, a hindsight diagnostic. Tails overlap on 16 trades. Omitting each of 24 expiries in turn and re-ranking losses yields R$1.22 to R$4.21. These sensitivity checks use the full replay as their starting point.

#### Expanding calibration

Starting 2024-06-24, each decision uses all earlier spreads closed strictly before the entry session, with at least 60 required. Minimize historical CVaR over multipliers 0.5–1.5 by 0.1 or half-widths 0, 1, 2, 4, 8 ETF units or their Cartesian product. Clamp the held position into the band around scaled delta when quotes permit. The code breaks ties in grid order. No parameter is fitted on open trades. The 257 common entries have 13 observations per tail. Gaps subtract the generalist. Block intervals resample realized results and hold the sequence of fitted rules fixed.

| Policy | CVaR (BRL) | Mean loss | ETF cost | 95% gap interval, 20 sessions |
|---|---:|---:|---:|---:|
| Delta | 301.97 | 49.13 | 4.69 | −4.15 to 9.77 |
| Scaled | 328.15 | 57.73 | 6.33 | −10.30 to 93.01 |
| Band | 301.76 | 48.63 | 4.42 | −5.21 to 8.19 |
| Combined | 321.10 | 57.45 | 6.09 | −25.97 to 90.93 |
| Generalist | 298.42 | 48.44 | 4.64 | Reference |

#### Calibration history

[Selection code](src/dhlab/desk/calibration.py) · [All intervals](site/data/desk_history.json). Increasing the minimum history delays the first evaluation. Each fit still uses every eligible closed entry. At 60 trades, only three observations define the calibration tail for a search over 55 combinations. The estimates are sensitive to a few losses.

| Minimum closed | First entry | Test size | Delta | Scaled | Band | Combined | Network |
|---|---|---:|---:|---:|---:|---:|---:|
| 60 | 2024-06-24 | 257 | 301.97 | 328.15 | 301.76 | 321.10 | 298.42 |
| 100 | 2024-09-16 | 217 | 305.73 | 342.17 | 305.49 | 333.73 | 303.28 |
| 150 | 2024-12-23 | 163 | 336.90 | 358.84 | 337.27 | 348.70 | 334.91 |
| 200 | 2025-04-09 | 113 | 372.23 | 366.68 | 373.58 | 350.38 | 369.17 |

To isolate history length, take the last N eligible spreads in entry order at each fit and evaluate all windows on the same 113 entries from April 9, 2025. Both tables show CVaR in BRL per spread. The common test tail has only six observations.

| Window | Delta | Scaled | Band | Combined | Network |
|---|---:|---:|---:|---:|---:|
| 60 | 372.23 | 340.93 | 380.27 | 334.93 | 369.17 |
| 100 | 372.23 | 366.68 | 382.46 | 369.51 | 369.17 |
| 150 | 372.23 | 377.26 | 373.61 | 369.16 | 369.17 |
| 200 | 372.23 | 377.26 | 370.54 | 374.57 | 369.17 |

All four gap intervals include zero for every history and block length (10, 20, 40, 60). The bootstrap holds the realized sequence of selected rules fixed. Longer blocks yield few distinct chunks on this short span.

#### Empirical CVaR conventions

For the 322 spreads, 5% corresponds to 16.1 trades. The desk rounds up using [tail](src/dhlab/desk/study.py). The earlier [metrics bootstrap statistic](src/dhlab/metrics.py) uses the integer part with a minimum of one. The fractional check adds 10% of the 17th worst loss to the worst 16 and divides by 16.1. The comparison below uses identical losses and preserves each original experiment. At multiples of 20 observations all three definitions coincide.

| Tail size | Delta | Network | Gap in BRL |
|---|---:|---:|---:|
| 16 | 298.04 | 294.96 | 3.08 |
| 16.1 | 297.21 | 294.12 | 3.10 |
| 17 | 290.22 | 286.98 | 3.24 |

### Shared cost limits

[Code](scripts/desk_budget.py) · [Results](site/data/budget.json). For each market, book and sign, both policies resize fixed target paths by 0 to 1.5 in steps of 0.05, clipped to ±200. Select minimum net CVaR under the same mean cost cap on 5,000 validation paths. Zero size guarantees feasibility. Freeze sizes on 20,000 fresh paths. Seeds 84000 and 85000 plus market index. Depth 40. Each market shares shocks across books and signs. The 1,000 paired percentile draws hold fits and sizes fixed. Caps constrain validation means only.

| Cap vs validation delta | Lower generalist CVaR / 36 | Delta overruns | Generalist overruns | Intervals including zero |
|---|---:|---:|---:|---:|
| 50% | 29 | 20 | 1 | 3 |
| 75% | 30 | 16 | 2 | 0 |
| 100% | 22 | 15 | 0 | 2 |

[Band search](src/dhlab/desk/budget.py) adds 12 half-widths (0, 1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64 shares) for each of the 31 delta multipliers. The half-width shrinks near zero exposure using the same ramp as the linear rule. Clamp the previous holding around scaled delta, then enforce ±200 shares. Select among 372 settings on the same validation paths. This gives the classical rule more tuning choices than the 31 network sizes. Width zero is eligible. At each budget resample identical path indices for all three policies and rerank each tail. Positive gaps favor the network.

| Cap | Network wins vs band search | Median gap USD | Intervals favoring net / band / neither | Band overruns |
|---|---:|---:|---:|---:|
| 50% | 5/36 | −2.14 | 4 / 27 / 5 | 9 |
| 75% | 22/36 | +0.21 | 18 / 14 / 4 | 7 |
| 100% | 19/36 | +0.08 | 18 / 14 / 4 | 11 |

This exploratory extension reuses the budget test paths after inspecting the scaled-delta results. Intervals are pointwise, conditional on calibration and training, without multiplicity correction. The 108 comparisons share paths and budgets. Tight spending limits alone do not establish a neural advantage.

Both sides can resize here. The earlier one-sided calibration uses different test paths. The change in win counts cannot be attributed solely to the cap.

### Frozen policy retest

[Reproduction script](scripts/desk_retest.py) · [Original selections](site/data/budget.json) · [Retest scores](site/data/retest.json) · [Interactive comparison](https://deep-hedging-lab.vercel.app/desk.html#budgets)

The retest reproduces the post-review audit. Keep the published weights, multipliers, half-widths, cost limits, depth and marking convention fixed. Draw 20,000 fresh paths for each of GBM, Merton and Heston using seeds 362901, 362902 and 362903 respectively. The six books, two signs and three caps share the same market paths. This checks sensitivity to simulated shocks conditional on the original settings. It supplies neither a new training sample nor prospective market evidence. The original paired intervals apply only to the first sample.

| Cap | Network CVaR wins vs scaled delta, original → retest | Network wins vs optional band, original → retest | Winners changed vs optional band | Median rule minus net CVaR in USD, original → retest |
|---|---:|---:|---:|---:|
| 50% | 29 → 31 | 5 → 6 | 3 | −2.14 → −2.11 |
| 75% | 30 → 30 | 22 → 19 | 3 | +0.21 → +0.07 |
| 100% | 22 → 22 | 19 → 21 | 4 | +0.08 → +0.08 |

Across budgets the network won 46 of 108 risk comparisons against the optional band in each sample. Width zero recovers scaled delta. A positive width permits skipping a trade and can shrink with exposure. Counts describe the selected width parameter.

| Cap | Positive / zero settings | Classical CVaR wins at positive / zero width, original | Same split, retest |
|---|---:|---:|---:|
| 50% | 27 / 9 | 26 / 5 | 27 / 3 |
| 75% | 25 / 11 | 10 / 4 | 13 / 4 |
| 100% | 9 / 27 | 5 / 12 | 3 / 12 |

#### Repeated settings across budgets

The 108 budget comparisons cover three markets, six books, two directions and three caps. For the optional band versus the network, **104 configurations are distinct** when we group by market, book, direction, delta multiplier, band half-width and network multiplier, leaving out the cap.

In four standard Merton books, raising the cap from 75% to 100% left both policies unchanged. The table gives the settings selected at both limits.

| Book | Delta multiplier | Maximum half-width (shares) | Network multiplier |
|---|---:|---:|---:|
| Iron condor | 0.90 | 1 | 0.85 |
| Butterfly | 1.10 | 1 | 0.90 |
| Half size | 0.75 | 0 | 0.85 |
| Double size | 0.75 | 0 | 0.80 |

Within each sample, the two caps produced identical CVaR and mean cost for each policy in these four books. We retain both rows to show what changing the budget did. The 46/108 network wins count budget scenarios. Shared paths within markets also make the 104 distinct configurations statistically dependent. This count applies only to the optional-band comparison.

#### Counting each configuration once

As a sensitivity check, we keep the 75% row and drop the identical 100% row for each of the four pairs above. Keeping the higher cap instead gives the same scores. We use the original selection keys in both samples and leave all per-budget results unchanged. This changes the weight of repeated policies without refitting them.

| Counting method | Network CVaR wins in each sample | Rule CVaR wins in each sample | Winner changes on retest |
|---|---:|---:|---:|
| All 108 scenarios | 46 (42.59%) | 62 | 10 |
| 104 distinct configurations | 42 (40.38%) | 62 | 10 |

The network had lower tail loss in all four removed rows in both samples. Counting each configuration once lowers its win rate by 2.21 percentage points. The classical rule still wins more often on CVaR, while the network more often reduces **both** CVaR and mean trading cost. The table below counts strict improvements on both measures using unrounded values.

| Sample | Cases | Network lower on both | Rule lower on both | Trade-off |
|---|---:|---:|---:|---:|
| Original | 108 | 29 | 12 | 67 |
| Original | 104 | 27 | 12 | 65 |
| Retest | 108 | 31 | 14 | 63 |
| Retest | 104 | 29 | 14 | 61 |

The ten reversals remain the same because none of the repeated pairs changed winner. The 104 configurations still share shocks within markets. These descriptive counts do not estimate a probability of winning on a new portfolio. To reproduce the counts using the published [original](site/data/budget.json) and [retest](site/data/retest.json) after building the native module, run `python -m pytest tests/test_desk.py -k "budget_sensitivity or repeated_budget_settings"`.

#### What changed in the retest?

We matched market, book, position direction and budget across [original results](site/data/budget.json) and [retest](site/data/retest.json). These two diagnostics were chosen after inspecting the results.

**Target size.** Among cases with `Band.width > 0`, compare the fitted multiplier `Band.a` with `Delta.a` at the same validation spending limit. All 61 selected a larger multiplier with the band. The medians use that same subset on both sides.

| Limit | Positive widths | Larger multiplier | Median without band | Median with band |
|---|---:|---:|---:|---:|
| 50% | 27 | 27 | 0.50 | 1.00 |
| 75% | 25 | 25 | 0.75 | 1.00 |
| 100% | 9 | 9 | 1.00 | 1.10 |

Skipping small trades may leave room for a larger hedge target. Width and multiplier were selected jointly, so this comparison cannot isolate the effect of width. Holdings depend on the previous position and the band boundaries.

**Ranking stability.** Compute rule CVaR minus network CVaR on each sample using unrounded scores. A change means the two gaps have opposite signs. Group cases by whether the original pointwise paired 95% interval (`bandGap`) included zero.

| Limit | Included zero | Changes in that group | Excluded zero | Changes in that group |
|---|---:|---:|---:|---:|
| 50% | 5 | 3 | 31 | 0 |
| 75% | 4 | 3 | 32 | 0 |
| 100% | 4 | 4 | 32 | 0 |
| Total | 13 | 10 | 95 | 0 |

Three of the 13 uncertain rankings stayed the same. All 95 intervals excluding zero retained their direction. A single retest with shared paths and frozen policies cannot establish 95% coverage or predict stability after retraining. [Automated checks](tests/test_desk.py) verify both diagnostics by budget.

#### Pareto comparison

Compare net CVaR and realized mean trading cost on unrounded values. Positive differences (classical minus network) on both measures favor the network, two negative differences favor the classical rule, and opposite signs indicate a trade-off. Neither sample has exact ties. CVaR already includes cost. These counts summarize point estimates without adding costs a second time or testing joint significance.

| Cap | Classical lower on both, original → retest | Network lower on both | Trade-off |
|---|---:|---:|---:|
| 50% | 7 → 8 | 4 → 6 | 25 → 22 |
| 75% | 4 → 5 | 11 → 9 | 21 → 22 |
| 100% | 1 → 1 | 14 → 16 | 21 → 19 |

### Repeated training

[Code](scripts/desk_retrain.py) · [Results](site/data/retrain.json). Train six independent ensembles of 20 generalists with initialization seeds 72000–72119 and training sample seeds offset by 1000. Each group trades separately on the same 4,096 paths per market across six standard books. Compute delta CVaR minus each group’s CVaR, then average gaps. In 1,000 draws, resample whole paths together for every group and delta, rerank tails and compare the path-only interval with a crossed bootstrap that also resamples six whole ensembles with replacement. Groups share the same path draw. This estimates uncertainty in the mean across retrainings. Six groups give limited resolution for training variability.

Against ordinary delta the generalist wins all six runs for 12 standard cases, loses all six for five cases and changes rank only for the Heston calendar. Mean gap −$0.36, path-only interval [−0.84, 0.16], joint interval [−1.10, 0.33]. All new comparisons are exploratory with pointwise intervals.

### Matching and execution

[execution.py](src/dhlab/desk/execution.py) uses a symmetric book with D shares at each one-cent level, starting one cent from mid. For the hedge call, depth is D/2 and the first level is three cents from mid, rounded outward to whole cents. Separate gross buys and sells consume their respective sides. The book replenishes at the next date. The vectorized sweep formula sums the same levels as the C++ price-time matcher. Tests compare them for partial, exact and multi-level fills. The C++ API accepts positive quantities, a buy flag, integer price ticks and an immediate-or-cancel flag. A zero price denotes an aggressive market order. It returns order ID, residual size and maker fills. Resting residuals can be canceled.

For the hedge call, only bids of at least one cent are available. Cap each sale by displayed positive-price depth. Carry unfilled inventory forward, recompute the stock target using actual holdings, and submit the next difference from those holdings. Final unsold calls are marked at mid without future liquidation fees. The snapshot reports paths with any incomplete sale and residual inventory separately. The option ladder has unlimited ask levels. Fractional trading is allowed.

The independent passive-order experiment joins the bid for 25 shares after 0, 3 or 8 events. Run 2,000 tapes with seed 654, 20 events each, initial bid queue D and deep ask liquidity. Events are market sells (44%), cancel the initial bid if present (7%), new bids (29%) or market buys (20%). Sizes are uniform integers 1–12. Cross any remainder at the ask at the end. No adverse selection or price response is modeled. These fills do not feed the frontier.

### Snapshot and benchmark

At 40 shares per level and sticky moneyness, the following test CVaRs are dollars per portfolio. The two stock-only delta methods have the same hedge gains before trading costs.

| Model | Separate | Net delta | Smile delta | Linear | Joint net | Delta + vega |
|---|---:|---:|---:|---:|---:|---:|
| GBM | 52.60 | 50.01 | 53.38 | 49.40 | 80.72 | 30.08 |
| Merton | 194.50 | 192.16 | 211.31 | 161.00 | 160.94 | 105.17 |
| Heston | 103.57 | 101.36 | 118.21 | 87.87 | 87.07 | 51.15 |

### Empirical volatility check

Use the [B3 and Selic downloads](FOLLOWUP.md#reproduction), then run `PYTHONPATH=src:scripts python scripts/desk_b3.py "$INPUTS"`. [Aggregate parameters and hashes](site/data/b3_svi.json) cover the first observed ETF session of each ISO week in 2024–25 plus the three original audit dates. September 30, 2025 is an extra date excluded from weekly totals. Twelve of 105 weekly dates have no usable slice. Requiring expiry within the ETF history limits coverage near the sample end. Use traded BOVA11 calls with two-sided closing quotes, relative spread at most 30%, 10–126 remaining ETF sessions, observed expiry and absolute log-forward moneyness at most 0.20. Invert midpoint prices using a European approximation with ETF midpoint, zero distributions and that day’s Selic held flat, annualized over 252 sessions. Discard implied volatilities outside (3%,100%). Use the median per strike. Quotes may be asynchronous and exercise terms can differ from this approximation.

Require at least 12 strikes per expiry. Hold out the third and every fourth subsequent strike in ascending order. Move an endpoint holdout one position inward so linear interpolation always has neighbors. Across 117 weekly slices we used 1,498 fitting and 476 held-out observations. Baselines are the training mean IV, piecewise linear IV in log-forward moneyness and raw SVI fitted separately by expiry. Only the constrained curve is intended to satisfy both shape restrictions. Raw parameters remain available for audit.

**Shape restrictions.** Fit one raw SVI shape per date with common b, ρ, m and σ. Search a grid of centres, widths and correlations. Estimate the common slope by within-expiry least squares, try 21 shrinkage factors and solve weighted isotonic regression for the expiry intercepts with one common lower bound. Choose the lowest training total-variance error in this menu. For fixed shape, the intercept targets are mean observed total variance minus mean shape contribution within each expiry. Weights are training strike counts. The min-max formula pools adjacent weighted means before clipping to the common floor. This minimizes the conditional training sum of squares under monotonicity. Nondecreasing intercepts order total variance for all log strikes. The old running maximum scored 4.19 points on the same weekly holdouts. The revised 4.17 remains worse than interpolation.

Let B = b(1 + |ρ|). Require B < 2 and a > max(|m|B, B²/(1 − B²/4)). Since w ≥ a, |w′| ≤ B, w″ ≥ 0 and w − k w′ ≥ a − |m|B, the density factor (1 − k w′/(2w))² − w′²(1/w + 1/4)/4 + w″/2 is positive. These are conservative sufficient restrictions on fitted expiries. The simulator still uses its own synthetic surface.

On a common grid of 2,001 log strikes from −0.20 to 0.20, including extrapolation, raw fits violate convexity on 54/117 curves and calendar order on 22/24 adjacent pairs. Restricted fits have zero detected violations. The original three-date check goes from 4/6 and 3/3 to zero. Separate tests check call price convexity by finite differences. Violations in fitted curves do not establish executable arbitrage.

| Weekly held-out IV | Pooled RMSE in vol points |
|---|---:|
| Raw SVI | 2.51 |
| Restricted SVI | 4.17 |
| Linear interpolation | 2.67 |
| Flat | 4.83 |

Pooled RMSE weights squared errors by held-out strike count. Restricted SVI beats linear interpolation on 48/117 slices. The shared shape sacrifices accuracy. The repeated dates do not constitute independent tests.

### More flexible volatility fit

For each date blend restricted and raw **total variance** with one shared raw weight from 0 to 1 by 0.02. Choose the feasible weight with lowest training squared variance error. Check positive variance, nonnegative density factor and calendar order at 4,001 points on [−0.20, 0.20] using tolerance 1e−10 on the latter two. Zero weight retains the restricted fallback. These checks do not guarantee behavior between grid points or beyond the tested range. The [snapshot](site/data/b3_svi.json) includes the weight, minimum diagnostics and held-out errors. Weekly pooled RMSE fell from 4.17 to 3.86 volatility points. The blend beat the restricted fit on 74/117 slices and linear interpolation on just 52/117. The repeated holdout is exploratory.

### Kernel benchmark

[desk_bench.py](scripts/desk_bench.py) uses isolated processes with identical double-precision innovations, one warm-up and seven timed repetitions per model. Only path evolution and output allocation are timed. Peak RSS includes the host runtime and imports. PyTorch uses one CPU thread. C++ splits paths into contiguous ranges on one or four threads. NumPy is the reference. The study aborts on numerical disagreement beyond 1e−11 relative and absolute tolerances. No end-to-end training speedup is inferred.

### End-to-end CPU benchmark

[Script](scripts/desk_pipeline.py) · [Machine, quantiles, stage medians and parity](site/data/pipeline.json). Each backend runs in an isolated process with one PyTorch thread. We time 2,048 four-leg paths × 10 steps per batch including random shocks, simulation, repricing, finite-difference deltas, 20 frozen networks, aggregated trades on the analytical ladder, loss and CVaR. Two warm-ups precede 20 repeated batches per market with identical seeds 135000–135002. NumPy paths and vectorized Greeks using PyTorch’s normal CDF are the reference. Native rows use C++ Greeks and 1/2/4 path workers. We compare every path loss. Peak RSS includes the process and imports. These are local timings, sensitive to machine load. Training, loading weights and disk I/O are excluded.

| Backend | GBM median ms | Merton median ms | Heston median ms | Peak MiB |
|---|---:|---:|---:|---:|
| Reference | 67.74 | 75.27 | 74.22 | 308 |
| C++ ×1 | 72.08 | 73.49 | 73.18 | 300 |
| C++ ×2 | 71.95 | 74.32 | 72.88 | 290 |
| C++ ×4 | 71.97 | 74.27 | 73.41 | 293 |

In Merton with four workers the median inference stage alone took 52.29 ms. The kernel advantage did not produce consistent batch speedups. Separately time 20,000 aggressive two-fill submissions after 1,000 warm-ups via the Python binding. Median 0.417 µs and P99 0.500 µs. A repeat of 100,000 cycles counting both replenishments and the aggressive order yielded 4.16 million messages/s. The synthetic book empties each cycle and excludes network, exchange and queue delays.
