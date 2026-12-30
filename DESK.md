# Portfolio desk

This is an exploratory simulation separate from the registered single-call study. The hedge experiment uses simulated order flow and a synthetic volatility surface. A separate calibration uses B3 quotes. The static interface reads [the generated snapshot](site/data/desk.json). It switches among existing runs and recomputes the stress panel for edited quantities. Editing the stress panel leaves the policy study fixed.

## Build and run

Use Python 3.12, a C++17 compiler and Python development headers on macOS or Linux. Node.js is needed by the original parity tests. The native module uses the pybind11 headers distributed with PyTorch. Run from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python scripts/build_desk.py
.venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python scripts/desk_study.py
.venv/bin/python scripts/serve.py
```

Open http://localhost:5217/desk.html. The site works from the checked-in snapshot even without compiling. Without a native build, pytest skips the desk module. CI builds it before testing. The study overwrites only site/data/desk.json. Timings and memory are hardware-dependent. The 20 neural fits are serialized inside this file, outside the original inventory of .pt checkpoints.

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

* Linear targets −a × book delta + b, clipped to ±200. Select a from 0.60 to 1.40 in steps of 0.05 and b from −16 to +16 in steps of two shares by validation CVaR per market, depth and smile. A nonzero intercept introduces directional exposure. The market label is known to the tuner.
* Linear band holds the fitted centre rule fixed and searches the same 11 positive widths as the delta bands. In a preliminary validation run allowing zero, all 18 settings chose zero. Zero remains available as Linear. The separate band entry shows the best strictly positive width. This is a two-stage search.
* Smile delta uses the central difference of full marks at spot ±0.01 with volatility state fixed. Sticky strike gives a numerical control against frozen-IV delta. Heston variance shocks remain unhedged.
* Cross five initialization seeds (320–324) with four data and minibatch seeds (340–343). Path seed = 10000 + 10 × data seed + market index starting at zero. Average the 20 positions before execution. Individual scores, descriptive SD, marginal seed means and a 5,000-draw crossed bootstrap of the mean individual CVaR appear under `fits` and `training`. Resample both axes independently with replacement on fixed test paths. With only four data seeds this is a sensitivity check. It does not estimate uncertainty of the ensemble.
* For each paired gap, resample whole paths with replacement 1,000 times and rerank losses separately. Report 2.5% and 97.5% percentiles for comparator minus ensemble. These pointwise intervals condition on training and validation, without multiplicity correction.
* Reuse the original book’s linear coefficients, band widths and network weights without refitting on short straddle, iron condor, calendar, butterfly, half-size and double-size books. See `books` for positions and `transfer` for results. Seeds 84000–84002, 20,000 paths per market shared across books, depth 40 and sticky moneyness. Two checks vary scale only. This measures transfer from one training portfolio.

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

Use the [B3 and Selic downloads](FOLLOWUP.md#reproduction), then run `PYTHONPATH=src:scripts python scripts/desk_b3.py "$INPUTS"`. [Aggregate parameters and hashes](site/data/b3_svi.json) cover March 31, June 30 and September 30, 2025. Use traded BOVA11 calls with two-sided closing quotes, relative spread at most 30%, 10–126 remaining ETF sessions, observed expiry and absolute log-forward moneyness at most 0.20. Invert midpoint prices using a European approximation with ETF midpoint, zero distributions and that day’s Selic held flat, annualized over 252 sessions. Discard implied volatilities outside (3%,100%). Use the median per strike. Quotes may be asynchronous and exercise terms can differ from this approximation.

Require at least 12 strikes per expiry. Hold out the third strike and every fourth thereafter in ascending order. Fit raw SVI by least squares on total variance with a grid over centre, width and correlation, profiling intercept and slope. Compare volatility RMSE against mean training IV on the same held-out strikes. Six slices contain 68 fitting and 21 held-out observations. SVI wins four. Each slice is independent in the calibration, with no cross-expiry arbitrage constraint. These are sparse historical fits, separate from the 77 synthetic quotes used for hedging.

[desk_bench.py](scripts/desk_bench.py) uses isolated processes with identical double-precision innovations, one warm-up and seven timed repetitions per model. Only path evolution and output allocation are timed. Peak RSS includes the host runtime and imports. PyTorch uses one CPU thread. C++ splits paths into contiguous ranges on one or four threads. NumPy is the reference. The study aborts on numerical disagreement beyond 1e−11 relative and absolute tolerances. No end-to-end training speedup is inferred.
