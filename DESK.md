# Portfolio desk

This is an exploratory simulation separate from the registered single-call study. No historical order flow or traded volatility surface is used. The static interface reads [the generated snapshot](site/data/desk.json). It switches among existing runs and recomputes the stress panel for edited quantities. Editing the stress panel leaves the policy study fixed.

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

Open http://localhost:5217/desk.html. The site works from the checked-in snapshot even without compiling. Without a native build, pytest skips the desk module. CI builds it before testing. The study overwrites only site/data/desk.json. Timings and memory are hardware-dependent. The small neural fit is serialized inside this file, outside the original inventory of .pt checkpoints.

## Experiment

Initial spot 100, USD, zero interest and dividends. Hold −100 calls K100 and +50 calls K105 with 30 sessions left, −80 puts K95 with 60 and +30 puts K90 with 90. Units have multiplier one. These are existing positions. Measure changes in marked value over ten sessions, trading hedge assets at times 0–9 and liquidating the hedge at time 10. The underlying option portfolio remains marked. There is no option-entry fee on that existing portfolio.

Loss = initial book value − final book value − cumulative gains on hedge holdings + execution costs. The Greeks are frozen-IV Black–Scholes partial derivatives. Vega on the page is per one percentage point. The initial stress reprices each leg at five spot levels and three parallel volatility shocks with strike fixed. It excludes hedge trades, passage of time and financing.

### Market dynamics and surface

[native/desk.cpp](native/desk.cpp) takes four shocks per step, supplied by NumPy. Spot has zero drift in levels. Use 250 sessions per year. GBM uses 20% volatility. Merton has eight jumps/year, log jumps N(−0.02, 0.04²), a compensated drift and 0.024 annual diffusion variance. Heston uses full-truncation Euler with log spot, initial and long-run variance 0.04, reversion 4, vol of variance 0.45 and correlation −0.7. This is a separate discretization from the original study. Variance is observable in this simulation.

[market.py](src/dhlab/desk/market.py) generates 77 synthetic quotes on seven tenors and eleven strikes. For each maturity fit raw SVI total variance w(k) = a + b[ρ(k−m) + √((k−m)²+σ²)] with k = log(K/S). Search over m and σ, solving linear least squares for a, bρ and b. Reject invalid slopes and nonpositive minimum variance. Interpolate linearly in total variance between expiries. Check initial calendar monotonicity, call slopes in [−1,0] and convexity at 71 strikes and 111 tenors. Passing a finite grid does not ensure global or dynamic arbitrage freedom.

Sticky strike uses initial spot for the surface coordinate. Sticky moneyness updates it each step. Heston also scales the smile by 1 + (√v − 0.2) exp(−3T)/0.2, clipped to [0.5,2]. This repricing convention is deliberately stylized. The marked options need not be martingales under these dynamics. Reported P&L cannot establish tradable alpha.

### Policies and selection

[study.py](src/dhlab/desk/study.py) evaluates 16 policies. Separate delta orders trade on each side without crossing internally. Net delta aggregates the signed position. The 11 constant-width bands project the current stock holding into a region around net delta. An alternative uses the underlying and a 60-day K100 call to offset vega first, then delta. It caps option units at 80. Aggregate stock hedges are bounded at 200 shares. Delta plus vega has an extra instrument, so performance differences cannot isolate algorithm quality.

The joint neural hedge is a separate 7–24–2 tanh network. It observes current spot, volatility state, portfolio delta, gamma, vega, remaining horizon and its previous stock position. It chooses a bounded center shift and half-width, then projects inventory into the band. Seed 314, 4,096 paths per model, 300 Adam steps of 512 paths, top 26 losses per batch, learning rate 0.004 and clipped gradients. It trains at depth 40 with sticky moneyness. Other depths and conventions are transfer checks.

For GBM, Merton and Heston in order, use seeds 13140–13142 for training paths, 72000–72002 for validation and 73000–73002 for testing. Reuse innovations across conventions and policies within a split. For each market, smile and depth, remove dominated policies on 5,000 validation paths. Among feasible policies minimize CVaR 95% subject to mean hedge cost at most the budget, breaking ties by cost. No mixing or interpolation between policies. Test separately on 20,000 paths, taking the worst 1,000 for each strategy. Realized mean cost may exceed the budget. This is a finite menu with one neural seed, no adjusted inference and no claim of a global optimum.

### Matching and execution

[execution.py](src/dhlab/desk/execution.py) uses a symmetric book with D shares at each one-cent level, starting one cent from mid. For the hedge call, depth is D/2 and the first level is three cents from mid. Separate gross buys and sells consume their respective sides. The book replenishes at the next date. The vectorized sweep formula sums the same levels as the C++ price-time matcher. Tests compare them for partial, exact and multi-level fills. The C++ API accepts positive quantities, a buy flag, integer price ticks and an immediate-or-cancel flag. A zero price denotes an aggressive market order. It returns order ID, residual size and maker fills. Resting residuals can be canceled.

The independent passive-order experiment joins the bid for 25 shares after 0, 3 or 8 events. Run 2,000 tapes with seed 654, 20 events each, initial bid queue D and deep ask liquidity. Events are market sells (44%), cancel the initial bid if present (7%), new bids (29%) or market buys (20%). Sizes are uniform integers 1–12. Cross any remainder at the ask at the end. No adverse selection or price response is modeled. These fills do not feed the frontier.

### Snapshot and benchmark

At 40 shares per level and sticky moneyness, the following test CVaRs are dollars per portfolio. The two stock-only delta methods have the same hedge gains before trading costs.

| Model | Separate | Net delta | Joint net | Delta + vega |
|---|---:|---:|---:|---:|
| GBM | 51.77 | 49.16 | 71.08 | 28.65 |
| Merton | 190.26 | 187.93 | 159.95 | 102.76 |
| Heston | 103.90 | 101.70 | 86.58 | 50.98 |

[desk_bench.py](scripts/desk_bench.py) uses isolated processes with identical double-precision innovations, one warm-up and seven timed repetitions per model. Only path evolution and output allocation are timed. Peak RSS includes the host runtime and imports. PyTorch uses one CPU thread. C++ splits paths into contiguous ranges on one or four threads. NumPy is the reference. The study aborts on numerical disagreement beyond 1e−11 relative and absolute tolerances. No end-to-end training speedup is inferred.
