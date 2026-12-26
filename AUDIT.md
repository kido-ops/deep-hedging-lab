# Independent checks of the published experiment

This supplement keeps the [original plan](https://github.com/kido-ops/deep-hedging-lab/blob/17b72b0/src/dhlab/limits.py) and [original results](https://github.com/kido-ops/deep-hedging-lab/blob/9e78880/results/limits.json) separate from exploratory analyses. Positive savings favour the network. FX units below are percentage points of a synthetic premium.

## Replay at 10 bp

We reused the published weights and US rule choices and fetched the Fed histories through the original endpoint. The panel has 6,709 aligned starting dates and 80,508 overlapping windows. The original two contrasts reproduce to published precision. Intervals resample dates jointly across currencies, holding training fixed.

| Comparison | Saving | Marginal 95% interval | Raw p | Holm p |
|---|---:|---:|---:|---:|
| Limited vs fine-tuned without cap | 21.41 | 0.74 to 33.25 | .02772 | .05545 |
| Limited vs past-selected rule | −12.90 | −33.01 to 8.78 | .29456 | .29456 |

Percentile intervals and normal p-values from bootstrap standard errors use different approximations. Neither planned test rejects at 5%. Normal power calculations condition on the observed standard error. The threshold for 80% power against the rule ranges from 34.5 points at 5% to 37.9 at 2.5%. Actual Holm power depends on both tests.

## Exploratory sensitivity

* Repeating the paired bootstrap with 30, 60, 125, 250 and 500 dates per block leaves zero inside every interval against the selected rule. The sensitivity implementation uses NumPy draws, so its 60-date quantiles differ slightly from the Torch replay.
* Sampling every thirtieth start yields 30 offsets. Savings range from −83.3 to +12.4, with 19 positive. These offsets share data. They are not independent votes.
* Dropping all 30 starts whose hedges were exposed to 15 January 2015 across **all** currencies changes −12.90 to +4.04. Dropping 24 June 2016 alone gives −16.91. Dropping both gives +0.36. These windows carry 14.3% and 8.6% of classical exponential loss respectively. The original 22.2% and 14.2% are weights of entire currency histories.
* Execution-only clipping of the old network saves 19.62 vs the old strategy. Retraining with the constraint adds 1.80 [−0.35, 3.87] vs clipping alone. This comparison is exploratory.
* CVaR 95 saving vs the selected rule is +2.54 [−0.68, 5.87]. Each draw recomputes the worst 5% of pooled windows separately for each strategy. The seed-specific entropic savings are +0.83, +0.41 and −39.94. Training variability is outside these intervals.
* Historical returns and synthetic options do not establish executable profits. Quotes use 21 previous returns including the close at inception. Same-close execution, zero rates, published quote directions and proportional trading costs are assumptions. A prospective test should use lagged signals, executable spreads, consistent currency direction, carry and observed option quotes.

## What the formula recovers at 10 bp

| Model | Refined per model vs WW | Same vs tuned WW | Regression only vs WW | Shared coefficients vs WW |
|---|---:|---:|---:|---:|
| GBM | 94.7% | 69.0% | 67.1% | −30.0% |
| Heston | 81.6% | 73.7% | 27.9% | 50.2% |
| Merton | 90.7% | 89.9% | 65.0% | 68.8% |

Each entry uses (reference − rule)/(reference − network) from results/results.json. Ratios are descriptive and unstable for small denominators. A negative value means the rule underperformed the reference when the network beat it.

## Jump-aware comparison

At 10 bp the original Merton point estimate against WW was about 41%, with Holm p = .277. In three fresh batches of 100,000 paths the corresponding point estimates were 19.9%, 21.7% and 24.8%. The network's mean loss in the worst 5% was 5.51–5.53 versus 5.92–5.95 for the CVaR-tuned jump band.

The new reference differentiates the simulator's zero-rate conditional call value using a Poisson mixture through 17 jumps. The stock-weighted Poisson rate is λ exp(μ + σ²/2) for normally distributed log jumps. The constant half-width is selected on 30,000 separate paths, 0.10 shares for CVaR and 0.20 for entropic loss. This delta is a model-aware reference, not the variance-optimal or utility-optimal hedge. For a distinct quadratic target see [Hubalek, Kallsen and Krawczyk](https://arxiv.org/abs/math/0607112). For directional contamination see [Buehler et al.](https://arxiv.org/abs/2111.07844).

## Reproduce from the project root

With the development dependencies installed, run the following commands. The FX replay uses the original final start plus 30 observations and records hashes of parsed inputs. It stops if dates differ across currencies or the registered contrasts fail to reproduce. Optional local HTML files can be supplied with --folder.

```sh
PYTHONPATH=src python scripts/fx_audit.py
PYTHONPATH=src python scripts/jump_audit.py
PYTHONPATH=src python -m pytest -q
```

Outputs are [FX](results/fx_audit.json) and [jump comparison](results/jump_audit.json). The original study files remain the source for the registered estimates. These exploratory checks used Python 3.12, Torch 2.16.0, NumPy 1.26.4 and pfhedge 0.23.0.
