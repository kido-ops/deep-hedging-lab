# CVaR follow-up protocol

Freeze before training or evaluating this follow-up. Earlier results informed the question. The 12 FX histories are reused and cannot be fresh confirmatory data.

## One primary comparison

One new independent sample of 100,000 Merton paths (seed 820026), project defaults, 20% total volatility, 30 days, ATM short call, 10 bp one way, no terminal stock liquidation. Compare the average **positions** of all 20 independently initialized capped simulation networks with a past-selected classical policy. Charge costs on net trades. Select the classical rule by minimum CVaR on 30,000 independent Merton paths (seed 820025) from BS delta, Leland, WW with multipliers 0.25, 0.35, 0.5, 0.7, 1, 1.4, 2 and discrete variance-minimizing jump hedge with constant half-widths 0, .01, .025, .05, .075, .10, .15, .20, .30. No evaluation-based selection.

Primary endpoint = mean loss of the worst ceil(5% N) paths for selected classical minus that for ensemble, in dollars per call before premium. Recompute tails separately on each of 2,000 paired path bootstrap draws (NumPy default_rng 820027). Two-sided 95% percentile interval, conditional on fits and selection. Call evidence positive only if the lower endpoint exceeds zero. Publish either way. No other confirmatory tests.

## Training and diagnostics

Seeds 100 through 119 inclusive. Each starts a fresh wide shifted RV band network capped at [0,1]. Train at 10 bp using mean worst 5% loss divided by the individual BS premium before tail ranking. Adam, gradient clipping 1, cosine decay, 600 updates of 512 paths from the existing wide simulator (one condition per update), initial LR .002. No stopping or seed selection. Separately fine-tune each on past US windows for 1990 and 2010 cutoffs (250 updates, batch 512, initial LR .0005) for historical FX diagnostics only.

Report individual scores and position ensemble. Replay original limited seed 2 versus seeds 0 and 1 with trade-level attribution and event deletion. Secondary analyses include historical FX with joint 60-date blocks, financing and execution stresses, and traded options where obtainable. No post hoc exclusions from the primary sample. All follow-ups beyond the one contrast are exploratory. Preserve previous study files.
