# Deep Hedging Lab

[Interactive lab](https://deep-hedging-lab.vercel.app) · [Six-chapter overview](https://deep-hedging-lab.vercel.app/tour.html?quick=1) · [Full tour](https://deep-hedging-lab.vercel.app/tour.html) · [Reproduce](#reproduce)

**When does a neural hedge beat a simpler rule after trading costs?** We sold a call in simulation and measured average loss in each strategy’s worst 5% of outcomes (CVaR 95%).

- **Registered test.** On 100,000 new Merton paths, 20 networks trading together reduced tail loss by **0.66%** against a fixed-width jump hedge selected from 18 candidates.
- **Stronger benchmark.** Neither group of 20 clearly beat an adaptive rule that knows the jump law. A separate Merton specialist beat it in a later exploratory test.
- **Brazilian options.** With tighter prior quotes, all three classical rules had lower estimated tail loss at the five-session target. At expiry the differences remained uncertain. [Liquidity analysis](RESEARCH.md#b3-liquidity)

## Can a hedge make losses worse?

[Portfolio desk](https://deep-hedging-lab.vercel.app/desk.html) · [Guided example](https://deep-hedging-lab.vercel.app/tour.html#portfolio) · [Experiments and code](DESK.md)

**Yes.** A network ensemble trained on one four-leg portfolio increased tail losses on both calendar spreads and butterflies in all three simulated markets. The table shows average losses in the worst 5% over ten sessions, in USD. Each cell compares no hedge → original ensemble.

| Held-out book | GBM | Merton | Heston |
|---|---:|---:|---:|
| Calendar | 56.26 → 63.90 | 69.68 → 93.43 | 56.61 → 66.68 |
| Butterfly | 20.89 → 22.41 | 23.88 → 36.03 | 19.73 → 29.15 |

**What changed?** Both policies now close stock exposure when all three book Greeks vanish. A second 20-network ensemble trained on varied books also scales its adjustment with exposure. On fresh paths it had lower tail loss than no hedge in 18/18 comparisons, net delta in 12/18 and the original ensemble in 15/18. These exploratory counts share paths across books. The training mix and architecture changed together.

## Does the volatility assumption matter?

On the original book, the linear benchmark scales net delta and adds a constant. Below, positive numbers favor the original ensemble. Each gap is linear minus ensemble CVaR in USD with a paired 95% interval. Depth is 40 shares per level.

| Market | Smile follows moneyness | Smile stays at strike |
|---|---:|---:|
| GBM | −31.32 [−32.46, −30.18] | −20.68 [−21.72, −19.71] |
| Merton | +0.07 [−1.68, +1.82] | −4.96 [−7.12, −2.76] |
| Heston | +0.80 [+0.11, +1.42] | −0.64 [−1.69, +0.45] |

The Heston advantage disappears when the smile stays at strike. The desk compares 19 policies across 18 settings, using 5,000 validation and 20,000 test paths per market. Costs and fills are simulated. Intervals condition on fitted policies and are unadjusted for multiple comparisons. [Data](site/data/desk.json) · [Transfer results](site/data/transfer_books.json)

## Brazilian volatility curves

On 105 weekly BOVA11 dates in 2024–25, 93 had eligible curves. Independent SVI fits failed convexity checks on 54 of 117 curves and calendar checks on 22 of 24 adjacent pairs. The constrained fit passed both checks at a cost. Its error on 476 reserved strikes was **4.19 volatility points**, versus 2.51 for raw SVI, 2.67 for linear interpolation and 4.83 for flat volatility. This separate check measures same-day interpolation. The desk still uses synthetic quotes. [Calibration](DESK.md#empirical-volatility-check)

## Reproduce

Python 3.12, C++17 and Node.js. From the project root on macOS or Linux:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python scripts/build_desk.py
.venv/bin/python -m pytest -q
.venv/bin/python scripts/serve.py
```

Open [localhost:5217](http://localhost:5217). The static site reads committed snapshots. C++ handles path simulation, pricing and order matching. Python and PyTorch run the research pipelines.

- [Full research report, results, limitations and references](RESEARCH.md)
- [Original study and reproduction commands](RESEARCH.md#reproduce)
- [Registered protocol](PROTOCOL.md) · [CVaR, FX and B3 replay](FOLLOWUP.md)
- [Portfolio methods, seed design and calibration](DESK.md) · [Native kernels](native/desk.cpp)

MIT · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
