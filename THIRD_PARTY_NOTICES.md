# Third-party notices

## Kenneth R. French Data Library

`dhlab.realdata` and `dhlab.walkforward` read the daily US market factor from the [library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
at run time. Copyright Eugene F. Fama and Kenneth R. French. The data are not redistributed: this repo and the site hold
aggregate hedging statistics, and the weights of networks fine-tuned on the returns, only.

## Federal Reserve Board, H.10 Foreign Exchange Rates

`dhlab.walkforward` reads the daily reais-per-dollar rate from the Board's [H.10 release](https://www.federalreserve.gov/releases/h10/hist/)
at run time. Source: Board of Governors of the Federal Reserve System. Only aggregate hedging statistics are kept.

## pfhedge

This project depends on [pfhedge](https://github.com/pfnet-research/pfhedge)
(installed from PyPI, version 0.23.0; not vendored). We use its stochastic
process generators (geometric Brownian motion, Merton jump-diffusion, Heston
with Andersen's QE scheme), Black-Scholes greeks, Whalley-Wilmott band width,
P&L function, risk measures and MLP module. `site/js/engine.js` contains a
JavaScript port of pfhedge's GBM, Merton and Heston/CIR simulation schemes
so the study can run in the browser.

```
MIT License

Copyright (c) 2021 pfnet-research

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
