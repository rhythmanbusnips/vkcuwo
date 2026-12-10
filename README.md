> 🚀 **free trading signals — daily picks** — [start here](https://194-242-56-10.sslip.io/m/gh)

# liquidus

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25162435.svg)](https://doi.org/10.5281/zenodo.25162435)

**A liquidation heatmap for crypto perpetual futures, fitted to real liquidations and tested against them.**

**Try it live for free, without sign-up: [liquidus.app](https://liquidus.app)** – the hosted chart runs this model on
the top 50 Binance perpetuals.

![The liquidus chart (liquidus serve) on BTCUSDT 1h: liquidation heatmap behind the candles, the map of the selected bar as a profile on the right, the cell grid and estimated liquidations in the info box](https://raw.githubusercontent.com/bunyaminAkcay/liquidus/main/docs/img/liquidus-chart-btc-1h.png)

<sub>The chart in this repository (`liquidus serve`), BTCUSDT 1h. Brighter means more positions would be liquidated
at that price (longs below, shorts above). The box shows the map around the bar under the cursor and how much
would be liquidated if price moved to the cursor; the bottom pane compares reported liquidations with the model
hour by hour. [liquidus.app](https://liquidus.app) runs the same model with more drawing tools and indicators.</sub>

Most liquidation heatmaps are built on assumptions—usually a few fixed leverage levels around recent prices—and
are never validated. liquidus simulates where leveraged positions sit, learns the leverage structure from
17 months of real liquidations on Binance, Bybit and OKX, and reports how much of the liquidations that
actually happened it explains: on coins it was never fitted on, and against a price-only baseline. Every
validation number in this README can be reproduced from public data with one command.

- Hosted chart: [liquidus.app](https://liquidus.app) (more drawing tools and indicators than the local chart)
- Method in detail: [whitepaper](https://github.com/bunyaminAkcay/liquidus/blob/main/docs/whitepaper.md)
- License: [Elastic License 2.0](https://github.com/bunyaminAkcay/liquidus/blob/main/LICENSE) (source-available, free to self-host)

> **Status.** The model (v1), the data downloaders, the validation and training commands, and the local
> chart are complete. The forward test of v1 is running (see the [roadmap](#roadmap)).

> **Not financial advice.** liquidus shows model estimates, not observed positions, and it does not predict
> where price goes. Nothing here is investment advice or a trading signal; trading leveraged derivatives can
> lose more than your deposit. The software comes without warranty (see the [license](https://github.com/bunyaminAkcay/liquidus/blob/main/LICENSE)).

## Contents

1. [What it does](#what-it-does)
2. [How it works](#how-it-works)
3. [Validation](#validation)
4. [Installation](#installation)
5. [Running the chart locally](#running-the-chart-locally)
6. [Reproducing the validation](#reproducing-the-validation)
7. [Training](#training)
8. [Using the model from Python](#using-the-model-from-python)
9. [Repository layout](#repository-layout)
10. [Limitations](#limitations)
11. [Roadmap](#roadmap)
12. [Contributing](#contributing)
13. [License](#license)
14. [Citing](#citing)

## What it does

For every coin and every bar, liquidus estimates **how many coins would be force-closed if price reached a
given level**, separately for longs (below price) and shorts (above price). It answers questions such as
"if BTC drops 7 % from here, roughly how much long liquidation is in the way?", with a calibrated range.
It does **not** predict where price goes next. We tested whether bright zones attract price ("magnets") and
found no reliable effect. It also cannot see every position: accounts with lots of spare margin sit far from
their liquidation price and leave no trace in liquidation data.

## How it works

The short version (the [whitepaper](https://github.com/bunyaminAkcay/liquidus/blob/main/docs/whitepaper.md) has every equation):

1. **Positions open where price trades.** Every 5 minutes, the change in Binance open interest (OI), plus
   the positions that were liquidated or closed voluntarily in the meantime, tells us how much new position
   mass opened. It is spread over that bar's price range.
2. **Each position gets a liquidation price from its leverage.** For an isolated-margin USDT contract, a
   long at leverage *l* is liquidated about `1/l` below entry: a 50x long about 1.6 % below, a 10x long about
   10 %. The leverage mix is a weighted set of 11 buckets from 1x to 125x, each a small bell curve on the
   log-leverage axis, compressed to each coin's exchange maximum (125x for BTC, 10x for some small coins).
3. **Positions have lifetimes.** v1 uses three lifetime classes per side: minutes (30 min long / 15 min
   short), days (5 d long / 2 d short) and months (about 6 months). Positions close at a constant rate. When
   the market turns volatile, positions open and close faster (the *FOMO multiplier*, checked against
   Hyperliquid trading). When OI falls by more than liquidations and normal closing explain, every class is
   cut by the same fraction (*global closure*).
4. **Price sweeps the map.** When a bar's low reaches long liquidation levels (or its high reaches short
   ones), that mass is liquidated and removed. The model's output is the swept amount per bar; the heatmap
   is the mass still waiting at each price.
5. **The leverage structure is learned from real liquidations.** The weight of every (lifetime, leverage)
   combination is fitted jointly on 12 coins by Poisson regression against the hourly liquidations of
   Binance + Bybit + OKX. Inside the short- and mid-lived classes the leverage mix comes from about 198,000
   Hyperliquid accounts, where every position's leverage is public. The long-lived class is fitted freely
   within 1x-30x. In total the leverage structure has 16 free parameters.
6. **Daily calibration.** Raw heatmap units mean little. Every UTC day, a small regression on the previous
   120 days of real liquidations (recent days weigh more) converts swept mass into coins. Only earlier
   days are used, so there is no look-ahead.

## Validation

`liquidus evaluate` compares the model's hourly predictions with the liquidations that actually happened
on Binance + Bybit + OKX, from the public [cryptohftdata](https://www.cryptohftdata.com) archive.

- **Window:** 1 Nov 2025 to 1 Oct 2026 (11 months), hourly, summed into 1h / 4h / 12h / 24h candles.
- **Score:** Poisson pseudo-R², the share of deviance explained (1 is perfect, 0 is "always the average"),
  per coin and side, then averaged.
- **Baselines** go through exactly the same daily calibration, with the heatmap replaced by:
  - *price*: how far price broke below its 24 h and 240 h lows (above the highs for shorts), that times
    volume, plus the same intrahour terms. This is a strong baseline: most of what any liquidation model
    explains comes from price moves.
  - *volume*: a constant and trading volume.
- **95 % confidence intervals** for the gain over price: bootstrap over whole days.

**10 hold-out coins** (UNI, SUI, ADA, WLD, PUMP, INJ, TRUMP, TAO, LIT, FIL), not used to fit the model:

| Candle | v1              | price only | volume only | v1 - price (95 % CI)    | long / short (v1) |
| ------ | --------------- | ---------- | ----------- | ----------------------- | ----------------- |
| 1h     | **0.760** | 0.687      | 0.429       | +0.073 [+0.061, +0.089] | 0.797 / 0.724     |
| 4h     | **0.789** | 0.712      | 0.454       | +0.077 [+0.061, +0.099] | 0.823 / 0.754     |
| 12h    | **0.816** | 0.736      | 0.487       | +0.080 [+0.060, +0.109] | 0.845 / 0.787     |
| 24h    | **0.833** | 0.746      | 0.498       | +0.087 [+0.062, +0.123] | 0.854 / 0.812     |

The heatmap beats price alone on 19 of 20 coin-sides at every timeframe (all but LIT short).

**12 fit coins** (BTC, ETH, ZEC, SOL, HYPE, XRP, NEAR, BNB, 1000PEPE, DOGE, ENA, AKE):

| Candle | v1              | price only | volume only | v1 - price (95 % CI)    | long / short (v1) |
| ------ | --------------- | ---------- | ----------- | ----------------------- | ----------------- |
| 1h     | **0.822** | 0.771      | 0.447       | +0.052 [+0.045, +0.061] | 0.841 / 0.803     |
| 4h     | **0.849** | 0.798      | 0.463       | +0.051 [+0.042, +0.063] | 0.865 / 0.833     |
| 12h    | **0.869** | 0.818      | 0.477       | +0.051 [+0.039, +0.067] | 0.885 / 0.853     |
| 24h    | **0.878** | 0.823      | 0.473       | +0.056 [+0.041, +0.079] | 0.894 / 0.863     |

Per-coin results: [`docs/validation/`](https://github.com/bunyaminAkcay/liquidus/tree/main/docs/validation/).

**How to read these numbers:**

- For the 12 fit coins this window lies inside the fitting period, so that table measures fit, not
  out-of-sample skill.
- The hold-out coins were never used to fit the model, but their scores were looked at while choosing
  between model variants. That makes them somewhat optimistic.
- The fully independent test is the **forward test**. v1 was frozen on 7 Dec 2026 and its fingerprint was
  timestamped on the Bitcoin blockchain before the test window (9 Dec 2026 to 1 Jan 2027) started; see
  [`docs/freeze/v1.md`](https://github.com/bunyaminAkcay/liquidus/blob/main/docs/freeze/v1.md). The result will be published here whatever it shows.
- Where the map does not help: BTC at 12h and 24h, and the short side of LIT and AKE (details in the
  whitepaper).

## Installation

Python 3.11 or newer.

From PyPI (the package is called `liquidus-heatmap`; the command and the import are `liquidus`):

```bash
pip install "liquidus-heatmap[chd,server]"
```

From source (needed to run the tests or change the code):

```bash
git clone https://github.com/bunyaminAkcay/liquidus.git
cd liquidus
python -m venv .venv && . .venv/bin/activate
pip install -e ".[chd,server]"
```

Extras: `[chd]` (client for the public liquidation archive, needed for validation), `[server]` (local
chart), `[dev]` (tests and linting).

Data goes to `./data` unless `LIQUIDUS_DATA` points elsewhere. API keys are read from the environment or
from a `.env` file in the working directory (never commit it):

| Key                       | Needed for                                                          | How to get it                     |
| ------------------------- | ------------------------------------------------------------------- | --------------------------------- |
| `CRYPTOHFTDATA_API_KEY` | validation data (`liquidus fetch chd`)                            | free account at cryptohftdata.com |
| `COINALYZE_API_KEY`     | recent liquidations for a live chart (`liquidus fetch coinalyze`) | free account at coinalyze.net     |

Binance data needs no key.

## Running the chart locally

```bash
liquidus fetch binance --symbol BTCUSDT        # candles and open interest since listing (once; then updates)
liquidus fetch coinalyze --symbol BTCUSDT      # recent liquidations, three exchanges (needs COINALYZE_API_KEY)
liquidus serve --symbol BTCUSDT --refresh 60   # http://127.0.0.1:8000, new data every 60 minutes
```

Without a Coinalyze key the chart uses the public liquidation archive instead (`liquidus fetch chd`), which
is about a day behind. The first build of a coin simulates its whole history and takes one to two minutes;
the result is cached under `<data dir>/chart/`.

What you see:

- **Heatmap** behind the candles: where open positions would be liquidated, brighter = more coins. Toggle
  the sides (long below price, short above) and the three lifetime layers; *Intensity* changes the colour
  curve only.
- **Info box** (top left): for the bar under the cursor, a grid of the map in coins around the cursor
  price, the bar's real and modelled liquidations, and how much would be liquidated if price moved to the
  cursor (*Swept to here*) or by 1 / 2 / 5 %.
- **Profile** (right edge): the map of the bar under the cursor as horizontal bars.
- **Ruler** (`R`): drag up or down on a bar to see the long and short liquidations between two prices, in
  coins and dollars.
- **Volume** and **liquidations** panes: real liquidations as bars (longs below zero, shorts above), the
  model's calibrated prediction as a line.
- **Indicators**: SMA, EMA, Bollinger bands and RSI ship as examples of the plug-in API.

Amounts are in coins of the bar's own daily calibration (Section 5.1 of the whitepaper): no look-ahead.
Timeframes: 1h, 4h, 12h and 1D, the last 1,000 bars of each (`--bars`).

**Writing an indicator.** Put a script into any folder and start the chart with `liquidus serve --plugins that/folder`
(repeatable); every `.js` file there is loaded after the built-in indicators. A minimal one:

```js
window.liquidus.registerIndicator({
  id: "sma100", name: "SMA 100", color: "#fbbf24", pane: "price",       // or pane: "own"
  compute: (d) => d.c.map((_, i) => i < 99 ? null : d.c.slice(i - 99, i + 1).reduce((a, b) => a + b) / 100),
});
```

`compute` receives one value per bar (`t, o, h, l, c, v, liqL, liqS, predL, predS`) and returns an array
or `{ lineName: array }`.

## Reproducing the validation

```bash
COINS=UNIUSDT,SUIUSDT,ADAUSDT,WLDUSDT,PUMPUSDT,INJUSDT,TRUMPUSDT,TAOUSDT,LITUSDT,FILUSDT

# 1. Candles and open interest from Binance's public archive, from each coin's listing.
#    The 6-month lifetime class needs a long warm-up (a few hundred MB per coin).
liquidus fetch binance --symbol $COINS

# 2. Liquidation events (Binance, Bybit, OKX) from the public archive, summed per hour.
#    Large download (about 6 GB of event files for all 22 coins); it can take hours.
liquidus fetch chd --symbol $COINS

# 3. Score (1-2 minutes per coin; --jobs runs coins in parallel, about 2 GB of RAM each).
liquidus evaluate --coins holdout --jobs 3 --out holdout.json
```

`--coins` takes `holdout`, `fit`, `all` or any comma-separated list, so you can score any Binance USDT
perpetual the archive covers. `--start` and `--end` change the window.

Two data details are handled automatically. A few coins have holes in Binance's own candle archive (ZEC in
2022); the simulation then starts after the last hole. The liquidation archive misses a few days (Bybit 38,
Binance 2, OKX 2; listed in [`chd_gaps.json`](https://github.com/bunyaminAkcay/liquidus/blob/main/src/liquidus/data/chd_gaps.json)); those days are not scored.

## Training

`liquidus train` refits the leverage weights of a model: one shared set of weights for all fit coins,
plus a per-coin scale and baseline (pooled Poisson fit; details in the
[whitepaper](https://github.com/bunyaminAkcay/liquidus/blob/main/docs/whitepaper.md)). The lifetimes, bands, closure and FOMO curve stay as configured in
[`models/v1/train.json`](https://github.com/bunyaminAkcay/liquidus/blob/main/src/liquidus/models/v1/train.json).

```bash
FIT=BTCUSDT,ETHUSDT,ZECUSDT,SOLUSDT,HYPEUSDT,XRPUSDT,NEARUSDT,BNBUSDT,1000PEPEUSDT,DOGEUSDT,ENAUSDT,AKEUSDT
liquidus fetch binance --symbol $FIT
liquidus fetch coinalyze --symbol $FIT        # needs a free COINALYZE_API_KEY

liquidus train --jobs 3                         # with the Hyperliquid leverage prior (as v1)
liquidus train --no-hl-prior                    # leverage mix learned from liquidations only
liquidus evaluate --model data/models/v1-nohl.json --coins holdout --jobs 3
```

The target is three-exchange liquidations: hourly where Coinalyze has hourly data, daily totals before
that. `--target chd` uses the public cryptohftdata hourly tables instead; `--fit-end` and `--coins`
change the window and the coin set.

**How close is a refit to v1?** Coinalyze keeps hourly data for about 80 days, so v1's hourly rows (which
we accumulated over months) cannot be downloaded again. With today's data the refit's weights differ
from v1's by up to 6 % (class shares within one percentage point); given v1's own data record, the same
code reproduces v1's weights to 1e-6. Scores on the 10 holdout coins (2025-11-01 to 2026-10-01, same data
for all three):

| Model                                         | 1h    | 4h    | 12h   | 24h   |
| --------------------------------------------- | ----- | ----- | ----- | ----- |
| v1 (frozen)                                   | 0.760 | 0.789 | 0.816 | 0.833 |
| `liquidus train` (refit, Hyperliquid prior) | 0.760 | 0.789 | 0.816 | 0.833 |
| `liquidus train --no-hl-prior`              | 0.760 | 0.787 | 0.813 | 0.830 |

Without the Hyperliquid prior the model loses up to 0.0034 R² and needs 22 instead of 8 free weights per
side. Its long side also moves weight into the long-lived class (46 % instead of 20 %): liquidation data
alone separates the lifetime classes only weakly, and the prior fixes their leverage mix from observed
positions.

## Using the model from Python

```python
from liquidus.data import dataset
from liquidus.model import Grid, simulate
from liquidus.model.spec import load_model

model = load_model("v1")
kernel = model.kernel_for("BTCUSDT")  # leverage axis scaled to the coin's maximum
hourly = dataset.hourly("BTCUSDT", liquidations="chd")
bars = dataset.fivemin(hourly, "BTCUSDT")  # 5-minute simulation input
grid = Grid.for_data(bars["low"], bars["high"], pad=kernel.max_finite_delta + 0.05)

swept = {"L": 0.0, "S": 0.0}
for side, cls in model.classes:  # ("L", 30m), ("L", 5d), ..., ("S", 6mo)
    r = simulate(bars, grid, kernel, cls.decay_per_hour, step_hours=model.step_hours)
    swept[side] = swept[side] + (r.XL if side == "L" else r.XS) @ cls.coef
# swept["L"]: modelled long liquidations per 5-minute bar (model units; see liquidus.evaluate for calibration)
```

Pass bucket weights as `theta_L` / `theta_S` (with `rec_every`) to `simulate` to also record the heatmap
density on the price grid.

## Repository layout

```
src/liquidus/
  model/        kernel (leverage -> liquidation distance), closure (lifetimes, FOMO, OI-driven closing),
                simulate (the numba core), grid, spec (model files)
  models/v1/    model.json (every fitted number), hl_prior.json (Hyperliquid leverage mix)
  data/         store (CSV files), binance, coinalyze, chd (public archive), venues, dataset (model inputs)
  fit.py        Poisson deviance, pseudo-R², non-negative Poisson regression
  evaluate.py   validation against real liquidations
  train.py      pooled fit of the leverage weights (`liquidus train`); models/v1/train.json has v1's settings
  chart.py      the chart model (recorded heatmap, calibrated amounts, cache)
  server.py     `liquidus serve` (`--plugins` folders add indicators)
  web/          the chart page (lightweight-charts) and indicator plug-ins
  cli.py        the `liquidus` command
tests/          unit tests and the v1 golden test
docs/           whitepaper, validation results, freeze record
```

## Limitations

- **Open interest is the anchor.** New positions are inferred from Binance OI. Where OI data is missing
  (for example a Binance gap from 30 Jun to 27 Jul 2026 on most coins), the model sees no new positions.
- **Binance inputs, three-exchange target.** Positions are placed from Binance OI and liquidations; Bybit
  and OKX positions are assumed to sit at similar distances.
- **Positions far from liquidation are invisible.** Cross-margin accounts with spare collateral are
  liquidated far beyond their nominal leverage and rarely appear in liquidation data. The long-lived class
  is capped at 30x for this reason.
- **Short squeezes are harder.** The short side scores consistently lower than the long side.
- **Exchange reporting.** Binance publishes at most one liquidation per symbol per second, so its numbers
  are a lower bound in the biggest hours.
- **Calibration lags.** Daily scales come from the previous 120 days; a sudden regime change takes days
  to absorb.
- **Training data.** v1 was fitted on accumulated Coinalyze data that cannot be redistributed. The
  evaluation is exactly reproducible; a refit on today's data is close to v1 but not identical
  (see [Training](#training)).
- **Not financial advice.** The map shows conditional amounts, not probabilities of price paths.

## Roadmap

- Sub-hour timeframes (5m, 15m, 30m) and a live, still-forming bar in the local chart.
- Forward-test result for v1 (after 1 Jan 2027).
- `liquidus hl-prior`: rebuild the Hyperliquid leverage prior from raw data.

## Contributing

Bug reports, data sources, stronger baselines, model ideas with evidence and documentation are all
welcome. Please read [CONTRIBUTING.md](https://github.com/bunyaminAkcay/liquidus/blob/main/CONTRIBUTING.md) first. In short:

- Model changes come with `liquidus evaluate` numbers before and after, on both coin sets.
- No look-ahead: a prediction for an hour may only use data from before that hour.
- v1 is frozen. A test pins its output; a change that alters it becomes a new model version.
- A one-time [Contributor License Agreement](https://github.com/bunyaminAkcay/liquidus/blob/main/CLA.md) is required before a pull request can be merged.

## License

[Elastic License 2.0](https://github.com/bunyaminAkcay/liquidus/blob/main/LICENSE). You may use, copy, modify and self-host liquidus, including for your own
trading. You may not offer it to third parties as a hosted or managed service, and you may not remove the
licensing notices. See [NOTICE](https://github.com/bunyaminAkcay/liquidus/blob/main/NOTICE).

## Citing

If you use liquidus in research, please cite it with its DOI, [10.5281/zenodo.25162435](https://doi.org/10.5281/zenodo.25162435) (all versions; Zenodo
also lists a DOI per release). GitHub's "Cite this repository" button gives the same entry from
[CITATION.cff](https://github.com/bunyaminAkcay/liquidus/blob/main/CITATION.cff):

```bibtex
@software{akcay_liquidus,
  author  = {Akcay, Bunyamin},
  title   = {liquidus: a liquidation heatmap fitted to and validated against real liquidations},
  year    = {2026},
  doi     = {10.5281/zenodo.25162435},
  url     = {https://github.com/bunyaminAkcay/liquidus}
}
```

## AI assistance

liquidus was developed with the help of an AI assistant (Claude Opus 5.5, Anthropic). The author reviewed
the design, the tests and the results and is responsible for them; every number above can be reproduced
with the commands in this README.


---

**📡 free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
