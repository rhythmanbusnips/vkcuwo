# liquidus: a liquidation heatmap fitted to and validated against real liquidations

Bunyamin Akcay. Version 1.0 draft, December 2026.
Code: <https://github.com/bunyaminAkcay/liquidus> · Hosted chart: <https://liquidus.app> · DOI: [10.5281/zenodo.25162435](https://doi.org/10.5281/zenodo.25162435)

## Abstract

Liquidation heatmaps are widely used in crypto derivatives trading to show where leveraged positions would
be force-closed. Almost all of them place positions at a few fixed leverage levels around recent prices
and are never compared with the liquidations that actually happen. We describe liquidus, a simulation of
the leveraged order book of a perpetual futures market driven by open interest, price and liquidations,
with a leverage structure learned from 17 months of hourly liquidations on Binance, Bybit and OKX and
constrained by the observed leverage of about 198,000 Hyperliquid accounts. A daily, strictly
backward-looking calibration converts the simulated swept mass into coins. On 10 coins that were not used
to fit the model, over 11 months (November 2025 to September 2026), the model explains 76 % of the Poisson
deviance of hourly liquidations (83 % of daily), against 69 % (75 %) for a baseline that uses price
breakouts, intrahour moves and volume with the same calibration. The gain over this baseline is positive
on 19 of 20 coin-sides, with a 95 % day-block bootstrap interval of +0.061 to +0.089 at the hourly level.
All numbers are reproducible from public data with one command. The model evaluated here (v1) was frozen
and timestamped on the Bitcoin blockchain before its forward test.

## 1. Introduction

A perpetual futures position at leverage *l* is liquidated when its losses consume the margin. Because
the liquidation price is a deterministic function of entry price and leverage, the open positions of a
market define a distribution of liquidation prices. Large liquidation clusters matter: forced market
orders amplify price moves, and traders want to know how much forced selling or buying lies in the way of a
move.

Exchanges do not publish their positions. Public heatmaps therefore guess them, typically by assuming that
recent volume or open interest was opened at a handful of leverage levels (10x, 25x, 50x, 100x) and drawing
the implied liquidation prices. Such maps are rarely, if ever, validated. Whether they say anything about
real liquidations beyond what the price path already implies is an open question.

liquidus takes the opposite approach: a simple, explicit mechanism for where positions open, how long they
live and when they are liquidated; free parameters fitted to real liquidations; and a validation protocol
that compares the map with what happened, against strong baselines, on coins and periods not used for
fitting.

### 1.1 Related approaches

Published liquidation heatmaps fall into two groups. *Leverage-level maps* project recent volume or
open-interest changes to the liquidation prices of a few assumed leverages (for example 10x, 25x, 50x and
100x) and fade them with time. *Order-book and position snapshots* show resting orders or, on exchanges
with public positions such as Hyperliquid, actual positions; these are exact for one venue but do not
cover the centralised exchanges where most leverage sits. To our knowledge neither kind has been scored
against realised liquidations in public. liquidus belongs to the first group in mechanism but replaces the
assumed leverages, lifetimes and scales with fitted ones and publishes its validation.

### 1.2 Contributions

1. A linear-in-parameters simulation of the leveraged book of each side (long, short) with leverage
   buckets and lifetime classes, driven by open interest, price and liquidations (Section 3).
2. A pooled Poisson fit of the leverage structure on 12 coins and three exchanges, constrained by
   leverage observed on Hyperliquid (Section 4).
3. A reproducible validation on public data with a price-based baseline that isolates what the map adds
   (Sections 5 and 6), and a frozen, timestamped model for a forward test.

## 2. Data

| Data | Source | Use |
|---|---|---|
| 1-, 5-minute and hourly candles | Binance USDT-M futures public archive (data.binance.vision) | price path, volume |
| Open interest, 5-minute | Binance futures metrics archive | opening flow, closure |
| Liquidations, hourly, Binance + Bybit + OKX | Coinalyze API (fit, live chart); cryptohftdata archive (validation) | fit target, calibration, opening flow |
| Liquidations, daily | Coinalyze API | fit target before hourly data starts |
| Maximum leverage per coin | Binance leverage brackets | kernel scaling |
| Positions with leverage and holding time | Hyperliquid (about 198,000 BTC accounts, Oct 2025 - Jan 2026) | leverage prior, FOMO check |

Liquidations are in the base asset (coins). Bybit and OKX quantities are converted to Binance units (OKX
contracts via the contract value; e.g. 1000PEPE counts thousands of PEPE). A missing hour inside a source's
coverage means zero liquidations. Days on which the public archive is incomplete (Bybit 38 days, Binance
2, OKX 2), found by comparing daily totals of all coins with Coinalyze, are excluded from validation.

Binance reports at most one liquidation per symbol per second; in the largest hours its counts are a lower
bound. Summing three exchanges reduces both this and venue-specific noise.

**Open-interest cleaning.** The model derives position openings from changes in open interest, so a single
bad point (for example a drop to zero and back) would open a whole market's worth of fake positions. The
5-minute series is cleaned with deliberately narrow rules, so that real crashes are untouched: values
<= 0 are removed; a value repeated three or more times in a row is treated as frozen; one-point spikes
more than 2 % away from both neighbours (in the same direction, while the neighbours agree within 1 %) are
removed; and a known exchange-wide error on 15 October 2026 (about 46 symbols jumping between two levels)
is masked. Removed points are interpolated.

## 3. Model

### 3.1 State

Prices are represented on a log grid x = ln(price) with step dx = 0.0005 (about 0.05 %). For each side
s in {L, S}, each lifetime class j and each leverage bucket k, the simulation keeps a density
rho_{s,j,k}(x): the open position mass (in coins) whose liquidation price is at x. Simulation steps are
5-minute bars, from each coin's listing (or after the last hole in the candle archive), so that long-lived
classes are warmed up.

### 3.2 Leverage kernel

For an isolated-margin linear contract with entry price e, leverage l and maintenance margin rate m:

    long:  p_liq = e (1 - 1/l) / (1 - m)       ->  x_liq = x_e - dL(l),  dL(l) = -ln((1 - 1/l) / (1 - m))
    short: p_liq = e (1 + 1/l) / (1 + m)       ->  x_liq = x_e + dS(l),  dS(l) =  ln((1 + 1/l) / (1 + m))

v1 uses m = 0.4 % and K = 11 bucket centres l_k in {1, 1.5, 2, 3.5, 6, 10, 17, 30, 50, 85, 125}. Each bucket
is a Gaussian on the ln(l) axis with width sigma = 0.3, discretised with 21 points on z in [-2, 2];
sub-leverages outside [1.25, l_max] are dropped and the bucket is renormalised (clipping to the boundary
would pile mass on one leverage and draw an artificial line). A 1x long is never liquidated and is kept
as a separate, unliquidatable mass.

Coins with a lower exchange maximum l_max get a compressed axis: with s = ln(l_max) / ln(125), centres
become l_k^s, the width sigma s and the lower bound 1.25^s.

Entry prices are dispersed around the bar's prices: every sub-point is shifted by a 3-point Gauss-Hermite
rule at {-sqrt(3), 0, +sqrt(3)} sigma_e with weights {1/6, 2/3, 1/6}, sigma_e = 0.3 % in ln units.

### 3.3 Opening flow

Open interest counts every contract once; each open contract has one long and one short holder. For
5-minute step t, the newly opened mass on side s is

    A_{s,t} = max(0, OI_t - OI_{t-1} + h_t OI_{t-1} + Liq_{s,t})

where h_t OI_{t-1} replaces the positions that closed voluntarily (Section 3.4) and Liq_{s,t} replaces the
positions of side s liquidated in the step (both reduce open interest without being a decision to reduce
exposure). Hourly Binance liquidations are spread over the hour's 5-minute bars by volume. The new mass is
spread uniformly over the bar's range [ln low_t, ln high_t] and shifted by the liquidation distance of each
leverage sub-point.

### 3.4 Lifetimes, FOMO and closure

Each lifetime class j has a mean lifetime tau_j and an hourly decay h_j = 1 - exp(-1/tau_j). v1 uses three
classes per side:

| Side | Short-lived | Mid-lived | Long-lived |
|---|---|---|---|
| Long | 30 minutes | 5 days | 4,500 hours (about 6 months) |
| Short | 15 minutes | 2 days | 4,500 hours |

The lifetimes were chosen in earlier research: a fit with 32 candidate lifetimes per side showed where weight
concentrates, and ablations removed classes whose removal did not lower the validation score.

**FOMO multiplier.** In volatile markets positions are opened and closed faster. With v_t the realised
volatility of 5-minute log returns over the last day divided by that over the last 30 days (both lagged
by one step),

    m_t = max(M - (M - m_0) exp(-k v_t), 0.05),   M = 7.40, m_0 = -0.035, k = 0.135

and both the decay (h -> h m_t) and the replacement term of the opening flow use m_t. The curve was first
fitted freely (one multiplier per volatility bin, refitted against the liquidation data), summarised by
this saturating formula, and then checked against four months of Hyperliquid trading,
where new-position rates agreed with it up to about 1.7 times normal volatility; in the most extreme hours
real traders opened fewer positions than the curve implies.

**Global closure.** When open interest falls by more than liquidations and normal decay explain, some
positions closed early. For each full hour and side,

    a = sum over the hour of (dOI + Liq_s + OI m_t sum_j(w_j h_j))

where w_j are reference shares of the book held by each class (long 0.2 / 13.9 / 86 %, short 0.1 / 10.9 /
89 %). If a < 0, every class of the side is multiplied by 1 - min(-a / OI, 0.5) at the end of the hour,
so the cut only affects later hours.

### 3.5 Sweep

At each step, before decay and deposit, all long mass at x >= ln(low_t) and all short mass at
x <= ln(high_t) is liquidated and removed (a bin is swept when the price reaches its centre). Mass
deposited at step t can be swept at t + 1 at the earliest. The swept mass of bucket k of class j at step t
is X_{s,j,t,k}.

### 3.6 Output

Each (class, bucket) pair is simulated with the full opening flow, so the model is linear in the bucket
weights c_{s,j,k}:

    G_{s,t} = sum_j sum_k c_{s,j,k} X_{s,j,t,k}           (swept mass, model units)

The heatmap shown on the chart is the corresponding weighted density sum_j sum_k c_{s,j,k} rho_{s,j,k}(x)
at the end of each hour.

### 3.7 Computation

The simulation is compiled with numba. Decay is applied lazily: each side's grid stores rho / S with a
running product S of the keep factors, so a step only touches the bins it sweeps or deposits into, and the
grid is rescaled when S becomes tiny. Each lifetime class is one pass over the data. A coin with six years
of 5-minute bars (about 650,000 steps) takes roughly one to two minutes for all classes on one CPU core,
including calibration.

## 4. Estimation

### 4.1 Hyperliquid leverage prior

On Hyperliquid every position's leverage and liquidation price is public. From the account histories of
about 198,000 BTC accounts we measured, for positions grouped by holding time, the share of position mass
in each of the 11 leverage buckets. For the short- and mid-lived classes this mix is used as fixed: the
class has one free weight, and its buckets are the Hyperliquid mix restricted to the class's leverage band
(30 min / 15 min classes: 10x-125x; 5 d / 2 d classes: 3.5x-125x). The prior file ships with the model
(`models/v1/hl_prior.json`).

Long-lived positions on Hyperliquid are dominated by cross-margin accounts whose effective liquidation
distance is far from their nominal leverage, so the long-lived class is not tied to the prior. Its buckets
are free within 1x-30x, in groups that share one coefficient: {1, 1.5, 2}, {3.5}, {6}, {10}, {17}, {30}.

### 4.2 Pooled Poisson fit

For coin i, the expected liquidations per hour are modelled as

    lambda_{i,t} = s_i G_{i,t}(c) + beta_{i,0} + beta_{i,1} volume_{i,t}

with shared shape c (the free class weights and long-lived groups), per-coin scale s_i and baseline beta_i.
Hourly rows are used on days with complete hourly liquidation data; earlier days enter as daily totals.
Each block (hourly, daily) of each coin is weighted by the inverse of its null deviance so that coins and
frequencies count equally. The objective is the summed Poisson deviance, minimised under c >= 0 by
alternating a joint non-negative fit of (c, beta) with per-coin fits of (s_i, beta_i), normalising the
geometric mean of s_i to one. Optimisation uses L-BFGS-B with bounds.

v1 was fitted on 12 coins (BTC, ETH, ZEC, SOL, HYPE, XRP, NEAR, BNB, 1000PEPE, DOGE, ENA, AKE) with
three-exchange liquidations up to 27 November 2026.

### 4.3 Fitted structure

Share of each class in the fitted weights, and the leverage mix inside it:

| Side | Class | Share | Leverage mix (share of class) |
|---|---|---|---|
| Long | 30 min | 9 % | 10x 24 %, 17x 39 %, 30x 20 %, 50x 13 %, 85x 4 %, 125x 1 % |
| Long | 5 days | 71 % | 6x 17 %, 10x 33 %, 17x 24 %, 30x 16 %, 50x 7 %, 85x 2 %, 125x 1 % |
| Long | 6 months | 20 % | 3.5x 100 % |
| Short | 15 min | 6 % | 17x 52 %, 30x 22 %, 50x 15 %, 85x 5 %, 125x 4 %, 10x 3 % |
| Short | 2 days | 55 % | 17x 35 %, 10x 25 %, 50x 14 %, 30x 14 %, 85x 5 %, 6x 3 %, 125x 3 % |
| Short | 6 months | 39 % | 1-2x 67 %, 6x 30 %, 3.5x 3 % |

Free parameters of the leverage structure: 16 (per side: two class weights and six long-lived groups).
Chosen by scans, not by this fit: the six lifetimes, the three FOMO parameters, the closure shares, the
entry dispersion and the leverage bands.

## 5. Calibration and evaluation protocol

### 5.1 Daily calibration

The simulation's units are arbitrary and its scale drifts, so the live chart and the evaluation convert
G into coins with a rolling regression. For every UTC day d and side, a non-negative Poisson regression is
fitted on the hours of the previous 120 days (weights halving every 10 days; at least 30 days of data in
the last 60), with design

    [G_t, OI_t e_t, OI_t e_t^2, 1, volume_t]

where e_t is the intrahour excursion (ln(open/low) for longs, ln(high/open) for shorts): positions opened
and liquidated within the same hour, which a 5-minute map cannot see. The coefficients predict day d. No
information from day d or later enters.

### 5.2 From the map to displayed amounts

The chart answers "if price moves by f from here, how much is liquidated on the way?". For a bar ending at
hour t, C_t(f) is the map's mass between the close and close x (1 - f) (longs) or close x (1 + f) (shorts).
For f in {1 %, 2 %, 5 %}, every past hour at which price later reached that level within 24 hours is an
event, with ratio q = (real liquidations from t + 1 until the level was hit) / C_t(f). The displayed
amount is C_t(f) times the 25th, 50th and 75th percentile of q over events completed in the previous
30 days (at least 10 events, after a 14-day warm-up). In earlier tests the median ratio of real to
displayed amounts was 1.0-1.2, and the 25-75 % range contained 38-47 % of outcomes (target 50 %).

### 5.3 Baselines

Both baselines use exactly the same procedure with G replaced:

- **price**: [b24_t, b24_t volume_t, b240_t, OI e, OI e^2, 1, volume], where bN_t is how far the 5-minute
  low broke below the lowest low of the previous N hours (above the highest high for shorts), summed over
  the hour. This is the best simple competitor we found: liquidations happen when price breaks recent
  ranges, and this baseline knows that.
- **volume**: [1, volume], previous 60 days, unweighted.

The difference "v1 minus price" therefore measures what the simulated leverage structure adds beyond the
price path and volume.

### 5.4 Metric

Predicted and real liquidations are summed into UTC-aligned 1h, 4h, 12h and 24h candles (only candles
whose hours are all covered). For each coin and side, the score is the Poisson pseudo-R^2

    R^2 = 1 - D(y, lambda) / D(y, mean(y)),   D(y, lambda) = 2 sum(y ln(y / lambda) - (y - lambda))

the deviance-based R^2 for count-like data (Cameron and Windmeijer, 1996). Scores are averaged over coins
and sides. Confidence intervals for differences come from 2,000 bootstrap resamples of whole UTC days
(a block bootstrap, Kunsch 1989), resampling the same days for all coins.

### 5.5 Data and window

Target and liquidation input come from the public cryptohftdata archive; candles and open interest from
Binance's public archive. Window: 1 November 2025 to 1 October 2026. All of it is reproduced by
`liquidus evaluate`.

## 6. Results

### 6.1 Hold-out coins

UNI, SUI, ADA, WLD, PUMP, INJ, TRUMP, TAO, LIT, FIL: never used in fitting.

| Candle | v1 | price | volume | v1 - price [95 % CI] | v1 long / short |
|---|---|---|---|---|---|
| 1h  | 0.760 | 0.687 | 0.429 | +0.073 [+0.061, +0.089] | 0.797 / 0.724 |
| 4h  | 0.789 | 0.712 | 0.454 | +0.077 [+0.061, +0.099] | 0.823 / 0.754 |
| 12h | 0.816 | 0.736 | 0.487 | +0.080 [+0.060, +0.109] | 0.845 / 0.787 |
| 24h | 0.833 | 0.746 | 0.498 | +0.087 [+0.062, +0.123] | 0.854 / 0.812 |

v1 beats the price baseline on 19 of 20 coin-sides at every timeframe (all but LIT short).

### 6.2 Fit coins

| Candle | v1 | price | volume | v1 - price [95 % CI] | v1 long / short |
|---|---|---|---|---|---|
| 1h  | 0.822 | 0.771 | 0.447 | +0.052 [+0.045, +0.061] | 0.841 / 0.803 |
| 4h  | 0.849 | 0.798 | 0.463 | +0.051 [+0.042, +0.063] | 0.865 / 0.833 |
| 12h | 0.869 | 0.818 | 0.477 | +0.051 [+0.039, +0.067] | 0.885 / 0.853 |
| 24h | 0.878 | 0.823 | 0.473 | +0.056 [+0.041, +0.079] | 0.894 / 0.863 |

The window lies inside the fitting period, so this table measures fit. v1 loses to the price baseline on
AKE short (all candles), BTC short (4h and longer) and BTC long (12h and 24h): for BTC, the most liquid
market, price breakouts already explain most daily liquidation totals.

### 6.3 Observations

- The gain over price is larger on hold-out coins than on fit coins, mainly because the price baseline is
  weaker there; the leverage structure transfers across coins with only a per-day scale.
- Long liquidations are consistently easier than short ones (hourly 0.80 vs 0.72 on hold-out coins).
- Most of the explained deviance comes from price itself. The map's contribution is concentrated in hours
  with large moves, where two moves of equal size liquidate very different amounts depending on how much
  leverage built up on the way.

### 6.4 Sensitivity: same-hour liquidation input

The opening flow uses Binance liquidations of the same hour (Section 3.3), and Binance liquidations are
part of the target. Mass deposited early in an hour can be swept later in the same hour, so this is a
potential within-hour leak. Lagging the liquidation input by one hour (`liquidus evaluate --liq-lag 1`)
changes the scores by at most 0.0003:

| Candle | Hold-out: same hour -> lagged | Fit coins: same hour -> lagged |
|---|---|---|
| 1h  | 0.7602 -> 0.7599 | 0.8222 -> 0.8220 |
| 4h  | 0.7889 -> 0.7887 | 0.8487 -> 0.8485 |
| 12h | 0.8159 -> 0.8158 | 0.8688 -> 0.8687 |
| 24h | 0.8329 -> 0.8328 | 0.8782 -> 0.8781 |

The results do not depend on same-hour liquidation information.

## 7. Evidence from earlier model versions

These checks were run on earlier versions of the model with the same mechanism; they are reported for
context, not as v1 results.

- **Real positions.** Against snapshots of 2,500-3,400 real BTC positions on Hyperliquid, the fitted
  structure was 4-5 times closer to the real liquidation-price distribution than a classic fixed-leverage
  map (10x / 25x / 50x / 100x), including on a snapshot taken after the model was finished.
- **No magnet effect.** Three pre-registered tests on BTC and ETH (which side is hit first, a race to the
  nearest large cluster, and whether levels with clusters are reached more often than equally distant
  levels without) showed no significant attraction of price to liquidation clusters.
- **Calibration.** Median actual / predicted ratio was 1.0-1.2; the 25-75 % range contained 40-47 % of
  outcomes (target 50 %), so displayed ranges are slightly too narrow.

### 7.1 Reported misses

Ideas that did not hold, reported so that nobody needs to try them again blindly:

- A grid search over kernel parameters improved validation scores but did not replicate on the test
  period; the simpler model was kept.
- A single long-history fit drifted in scale over time; this is why the scale is now recalibrated daily
  and only the shape is shared.
- Adding trading volume (including aggressive buying or selling) to the price baseline barely changed it:
  volume tells little beyond the price move.
- Wider entry-price dispersion (0.6 % instead of 0.3 %) lowered the scores.
- Richer rules were tried and left out of v1: a separate lifetime class for positions opened in volatile
  periods, a correction for liquidations counted twice by the closure rule, funding-based hedging and
  take-profit closing. Removing the first two from the previous model did not lower the scores.

## 8. Limitations

- New positions are inferred from Binance open interest only; the target covers three exchanges. Bybit and
  OKX positions are assumed to be distributed like Binance's.
- Where Binance open interest is missing (most coins, 30 June - 27 July 2026), no positions are opened.
- Cross-margin positions with spare collateral sit far from their nominal liquidation price and are
  largely invisible; the long-lived class is capped at 30x for this reason.
- The daily calibration needs 30 days of liquidation history; newly listed coins start uncalibrated.
- Training used accumulated Coinalyze data that cannot be redistributed. The fit can be repeated with the
  public archive, but the result will differ slightly from v1; the evaluation is exactly reproducible.
- Model selection (lifetimes, FOMO, bands, entry dispersion) looked at hold-out scores, so the hold-out
  results are somewhat optimistic. The forward test (Section 9) is the clean test.

## 9. Reproducibility and the forward test

The code, the model file and the validation outputs are in the repository. `tests/test_v1_golden.py` pins
the simulation to output generated by the frozen research code. `liquidus train` refits the weights; given
v1's own data record it reproduces them to a relative 1e-6. Coinalyze keeps hourly data for only about 80
days, so the months of hourly rows v1 was fitted on cannot be downloaded again: a refit on data
downloaded today differs from v1's weights by up to 6 % and scores the same on the holdout coins (within
0.0002 R²). Without the Hyperliquid prior (`--no-hl-prior`, 22 instead of 8 weights per side) the holdout
R² drops by up to 0.0034.

v1 (research name s1e3) was frozen on 7 December 2026. The SHA-256 of a commitment file listing every
frozen file was timestamped on the Bitcoin blockchain with OpenTimestamps before the forward-test window
(9 December 2026 to 1 January 2027) started, together with the pass/fail rules. The result will be added to
this paper whatever it shows. Details: `docs/freeze/v1.md`.

## 10. Code and data availability

Source code, the v1 model file, the Hyperliquid prior, the validation outputs and this paper:
<https://github.com/bunyaminAkcay/liquidus> (Elastic License 2.0). Binance candles and open interest:
<https://data.binance.vision>. Liquidation events: <https://www.cryptohftdata.com> (free account).
Recent liquidations for the live chart: <https://coinalyze.net> (free API key). The commands in the
repository's README reproduce every table in Section 6.

## AI assistance

The code, the analyses and the text of this paper were developed with the help of an AI assistant
(Claude Opus 5.5, Anthropic). All design decisions, the experiments' pass/fail rules and the final text
were reviewed by the author, who takes full responsibility for the content. Every number reported here is
produced by the code in the repository and can be reproduced with the commands in its README.

## References

- Byrd, R. H., Lu, P., Nocedal, J., and Zhu, C. (1995). A limited memory algorithm for bound constrained
  optimization. *SIAM Journal on Scientific Computing*, 16(5), 1190-1208.
- Cameron, A. C., and Windmeijer, F. A. G. (1996). R-squared measures for count data regression models with
  applications to health-care utilization. *Journal of Business & Economic Statistics*, 14(2), 209-220.
- Efron, B., and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Kunsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of
  Statistics*, 17(3), 1217-1241.
- OpenTimestamps. https://opentimestamps.org
