# Edge research: pre-registered hypotheses

Written before any of these tests were run. Rules, periods and pass criteria are fixed here and are not
changed after seeing results. Anything that changes later is recorded as a new hypothesis, not an edit.

Periods (daily data): development 2016-2021, validation 2022-2024, holdout 2025 onward (opened once, only for
hypotheses that pass both earlier periods). Costs: 5 bps per side for SPY/ETFs/large caps, 10 bps per side for
gap stocks. All signals use information available at the decision time; trades fill at the next open or close
as stated.

## H1. Calendar effects on SPY (cash in BIL otherwise)
- **H1a Turn of month:** hold SPY from the close of the last trading day of the month to the close of the
  3rd trading day of the next month.
- **H1b Overnight:** buy SPY at the close, sell at the next open, every day.
- **H1c Pre-holiday:** hold SPY from the close two trading days before a market holiday to the close of the
  day before it.
- Pass: Sharpe above SPY buy-and-hold in both development and validation, after costs.

## H2. Sector ETF short-term reversal
- Every Friday close, hold the 3 sector ETFs (XLK XLF XLE XLV XLI XLY XLP XLU XLB) with the worst 5-day
  return, equal weight, for one week.
- Pass: Sharpe above the equal-weight sector basket in both periods.

## H3. Sector ETF momentum (control: the classic version of a strategy that already failed on mixed ETFs)
- Each month end, hold the 3 sectors with the best 12-month return excluding the last month.
- Pass: same as H2.

## H4. Stocks in play: big gaps on heavy volume (broad universe incl. delisted where available)
Universe: US stocks priced over $5 with 20-day average dollar volume over $10M. A stock is "in play" on a day
when it opens at least 4% above (or below) the prior close and that day's volume is at least 2x its 20-day
average.
- **H4a Gap and go (up):** buy at the open, sell at the close the same day.
- **H4b Gap fade (up):** short at the open, cover at the close.
- **H4c Gap and go (down):** short at the open, cover at the close.
- **H4d Gap-down bounce:** buy at the open, sell at the close.
- **H4e Post-gap drift (up):** buy at the gap day's close, sell 5 trading days later.
- **H4f Post-gap drift (down):** short at the gap day's close, cover 5 trading days later.
- Note: same-day volume is only fully known at the close, so H4a-d use the 2x volume filter as an
  approximation of "heavy opening volume"; this is recorded as a known look-ahead in H4a-d, and H4e-f do not
  have it.
- Pass: mean net return per trade > 0 with t-statistic > 2 in development AND mean > 0 with t > 1.5 in
  validation, at least 100 trades in each.

## H5. Large-cap weekly reversal
- Same universe as H4 but only the 200 most liquid stocks each week. Every Friday close, buy the 10 worst
  5-day performers, hold one week, equal weight.
- Pass: Sharpe above the equal-weight 200-stock basket in both periods.

## Multiple testing
Twelve hypotheses are tested. At this count, one or two may pass by luck alone, so only the strongest
passer(s) go to the holdout, and only results that hold up there count.

## H6. Gap and go without look-ahead (added after H4 results, because H4a passed but has a known look-ahead)
H4a's volume filter uses the whole day's volume, which is not known at the open. These versions use only
information available at entry. Same universe, same 4% gap-up rule, same costs, same pass criteria as H4.
- **H6a No volume filter:** buy every 4%+ gap-up at the open, sell at the close.
- **H6b Opening-volume filter:** after the first 15 minutes (9:30-9:45), keep only stocks whose 15-minute volume
  is at least 20% of their 20-day average daily volume; buy at 9:45 (the first 15-minute bar's close), sell at the
  close.

## Results (development / validation), recorded after running
| Hypothesis | Result | Pass |
|---|---|---|
| H1a Turn of month | Sharpe 0.66 / 0.33 vs SPY 1.00 / 0.57 | no |
| H1b Overnight | Sharpe -1.12 / -1.99 (daily costs) | no |
| H1c Pre-holiday | Sharpe 0.39 / 2.01 vs SPY 1.00 / 0.57 | no |
| H2 Sector weekly reversal | Sharpe 0.46 / 0.36 vs basket 0.91 / 0.57 | no |
| H3 Sector momentum | Sharpe 0.71 / 0.72 vs basket 0.91 / 0.57 | no |
| H4a Gap and go (up), full-day volume | +0.54% / +0.83% per trade, t 2.38 / 2.39 | yes, but look-ahead |
| H4b Gap fade (up) | -0.94% / -1.23% | no |
| H4c Gap down, short | +0.74% / +0.15%, t 4.01 / 1.42 | no |
| H4d Gap-down bounce | -1.14% / -0.55% | no |
| H4e Post-gap drift up, 5 days | -0.45% / -0.57% | no |
| H4f Post-gap drift down, 5 days | +0.10% / -0.55% | no |
| H5 Large-cap weekly reversal | Sharpe 0.18 / 0.35 vs basket 0.97 / 0.35 | no |
| H6a Gap and go, no volume filter | -0.15% / -0.32%, t -9.1 / -5.1 | no |
| H6b Gap and go, opening volume, entry 9:45 | -0.38% / -0.18%, t -5.1 / -1.1 | no |

Conclusion: H4a's edge came from the same-day volume look-ahead; with only information available at entry
(H6a, H6b) gap-and-go loses money. No hypothesis passed honestly, so the holdout was not opened.

# Round 2: improving the live bot with bonds and gold (pre-registered before testing)

## H7. Multi-asset risk control
Assets: SPY (US stocks), IEF (7-10 year Treasuries), GLD (gold), BIL (T-bills, the cash). Same development /
validation / holdout periods, 5 bps per side, next-open execution through backtest.run, long only, never more
than 100% invested.
- **A (benchmark, the live bot):** SPY volatility target 15%, rest in BIL.
- **B (benchmark, static):** 60% SPY, 25% IEF, 15% GLD, rebalanced every month end.
- **H7a Bot + defensive sleeve:** the live bot's SPY weight unchanged; the part it moves out of SPY goes to IEF
  and GLD in equal halves, each only while it is above its 200-day average (otherwise that half stays in BIL).
- **H7b Risk parity, vol-targeted:** weekly (Friday), weights inverse to each asset's 60-day volatility, then
  scaled so the portfolio's 60-day volatility (from the 60-day covariance) is 10%, capped at 100%; rest in BIL.
- **H7c Trend-filtered risk parity:** as H7b without the 10% scaling (fully invested), but any asset below its
  200-day average is replaced by BIL.
- Pass: Sharpe above A's in BOTH development and validation, AND max drawdown no more than 2 percentage points
  worse than A's in either period. Only the best passer goes to the holdout, once.

## H7 results (development / validation), recorded after running
| Strategy | Annual return | Sharpe | Max drawdown | Pass |
|---|---|---|---|---|
| A. Live bot (benchmark) | 13.8% / 9.5% | 1.17 / 0.75 | -14.7% / -18.4% | (benchmark) |
| B. Static 60/25/15 | 12.8% / 6.6% | 1.28 / 0.61 | -20.0% / -21.0% | (benchmark) |
| H7a Bot + IEF/GLD sleeve | 14.0% / 9.3% | 1.17 / 0.73 | -18.5% / -19.4% | no |
| H7b Risk parity, 10% vol | 7.2% / 4.1% | 1.37 / 0.54 | -8.7% / -16.3% | no |
| H7c Trend-filtered risk parity | 5.6% / 3.5% | 1.24 / 0.63 | -6.6% / -5.8% | no |

No variant beat the live bot's Sharpe in both periods; in 2022 bonds fell with stocks, so the diversifiers did
not help in validation. The holdout was not opened. The live bot stays as it is.
