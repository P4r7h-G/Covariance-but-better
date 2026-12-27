# External data sources and tools

Checked on 26 December 2026. Licence and terms summaries are a plain reading of the
linked pages, not legal advice, and the pages can change.

## Summary

- The core project should stay on synthetic data. It needs none of the sources below.
- The supplied NIFTY option chain parses cleanly and is good enough to demonstrate a
  risk-neutral adapter. It cannot identify implied correlation or support a hedging backtest.
- No free equity source found here clearly allows long history, local storage and public
  research use together. Massive's free tier is the suggested default for the optional
  downloader because its terms allow API access and local storage, but it covers only two years.
- QuantLib is worth using as an independent pricing check. scikit-learn and `arch` cover
  most of the conventional estimators; DCC still has to be implemented and tested here.

## 1. NIFTY option chain supplied by the user

File: `option-chain-ED-NIFTY-29-Dec-2026.csv`, 26,184 bytes. It is read from its original
location and is **not** in this repository. Adapter: `src/covariancelab/data/nse_option_chain.py`.

### Layout

| Item | Finding |
| --- | --- |
| Rows | A `CALLS` / `PUTS` banner row, a column-name row, then one row per strike |
| Columns | Calls left, strike in the middle, puts mirrored on the right, with an empty column at each edge |
| Fields | Open interest, change in open interest, volume, IV (percent), last price, change, bid and ask with quantities |
| Numbers | Quoted, with Indian digit grouping such as `1,23,456` |
| Missing marker | `-` |
| Not in the file | Snapshot time, underlying level, interest rate, contract multiplier, expiry (only in the file name) |

### Snapshot date

The file was saved on Saturday 26 December 2026. NSE was closed on Friday 25 December
([NSE circular FAOP71777](https://nsearchives.nseindia.com/content/circulars/FAOP71777.pdf)),
so the quotes should date from the close on Thursday 24 December, five calendar days before
expiry. The date is still an inference, because the file does not state it.

### Quality and implied volatility

Figures calculated from the file are withheld here because NSE's terms restrict distribution (see
Terms below). In summary:

- Near-the-money quotes are clean and satisfy put-call parity closely. Far strikes are illiquid,
  with wide spreads and stale last prices.
- The reported IV column is unreliable: put and call IVs at the same strike disagree. Recomputing
  from mid quotes with a put-call-parity forward removes nearly all of the gap.

**Use recomputed IVs, not the reported column.** `nse_option_chain.py` contains the functions
needed to repeat these checks on your own download.

### What it can and cannot support

| Purpose | Verdict |
| --- | --- |
| Demonstrating the option-chain adapter and its quality checks | Suitable |
| One index smile and a rough risk-neutral index variance for one expiry | Suitable, with the caveats above |
| Implied correlation or dispersion | Not possible: there are no constituent options or index weights |
| Hedging backtest | Not possible: there is one snapshot and no price path |
| Validating basket prices or the covariance estimators | Not possible: index options alone do not reveal the covariance matrix |
| General conclusions about volatility | Weak: one date, one expiry, five days to go |

Even with constituent options, index and single-stock variances identify only one average
correlation per expiry, not the full matrix.

### Files that would make it useful

1. The NSE F&O UDiFF bhavcopy for the same date. NSE lists
   `BhavCopy_NSE_FO_0_0_0_20261224_F_0000.csv.zip` on its
   [derivatives reports page](https://www.nse.in/all-reports-derivatives). It was not downloaded or
   inspected. It is expected to hold end-of-day index and stock option prices without bid and ask;
   confirm this before relying on it.
2. NIFTY 50 constituent weights for that date.
3. Constituent and index closing prices, corporate actions and expected dividends.
4. A rupee interest-rate curve.
5. For any backtest, the same files for every day over many expiries.

### Terms

[NSE's terms of use](https://www.nse.in/static/nse-terms-of-use) prohibit copying or distributing
site data without written permission and prohibit automated collection. They also say site data may
not be used for "any gaming, virtual trading or simulation activities". Whether an offline research
backtest falls under that wording is unclear. NSE separately publishes a
[list of data available for non-commercial academic research](https://nsearchives.nseindia.com/web/sites/default/files/inline-files/Data%20list%20under%20NSE%20Data%20Sharing%20Policy%20for%20Research%20and%20Analysis_20250728.pdf).

Keep the file and any row-level extract out of the repository, the release ZIP and the dashboard.
Ask NSE before publishing results built on its data.

## 2. awesome-quant shortlist

Source: [wilsonfreitas/awesome-quant](https://github.com/wilsonfreitas/awesome-quant). The README
was searched for covariance, GARCH, option-pricing and market-data entries. Activity dates are the
last repository push or package release seen on 26 December 2026. None of these packages was
installed or run for this review.

### Covariance and dynamic correlation

| Project | Licence | Activity | Fit | Verdict |
| --- | --- | --- | --- | --- |
| [scikit-learn](https://scikit-learn.org/stable/modules/covariance.html) (already required) | BSD-3-Clause | 1.10.0, Dec 2026 | Ledoit-Wolf toward scaled identity, OAS. Not the constant-correlation target | **Use** |
| [arch](https://github.com/bashtage/arch) (already required) | NCSA | 9.0.0, Nov 2026 | Univariate GARCH and bootstrap tools. Its README lists no DCC model | **Use** for the first DCC stage and block bootstrap |
| [skfolio](https://github.com/skfolio/skfolio) | BSD-3-Clause | 1.18.6, Dec 2026 | Denoised, Ledoit-Wolf, OAS and EWMA covariance | **Cross-check only** |
| [PyPortfolioOpt](https://github.com/PyPortfolio/PyPortfolioOpt) | MIT | 1.6.0, Feb 2026 | Sample, semi- and exponential covariance, shrinkage | **Cross-check only**, for the constant-correlation target |
| [Riskfolio-Lib](https://github.com/dcajasn/Riskfolio-Lib) | BSD-3-Clause | 8.0.2, Dec 2026 | Portfolio optimisation; more than this project needs | **Skip** |
| [rmgarch](https://github.com/alexiosg/rmgarch) | GPL-3 | Pushed Sep 2026 | Established DCC implementation, in R | **Cross-check only**, run separately; do not copy code |
| [covFactorModel](https://github.com/dppalomar/covFactorModel) | GPL-3.0 | Last push Mar 2019 | Factor covariance in R | **Skip** |

No verified Python implementation of nonlinear shrinkage was found on the list. The analytical
formula in Ledoit and Wolf (2020) should be implemented directly and tested against published
properties, or labelled unverified.

### Option pricing

| Project | Licence | Activity | Fit | Verdict |
| --- | --- | --- | --- | --- |
| [QuantLib](https://github.com/lballabio/QuantLib) | BSD-3-Clause | 1.44.1, Dec 2026 | Black-Scholes, [Margrabe](https://www.quantlib.org/reference/class_quant_lib_1_1_analytic_european_margrabe_engine.html), and [basket engines](https://www.quantlib.org/reference/group__basketengines.html) including Kirk, Stulz (two-asset min/max) and Monte Carlo | **Cross-check only**, as an optional test dependency |
| [vollib](https://github.com/vollib/vollib) | MIT | 1.0.11, Jun 2026 | Single-asset prices, IV and Greeks. `py_vollib` imports are deprecated in its favour | **Skip**; QuantLib covers it |
| [FinancePy](https://github.com/domokane/FinancePy) | GPL-3.0-or-later | 1.1.3, Dec 2026 | Broad derivatives library | **Skip**; copyleft and overlaps QuantLib |
| [fypy](https://github.com/jkirkby3/fypy) | MIT | Last push Feb 2025 | Advanced single-asset models | **Skip** |
| [Python_Option_Pricing](https://github.com/dedwards25/Python_Option_Pricing) | MIT | Last push May 2025 | Black-Scholes and Kirk spread formulas | **Skip**; QuantLib is the stronger reference |

### Equity prices

| Source | Access and terms | Fit | Verdict |
| --- | --- | --- | --- |
| [Massive](https://massive.com/) Stocks Basic (formerly Polygon.io) | Free key, 5 calls a minute, [two years of daily bars](https://massive.com/knowledge-base/article/how-much-historical-stock-data-does-massive-have). [Terms](https://massive.com/legal/market-data-terms-of-service) allow download and storage for personal, non-commercial use; no sharing | [Split-adjusted only](https://massive.com/knowledge-base/article/is-massives-stock-data-adjusted-for-splits-or-dividends); add dividends yourself | **Use** as the suggested default |
| [Tiingo](https://www.tiingo.com/about/pricing) | Free tier has 30+ years and 500 symbols a month, but [its terms](https://www.tiingo.com/tos/) ban saving the data **or anything derived from it**. Paid plans start at $30 a month and allow storage while active, and publication of aggregate backtest statistics | Dividend- and split-adjusted, with some delisted names from about 2014 | **Skip** on the free tier; **best option found** if paid |
| [yfinance](https://github.com/ranaroussi/yfinance) | Library is Apache-2.0. It says the Yahoo API is for personal use, and [Yahoo's terms](https://legal.yahoo.com/ie/en/yahoo/terms/otos/index.html) prohibit automated collection without permission | Long history, easy to use, no key | **Skip** as the default; opt-in only with a clear warning |
| [defeatbeta-api](https://github.com/defeat-beta/defeatbeta-api) | Apache-2.0 code; its price data comes from Yahoo | Same underlying rights question | **Skip** |
| [pandas-datareader](https://github.com/pydata/pandas-datareader) with Stooq | Stooq [reader reported removed](https://stockmarketstack.com/tools/stooq) in 0.11.0; Stooq [now needs a key](https://github.com/pydata/pandas-datareader/issues/1012) and [bans redistribution](https://stooq.com/terms.html) | Unreliable for scripts | **Skip** |
| [jugaad-data](https://github.com/jugaad-py/jugaad-data) (India) | Package licence is listed as "YOLO"; it automates NSE downloads | Prices and F&O bhavcopy | **Skip**; conflicts with NSE's ban on automated collection |
| [nsetools](https://github.com/vsjha18/nsetools) (India) | MIT; last push Mar 2025 | Live quotes, not history | **Skip** |

### Option prices

The first two sources below are not on the awesome-quant list. They came from a separate search.

| Source | Access and terms | Fit | Verdict |
| --- | --- | --- | --- |
| [DoltHub `post-no-preference/options`](https://www.dolthub.com/repositories/post-no-preference/options) | Free. The page treats the facts as public domain and applies CC BY-SA 4.0 to any copyright in their arrangement. It does not say where the quotes came from | US single stocks and ETFs including SPY, with bid, ask, IV and Greeks | **Cross-check only** until coverage and provenance are checked |
| [OptionsDX SPX chains](https://www.optionsdx.com/product/spx-option-chain/) | Account needed. A [third-party check](https://github.com/navnoorthapar/vol-system-dashboard/blob/main/DATA_SOURCES.md) found end-of-day files for 2010 to 2023 priced at $0 and no data licence in the terms | Index options | **Cross-check only**; keep files private |
| NSE F&O bhavcopy | See section 1 | Expected to cover index and stock options without bid or ask; not inspected | Manual download only, after checking permission |

SPY and its larger constituents from DoltHub are the most promising free route to an
implied-correlation study. These are American options, so early exercise and dividends would need
handling. Only the project page was read: the database was not queried, so coverage is unconfirmed.

## 3. Recommended historical pipeline

1. Accept a user-supplied CSV of prices first. This works with any source the user is licensed for.
2. Offer Massive Stocks Basic as the optional downloader, with the key read from an environment
   variable. Download unadjusted bars plus splits and dividends, and build total returns explicitly.
3. Write downloads to an ignored local folder. Record source, date, tickers and cleaning steps in
   metadata. Never commit raw prices.
4. Treat the result as a short case study. Two years is about 500 daily returns, which is too few
   for 100 assets with separate development, validation and test periods.
5. For a serious historical test, use a paid or institutional source with longer history and
   delisted companies.

Massive's terms expressly allow keeping your own analyses for personal purposes. They do not
clearly address publishing aggregate results, so confirm that with Massive before release.
A fixed list of today's large companies also has survivorship bias whichever source is used.
