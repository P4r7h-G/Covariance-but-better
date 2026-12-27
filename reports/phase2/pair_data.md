# Phase II price data

Source: Yahoo Finance through yfinance 1.9.0, one request per ticker on 27 December 2026. Prices cover 3 January 2007 to 30 November 2026.
They are stored in `data/raw/phase2` and are not in the repository or the release ZIP. Yahoo restricts automated collection
and redistribution, so anyone repeating this must check that their use is permitted.

- Universe: [`configs/phase2_pair_universe.yaml`](../../configs/phase2_pair_universe.yaml), written before the download. Its hash is in the local manifest.
- Script: `python scripts/phase2_download_prices.py --accept-yahoo-terms`; add `--check-only` instead to rebuild checks offline.

## Main points

1. **64 of 78 pairs have data.** 131 of 148 symbols downloaded, and two of those now belong to other companies.
2. **No delisted company survived the download.** The study therefore still has survivorship bias.
3. **Real near-duplicates do not follow the pricing model.** The spread between, say, two S&P 500 funds is mostly daily pricing noise that
   reverses. Its variance hardly grows with time, whereas the exchange-option formula assumes it grows in proportion.
4. **Prices from 2020 are sealed.** They were checked one ticker at a time. No volatility, correlation, spread or estimator result was computed on them.

## Pairs

"Complete" means data in all three periods. No pair was removed for its correlation or its results.

| Category | Complete | Later start | No usable data |
| --- | --- | --- | --- |
| Share classes | BRK-A/B, HEI/HEI-A, LEN/LEN-B, BF-B/BF-A, CENT/CENTA, RUSHA/B, NWSA/NWS (2013-06), GOOGL/GOOG (2014-04) | Z/ZG (2015-08), UAA/UA (2016-04), FOXA/FOX (2019-03) | LBRDK/LBRDA, DISCA/DISCK, PARA/PARAA, RDS-A/B, BHP/BBL, UL/UN |
| Related ETFs | SPY/IVV, IVV/VOO, IWM/VTWO, GLD/IAU, MDY/IJH, AGG/BND, HYG/JNK, EFA/VEA, EEM/VWO, VNQ/IYR, XLK/VGT, XLE/VDE, SPY/RSP, SPY/QQQ, XLF/KRE, SPY/IWM | QQQ/QQQM (2020-10, sealed period only) | None |
| ETF and index | SPY/^GSPC, SPY/^SP500TR, QQQ/^NDX, IWM/^RUT, IWM/^RUTTR, DIA/^DJI | None | QQQ/^XNDX, DIA/^DJITR |
| Same sector | V/MA, UPS/FDX, CSX/NSC, USB/PNC, LMT/NOC, AMAT/LRCX, TXN/ADI, DHI/PHM, DAL/UAL, WM/RSG, XEL/WEC, MCO/SPGI, VLO/MPC (2011-06), F/GM (2010-11), CL/KMB, AMGN/GILD, MO/PM, TGT/DG | None | EQR/AVB, HES/MRO, PXD/DVN, COF/DFS, CVS/WBA, GIS/K |
| Dual listings | RY, TD, ENB, CNI (Toronto); BP, HSBC, RIO (London); SAP, ASML, NVS (Europe); BHP (Sydney); TM (Tokyo) | None | None |

17 symbols returned nothing: LBRDK, DISCA, DISCK, PARAA, RDS-A, RDS-B, BBL, ^XNDX, ^DJITR, EQR, AVB, HES, MRO, PXD, DFS, WBA and K.
Each was asked for once and not retried.

## Vendor errors and what was done

The saved downloads are unchanged. Corrections apply only to the exported files, are listed at the top of the script, and are tested.

| Problem | Effect if missed | Treatment |
| --- | --- | --- |
| `PARA` and `UN` are reused symbols | Prices of an unrelated company | Excluded |
| `GOOG` before April 2014 repeats the A share | A false perfect match | Starts 2014-04-03 |
| `UA`, `Z` begin with when-issued trading | Thin early prices | Start at distribution of the new class |
| `BF-A` has a 1.339 split on 2018-02-07 that never happened | False 33% one-day rise | Split undone |
| `^RUTTR` bad print on 2015-10-20 | False 26% fall and recovery | Price dropped, leaving a gap |
| `ASML.AS` lacks the November 2012 capital repayment | False 21% fall | That date dropped in both listings |
| London adjusted closes subtract dividends 100 times too small | Dividends almost ignored | Adjusted close not used; returns built from close and dividend |
| `Close` already includes splits | Splits counted twice | Exported split factor is 1 |
| Exchange rate dated *t* matches the previous day's American and European close | Canadian spread volatility of 11-12% instead of about 4% | Next row used for CAD, GBP, EUR and CHF |
| 2009 rights issues at RIO and HSBC are adjusted in one listing only | False 13-16% shift | Start dual listings in July 2010 |

The exchange-rate alignment was found on 2010-2015 data and gave similar Canadian spread volatility (3-4%) on 2016-2019. It could not be checked after 2019 without
opening sealed data. Official noon or closing rates would be safer.

Other checks: no duplicate dates, and no missing-session, stale-price or zero-volume failures except in the excluded `PARA`. The
35% jump list contains recorded corporate actions and moves in the 2008-2009 and 2020 crises, plus single-company falls; none was removed. Exchanges with fewer
than three tickers (Xetra, Amsterdam, Zurich, Sydney, Tokyo) have no calendar cross-check.

## Does the spread behave like the pricing model?

The ratio below is the variance of daily spread changes divided by the per-day variance of 21-day changes. A random walk gives about 1. A
value near 21 means the daily changes almost fully reverse. Development and validation years only.

| Pairs | 2010-07 to 2015 | 2016 to 2019 |
| --- | --- | --- |
| Same-index funds: SPY/IVV, IVV/VOO, IWM/VTWO, GLD/IAU, MDY/IJH | 11 to 22 | 4 to 18 |
| Funds against their index | 6 to 21 | 3 to 19 |
| BRK-A/BRK-B | 11.7 | 9.4 |
| Other share classes | 1.7 to 4.8 | 1.1 to 4.0 |
| Canadian dual listings | 7.6 to 9.4 | 8.4 to 12.5 |
| Other dual listings | 8.6 to 14.9 | 5.5 to 12.2 |
| Funds on close but different indices: AGG/BND, HYG/JNK, EFA/VEA, EEM/VWO, VNQ/IYR | 2.0 to 5.1 | 1.3 to 5.6 |
| Overlapping funds: XLK/VGT, XLE/VDE, SPY/RSP, SPY/QQQ, XLF/KRE, SPY/IWM | 1.0 to 1.7 | 1.0 to 1.5 |
| Same-sector pairs | 1.0 to 1.8 | 0.8 to 1.9 |

For the first group, scaling daily variance up to a 63-day option greatly overstates its value **for every estimator**, direct ones included. This is
a failure of the random-walk assumption, not evidence for or against shrinkage. These ratios are noisy, so they should guide a rule rather than rank pairs.

**Suggested rule, to be fixed in the protocol before any real-data estimator result is seen:** test the pricing question only on pairs with
a 21-day ratio below 2 in the development years. Report the rest separately as "model does not apply", not as failures of shrinkage. In the development years 26 pairs
pass: 18 same-sector pairs, the 6 overlapping funds, HEI/HEI-A and NWSA/NWS (borderline at 1.97, from a short history).

## Dividends in index pairs

`^GSPC`, `^NDX`, `^RUT` and `^DJI` leave out dividends; fund returns here include them. Use `^SP500TR` and `^RUTTR` where possible. For QQQ and DIA,
no total-return index was available, so compare price-only fund returns with the price index. An index cannot be traded, so these pairs suit variance forecasts, not hedging results.

## Dual listings

- **Toronto pairs** close with New York and are the cleanest group. The remaining gap is the exchange-rate time stamp.
- **London and continental pairs** close about 4.5 hours before New York. **Sydney and Tokyo** do not overlap with New York at all.
- If closes are apart by a fraction \(\delta\) of a day's variance \(\sigma^2\), every spread change carries an extra \(2\delta\sigma^2\), whatever its length. Against a true daily spread variance of
  \(2\sigma^2(1-\rho)\), using \(k\)-day returns makes \(1-\rho\) look larger by \(\delta/k\). With \(\delta=0.2\) and \(k=5\) that is 0.04, more than the whole of \(1-\rho\) at
  \(\rho=0.97\). Five-day returns reduce the problem but **do not solve it** for near-duplicates.
- **Recommendation:** report cross-time-zone pairs descriptively, with 1, 5, 10 and 21-day results side by side, and keep them out of any confirmatory test. Prices taken at the same moment would be needed to do better.

## Dates

| Period | Contracts start and expire within | Notes |
| --- | --- | --- |
| Development | July 2011 to December 2015 | First 252-day window starts in July 2010, after the 2009 rights issues |
| Validation | January 2016 to December 2019 | Selection and rules are frozen here |
| Confirmation | January 2020 to November 2026 | Sealed; opened once |

The configuration file, written before the download, starts development in 2009. The later start is recommended because of the rights issues.

None of these tickers was in version 1's universe, so their 2020-2026 prices have not been tested in this project. They are not fully independent of version 1:
both contain the 2020 crash and other market-wide events. The version 1 stocks were already tested on 2020-2026 and are not fresh.
