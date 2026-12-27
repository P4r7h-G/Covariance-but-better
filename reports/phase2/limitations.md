# Phase II Limitations

Ordered by how directly each limitation qualifies the confirmatory conclusions in [`confirmation.md`](confirmation.md).

## 1. Synthetic contracts and model-based evaluation

No observed market option prices were used in either the simulation study or the real-pair study. Every contract is a synthetic at-the-money (or grid-specified) two-asset exchange option valued with Margrabe's closed-form formula:

- In simulation, option prices are scored against a known simulated future variance path (an infeasible **ORACLE** reference).
- In the 2020–2026 real-pair confirmation, "pricing error" compares the model price implied by each estimator's 63-day variance forecast with the model price implied by realised 63-day spread variance, and the hedging premium uses that same realised variance.
- Neither study tests market implied volatilities, option bid–ask spreads, discrete strikes, dividends during the option life beyond total-return adjustments, borrow fees, financing spreads, or live trading profitability.

## 2. Small high-correlation real-pair sample (6 pairs) and date concentration

After applying the pre-registered open-period screen (`2010-07-01..2015-12-31`: 21-day variance ratio `< 2.0`, synchronous close, tradable assets, \(\ge 252\) returns, and development correlation \(\rho \ge 0.90\)), only **6 pairs** qualified for the primary real-pair stratum `eligible_high_rho`: `NWSA/NWS`, `SPY/IWM`, `SPY/QQQ`, `SPY/RSP`, `XLE/VDE`, and `XLK/VGT` (480 contracts across 80 rolling start dates from January 2020 to August 2026).

- Because the estimation window (`252` trading days, 12 steps) and option horizon (`63` trading days, 3 steps) overlap across consecutive monthly start dates, 80 dates represent far fewer than 80 independent episodes.
- Five start dates (concentrated around the early-2020 volatility shock) account for `23.3%` of `lw_cc` squared pricing error, `48.9%` of `direct_sample` squared error, and `50.4%` of `direct_garch` squared error. Block-bootstrap intervals with `block_dates = 12` (and sensitivity checks at `6` and `15`) account for serial dependence, but cannot substitute for a larger cross-section of independent high-correlation pairs.

## 3. Pair-level dispersion within `eligible_high_rho`

The pooled real-pair `H1_real` headline (`+150.35%`, `+86.54 bp` for `lw_cc` vs `direct_sample`) averages over very different pair magnitudes:

- **Small absolute and percentage gaps on the three `SPY` index-ETF pairs:** `SPY/IWM` (`+5.2%`, `+4.12 bp`), `SPY/QQQ` (`+21.3%`, `+13.35 bp`), and `SPY/RSP` (`+23.6%`, `+13.25 bp`).
- **Large percentage and basis-point effects concentrated in near-duplicate sector ETFs and share classes:** `XLE/VDE` (`+877.6%`, `+159.29 bp`) and `XLK/VGT` (`+577.7%`, `+112.15 bp`) dominate the percentage error, together with `NWSA/NWS` (`+215.8%`, `+164.96 bp`).

Although all 6 of 6 high-\(\rho\) pairs worsen under `lw_cc` (leave-one-pair-out range `[+117.4%, +193.8%]`) and 24 of 26 eligible pairs worsen overall, the size of the economic penalty depends strongly on how close the two assets are to true substitutes. For `H2_real` (`c3_combo` vs `direct_garch`), 5 of 6 high-\(\rho\) pairs slightly favour `direct_garch` (`+0.48%` to `+3.85%`), with only `SPY/IWM` (`-0.73%`) favouring `c3_combo`.

## 4. Reversal of hedging results at 10 bp transaction costs

Frictionless daily hedging (`0 bps` cost) confirms that constant-correlation shrinkage degrades delta hedging in both simulation (`S5`: `lw_cc` vs `direct_sample` `+106.50%`, `+24.24 bp`) and sealed real pairs (`+21.76%`, `+7.78 bp`, `p = 0.046`). However, at **10 bps proportional transaction costs**, the ranking reverses completely:

- **Real `eligible_high_rho` (`10 bps`):** `lw_cc` beats `direct_sample` by **`-21.11%`** (`95% CI [-25.38%, -17.16%]`, `-16.67 bp`, `p = 0.0004`), because `lw_cc` cuts hedge turnover from `7.02x` to `5.62x`.
- **Simulation (`core factor, rho >= 0.90`, `10 bps`):** `lw_cc` achieves `69.63 bp` hedging RMSE, beating both `direct_sample` (`80.12 bp`, `-14.57%`) and the infeasible **ORACLE** true-variance hedge (`78.01 bp`, `-12.35%`).

Overestimating spread variance flattens option gamma and damps daily rebalancing—acting like an accidental Leland volatility adjustment when trading costs are material. Lower pricing RMSE therefore does not automatically translate into lower net hedged error once transaction costs are introduced, and a proper cost-aware hedging study would require explicit transaction-cost-adjusted hedging bands or Leland-type volatility adjustments rather than frictionless Black–Scholes/Margrabe deltas.

## 5. Pairs where the diffusion pricing model does not apply (`model_does_not_apply`)

Twenty-four synchronous pairs (`1,920` sealed contracts)—including same-index ETF pairs (`SPY/IVV`, `IVV/VOO`, `IWM/VTWO`, `GLD/IAU`, `MDY/IJH`), ETF-versus-index pairs, `BRK-A/BRK-B`, Toronto dual listings, and close-index ETFs (`AGG/BND`, `HYG/JNK`, `EFA/VEA`, `EEM/VWO`, `VNQ/IYR`)—failed the pre-registered variance-ratio screen (`vr21 >= 2.0` on `2010-07-01..2015-12-31`, reaching `11` to `22` for same-index ETFs) or involved untradable indices.

For these pairs, daily spread changes are dominated by mean-reverting microstructure and tracking noise rather than Brownian motion. Scaling daily spread variance linearly to a 63-day option severely misprices the spread for **every** estimator, including `direct_sample` and `direct_garch`. Those 24 pairs were therefore excluded from confirmatory testing and reported separately in `confirmation.md`. Consequently, Phase II's confirmatory real-pair evidence applies strictly to correlated pairs whose spreads behave approximately like diffusions over monthly horizons, not to ultra-tight arbitrage spreads where mean-reversion models are required.

## 6. Asynchronous cross-time-zone dual listings

Eight non-Toronto dual listings—London (`BP`, `HSBC`, `RIO`), continental Europe (`SAP`, `ASML`, `NVS`), Sydney (`BHP`), and Tokyo (`TM`)—close 4.5 hours to half a trading day apart from New York. Asynchronous close times inject a non-scaling variance term \(2\delta\sigma^2\) into every spread return regardless of horizon, producing sealed 21-day variance ratios of `9.54` (`HSBC/HSBA.L`) to `15.37` (`ASML/ASML.AS`) and depressing 1-day correlations (`0.353–0.925`) far below 21-day correlations (`0.941–0.995`). Multi-day return windows shrink but do not remove this bias for near-duplicate pairs. These 8 pairs are reported descriptively only; testing them properly would require synchronous intraday quotes and matching spot FX rates.

## 7. Survivorship bias and vendor data adjustments

Of the 78 pairs (148 symbols) written into [`configs/phase2_pair_universe.yaml`](../../configs/phase2_pair_universe.yaml) before download, only 64 pairs (131 symbols) had usable data:

- **No delisted or acquired company survived the download:** 17 symbols (`LBRDK`, `DISCA`, `DISCK`, `PARAA`, `RDS-A`, `RDS-B`, `BBL`, `^XNDX`, `^DJITR`, `EQR`, `AVB`, `HES`, `MRO`, `PXD`, `DFS`, `WBA`, `K`) returned no data, and two reused tickers (`PARA`, `UN`) had to be excluded. The surviving pairs therefore suffer from survivorship bias.
- **Vendor corrections and FX alignment:** Several Yahoo Finance corporate-action, split, dividend-unit, and bad-print anomalies required documented export fixes (see [`pair_data.md`](pair_data.md)), and the 1-day FX alignment for CAD, GBP, EUR, and CHF was calibrated on pre-2020 open data rather than verified against official synchronous closing fixings.
- **Partial overlap with version 1's calendar window:** Although none of the Phase II tickers appeared in version 1's historical universe, both real-data tests span the 2020–2026 period and share common market-wide shocks (notably March 2020).

## 8. Yahoo Finance data terms and reproducibility constraints

Real-pair prices come from a single opt-in Yahoo Finance download (`yfinance 1.9.0`, 27 December 2026) stored locally under `data/raw/phase2/` and excluded from Git and release bundles. Yahoo Finance restricts automated collection and redistribution; anyone reproducing the real-pair results must verify that their data access complies with applicable terms or substitute a licensed institutional feed with point-in-time delisted histories and official closing FX rates.

## 9. Protocol provenance: version 1 vs. Phase II

As documented in [`audit.md`](audit.md) (Finding M4), **version 1's protocol history cannot be proven from git alone**: all version 1 validation, sealed test, and historical runs executed locally on a dirty `4813733` working tree, `source_sha256` changed between `run_test.json`, `historical/run.json`, and tag `v1.0`, and all version 1 artifacts plus two post-test reporting fixes entered Git in a single post-hoc commit (`b5145e0`). Independent replay confirmed 19 of 19 sampled version 1 sealed test replicates bit-for-bit, but Git history alone cannot cryptographically prove that version 1's test was never previewed before that commit.

Phase II corrected this workflow by committing and pushing `protocol.json`, `protocol_seal.json`, `protocol.md`, configs, and decision code on a clean tree (`b401ebe01408fa3d19f4b308fd7a1dc560a4ed837e778fcb10d94c9c027cf1dd`) *before* opening confirmation seeds or sealed 2020–2026 pair data, and recording confirmation access in `confirmation_access_log.json`. Even so, Phase II's pre-registration remains self-hosted in Git rather than lodged with an independent third-party registry.
