# Phase II development log

Entries are added in order. Every estimator variant tried is listed here, including failures. All results in this log
are from **development** and **validation** splits only and are **NOT confirmatory**.

## Entry 1: candidate list, written before any development simulation was run

The question for each candidate is why it could beat a direct estimate of the spread variance \(v\).

| Candidate | Definition | Reason it could help | Expected weakness |
| --- | --- | --- | --- |
| C1 gated log shrinkage (`c1_gated_log`) | Shrink \(\log \hat v\) toward the constant-correlation target with weight \(V / (V + \text{gap}^2)\) | Backs off when the target is implausible, avoiding shrinkage bias | One target and one contract: gains only when the target is nearly right |
| C2 peer empirical Bayes (`c2_peer_eb`) | Shrink \(\log \hat v\) toward the mean of other tightly linked pairs, weighted by between-peer dispersion | Uses cross-sectional information a single spread does not contain | Useless without similar peers; gain depends on peer homogeneity |
| C3 log average (`c3_combo`) | Geometric mean of `direct_sample` and `direct_garch` spread variances | Forecast combination: low sampling variance meets GARCH reactivity | Trails the better component when one regime clearly dominates |
| C4 Kalman filter (`c4_kalman`) | Version 1's log-variance Kalman filter applied to the spread | Shrinks recent spread variance toward its long-run level by a fitted amount | Five-day block log-variance observations are noisy |
| C5 (`c5_combo_eb`) | C2 empirical-Bayes peer shrinkage applied to C3 | Combines time-series combination with cross-sectional peer pooling | Inherits both weaknesses |

Rules fixed before any development simulation was run:

- No further candidates after development results are seen. The peer kernel width (factor of 4), minimum of 3 peers, and
  equal 50/50 log weights in C3 are fixed.
- Selection uses **validation simulation data only**: lowest mean log ATM price RMSE over core cells with \(\rho \ge 0.90\).
- EWMA decay (\(\lambda \in \{0.94, 0.97, 0.99\}\)) is chosen once on validation for both the matrix and direct versions.
- If no candidate beats the strongest direct benchmark meaningfully on validation data, the protocol states that a null
  result (equivalence within \(\pm 5\%\)) is expected.

## Entry 2: development and validation simulation results (`phase2_research`, 200 replicates each, NOT confirmatory)

**Bug fix recorded:** In the initial development and validation raw parquets, `v_match` for direct and candidate
estimators had been stored in misaligned column order. Because direct and candidate estimators have no separate marginal
volatilities, `v_match` is identically equal to `v` by definition; `analysis.get_data` repairs this deterministically
when loading.

**Simulation summary (311 cells, 200 replicates each, core \(\rho \ge 0.90\) ATM pricing):**

| Estimator | Dev vs `direct_garch` (95% CI) | Val vs `direct_garch` (95% CI) | Notes |
| --- | --- | --- | --- |
| `c3_combo` (**SELECTED**) | -0.61% [-2.82%, +1.42%] | **-1.53% [-3.52%, +0.56%]** | #1 on validation; chosen for protocol |
| `direct_garch` (strongest direct) | 0.00% (benchmark) | 0.00% (benchmark) | Strongest direct benchmark on both splits |
| `direct_sample` (= `sample`) | +1.36% [-3.08%, +5.06%] | +0.52% [-3.05%, +4.09%] | Algebraically identical to `sample` |
| `ds_price_cv` | +1.45% [-3.01%, +5.18%] | +0.58% [-3.01%, +4.16%] | Collapses near `direct_sample` |
| `ds_combined` (v1 choice) | +1.65% [-2.84%, +5.40%] | +0.74% [-2.80%, +4.31%] | Collapses near `direct_sample` |
| `c1_gated_log` | +2.71% [-1.93%, +6.51%] | +1.29% [-2.29%, +4.94%] | Backs off; no gain over direct |
| `c4_kalman` | -1.97% [-5.53%, +1.61%] | +2.82% [-0.81%, +6.26%] | Ranked #1 on dev, fell to +2.82% worse on val |
| `dcc` | +4.07% [-1.21%, +8.54%] | +4.15% [-0.79%, +8.09%] | Worse than direct GARCH on both splits |
| `c5_combo_eb` | +12.06% [+8.59%, +15.11%] | +11.47% [+8.46%, +14.27%] | Peer dispersion biases focal spread |
| `direct_ewma_0.99` (= `ewma_0.99`) | +9.64% [+4.67%, +14.64%] | +12.92% [+8.97%, +17.08%] | Best EWMA decay (\(\lambda=0.99\) beats 0.97, 0.94) |
| `c2_peer_eb` | +14.26% [+8.83%, +18.85%] | +13.72% [+9.19%, +17.90%] | Peer shrinkage adds bias across non-peer structures |
| `nls` | +25.47% [+18.37%, +32.32%] | +28.03% [+22.82%, +33.87%] | Nonlinear shrinkage still inflates spread variance |
| `lw_identity` | +469.1% [+435.3%, +506.5%] | +521.5% [+490.8%, +558.6%] | Severe shrinkage bias |
| `lw_cc` | +1,274.8% [+1,196.3%, +1,362.7%] | +1,389.0% [+1,316.3%, +1,474.3%] | Severe shrinkage bias; 95–96% of MSE is squared bias |
| `factor_pca` | +1,929.1% [+1,810.7%, +2,060.8%] | +2,081.9% [+1,972.8%, +2,215.2%] | Omits idiosyncratic pair common factor |

**Selection frozen on validation:**
- Candidate: **`c3_combo`** (log average of `direct_sample` and `direct_garch`). Note that `c4_kalman` ranked first on
  development (-1.97%) but degraded to +2.82% worse on validation, illustrating why freezing on validation is essential.
- Strongest direct benchmark: **`direct_garch`**.
- EWMA decay: **`0.99`** (dominant over 0.97 and 0.94 on both development and validation).
- Expected H2 outcome on confirmation: **null / equivalent within \(\pm 5\%\)** (validation H2 on \(\rho \in \{0.95, 0.98, 0.99\}\)
  is \(-1.45\%\), 95% CI \([-3.43\%, +0.62\%]\), \(-0.03\) bp).

## Entry 3: real-pair integration, development-only screening, and open-period results (NOT confirmatory)

Fresh Yahoo Finance prices for all 5 pair categories (avoiding all version 1 tickers) were integrated from
`data/raw/phase2/export/open/` (`development`: 2011-07 to 2015-12; `validation`: 2016-01 to 2019-12). Sealed 2020-2026
files under `data/raw/phase2/export/sealed/` were **never read or inspected**.

- **Development-only variance-ratio screen (`2011-07-01` to `2015-12-31`, `k = 21` days, `< 2.0`, \(\ge 252\) returns):**
  - 28 **eligible** synchronous, tradable pairs: 8 high-correlation (`rho_dev >= 0.90`: `XLK/VGT`, `XLE/VDE`, `SPY/RSP`,
    `SPY/QQQ`, `SPY/IWM`, `VNQ/IYR`, `NWSA/NWS`, `LEN/LEN-B`) and 20 moderate-correlation (`rho_dev < 0.90`: 18
    `same_sector` pairs + `XLF/KRE` + `HEI/HEI-A`). *(Note: screening on `2010-07..2015-12` instead yields 26 pairs, moving
    borderline `VNQ/IYR` [2.02] and `LEN/LEN-B` [2.51] out of eligible.)*
  - 22 **model does not apply** synchronous pairs (`vr21 >= 2.0` or untradable index): same-index ETFs (`SPY/IVV`,
    `IVV/VOO`, `IWM/VTWO`, `GLD/IAU`, `MDY/IJH`), bond/international ETFs (`AGG/BND`, `HYG/JNK`, `EFA/VEA`, `EEM/VWO`),
    `BRK-A/BRK-B` and 5 other share classes, 4 Toronto dual listings (`vr21` 6.0–7.6), and 4 canonical `etf_index` pairs
    (`SPY/^SP500TR`, `IWM/^RUTTR`, price-only `QQQ/^NDX` and `DIA/^DJI`).
  - 8 **descriptive asynchronous** non-Toronto dual listings (London, Europe, Sydney, Tokyo): reported descriptively
    across 1, 5, 10, and 21-day horizons only.
  - 1 late-start (`Z/ZG`, 95 dev days) and 15 missing-data pairs (delisted/merged tickers absent from Yahoo).
- **Open-period real-pair validation (2016–2019, `block_dates = 12`, NOT confirmatory):**
  - On `eligible_high_rho` (360 contracts, 45 start dates): `lw_cc` vs `direct_sample` adds **+237.4%** (95% CI
    `[+194.9%, +276.9%]`, **+63.78 bp** `[+50.00, +79.46]`) to pricing RMSE and **+90.3%** (`[+70.6%, +105.2%]`,
    `+12.51 bp`) to daily hedging RMSE.
  - On `eligible_moderate_rho` (900 contracts): `lw_cc` adds only **+18.8%** (`+18.34 bp`) to pricing RMSE and **-1.1%**
    (`[-5.8%, +4.3%]`) to daily hedging RMSE—confirming both the correlation-amplification effect and the second-order
    hedging theory.
  - `c3_combo` vs `direct_garch` is essentially indistinguishable from zero: **+0.6%** (`[-0.9%, +1.6%]`) on
    `eligible_high_rho` and **-1.0%** (`[-2.8%, +0.3%]`) on `eligible_all`.
  *(Superseded by Entry 4 below under the pre-specified `2010-07-01` 26-pair screen and order-invariant DCC.)*

## Entry 4: Pre-seal audit remediation & 26-pair open-period recomputation (NOT confirmatory)

Following `reports/phase2/audit.md` and coordinator decisions (screen start `2010-07-01..2015-12-31`, `R = 1,000`), all
Phase II audit blockers were fixed in Phase II code only while leaving version 1 source files untouched:

1. **M1 (kink-split spread quadrature):** Implemented `spread_call_accurate` in `src/covariancelab/phase2/pricing.py`
   (kink-split 32-node composite Gauss–Legendre quadrature), verified to `< 1.6e-14` absolute error on all 720 audit
   `mpmath` spread checks and `< 1e-14` up to \(\rho = 0.9999\), unequal vols, and 1–91 day maturities. Existing Phase II
   simulation and real-pair runs price exchange options (\(K = 0\)) via exact closed-form Margrabe only (never v1's
   `spread_call`), so **simulation `H1`/`H2` numbers were unaffected by M1**.
2. **M2 (per-structure / per-regime / per-pair dispersion):** `protocol.evaluate` now writes per-structure, per-regime,
   per-cell quantiles/shares, and LORO/LOSO ranges (`dispersion_H1_H2.csv`), and `pairs.py` / `evaluate_real_pairs`
   write per-category, per-pair (`*_pair_dispersion.csv`), and leave-one-pair-out (LOPO) summaries alongside pooled CIs.
3. **M3 (bootstrap CI / \(p\)-value consistency):** Both `analysis.compare` and `pairs.block_compare` now invert the exact
   same percentile bootstrap distribution for CIs and \(p\)-values (`p_two_sided`, `p_a_better`, `p_a_worse`, plus `p_tost`
   for `H2`), removing the earlier normal-approximation \(z\)-test in `protocol.evaluate` for `S1`–`S6`. Real pairs keep
   `block_dates = 12` primary with `6` and `15` reported, plus `top5_date_share`.
4. **m1, m2, m3, m6:** Added `per_replicate_sobol_normals` (m1; Phase II scores closed-form Margrabe only), documented
   exact analytical Margrabe deltas / zero Levy basket hedging (m2), implemented permutation-invariant all-pairs composite
   DCC in `src/covariancelab/phase2/dcc.py` (`max_perm_diff < 1e-15`, m3), and normalised CRLF to LF for all protocol,
   config, and Phase II code hashes (m6). Note: stored Entry 2 simulation `dcc` rows (`S4`) preceded `phase2/dcc.py` and
   are superseded on confirmation; `H1`, `H2`, and selection (`c3_combo`, `direct_garch`, `ewma_0.99`) do not depend on `dcc`.
5. **Recomputed open-period validation figures (NOT confirmatory):**
   - **Simulation validation (`phase2_research/validation`, 200 reps, NOT confirmatory):**
     - `H1` (`lw_cc` vs `direct_sample`): **+1,174.56%** (`[+1,124.83%, +1,231.91%]`, **+227.48 bp**); by structure:
       `equi +2,070.8%`, `factor +999.5%`, `peers +767.5%` (`LOSO [+876.6%, +1,444.9%]`); by regime: `static +2,882.9%`,
       `student_t +2,426.2%`, `sv +538.4%`, `rho_switch +448.6%` (`LORO [+860.0%, +1,588.1%]`).
     - `H2` (`c3_combo` vs `direct_garch`): **-1.45%** (`95% CI [-3.46%, +0.62%]`, `90% CI [-3.17%, +0.40%]`, **-0.03 bp**,
       percentile `p_tost = 0.0003`, equivalent within \(\pm 5\%\)); by structure: `equi -1.50%`, `factor -1.42%`,
       `peers -1.42%`; by regime: `static -0.93%`, `student_t -5.84%`, `sv +1.12%`, `rho_switch +0.01%`.
   - **Real-pair open validation (`phase2_pairs/validation`, 2016–2019, 26-pair screen `2010-07-01..2015-12-31`, `block_dates = 12`, NOT confirmatory; supersedes Entry 3):**
     - Screen keeps **26 eligible pairs** (6 `eligible_high_rho`: `NWSA/NWS`, `XLK/VGT`, `XLE/VDE`, `SPY/RSP`, `SPY/QQQ`,
       `SPY/IWM`; 20 `eligible_moderate_rho`) and **24 `model_does_not_apply`** (`VNQ/IYR` `vr21 = 2.02` and `LEN/LEN-B`
       `vr21 = 2.51` fail).
     - `H1_real` (`lw_cc` vs `direct_sample`, `eligible_high_rho`, 270 contracts): **+186.68%** (`95% CI [+150.18%, +224.78%]`,
       `90% CI [+155.74%, +217.50%]`, **+51.29 bp** `[+41.72, +61.46]`, `p_two_sided = 0.0004`, `top5_date_share_a = 0.214`;
       6/6 pairs worsen, range `+6.6%` to `+410.0%`, `LOPO [+98.4%, +270.2%]`; `eligible_moderate_rho`: `+18.83%`).
       Supported across `block_dates = 6, 12, 15`.
     - `H2_real` (`c3_combo` vs `direct_garch`, `eligible_high_rho`): **+0.25%** (`95% CI [-1.35%, +1.41%]`,
       `90% CI [-1.09%, +1.24%]`, **+0.07 bp**, `p_two_sided = 0.7502`, equivalent within \(\pm 5\%\); `eligible_all`:
       `-1.05%`). Consistent across `block_dates = 6, 12, 15`.
     - Daily hedging (`lw_cc` vs `direct_sample`, `eligible_high_rho`): **+73.11%** (`[+50.57%, +89.59%]`, **+10.38 bp**,
       `p_two_sided = 0.0004`).
     - Open development (`2011–2015`, 6 `eligible_high_rho` pairs, `block_dates = 12`, NOT confirmatory): `H1_real`
       **+80.75%** (`[+58.58%, +115.90%]`, **+25.26 bp**, `p_two_sided = 0.0004`; 6/6 pairs worsen; `moderate_rho +30.68%`);
       `H2_real` **+2.28%** (`[-0.44%, +7.18%]`, `+0.68 bp`, `p_two_sided = 0.2240`; `eligible_all -0.39%`); hedging
       **+18.22%** (`[+6.65%, +41.50%]`, `+2.83 bp`).

