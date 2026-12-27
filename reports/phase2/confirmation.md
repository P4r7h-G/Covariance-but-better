# Phase II Confirmation Report

**Status:** **CONFIRMATORY** (single pre-registered run, completed once after sealing and committing)  
**Pre-registered protocol:** [`reports/phase2/protocol.md`](protocol.md) (`protocol.json` LF SHA-256 `3e9b05822bc79d1dc5849fd2079d57fc1890dc76fe7ab4ec41680d9941185c7a`)  
**Protocol seal:** [`results/metadata/phase2_research/protocol_seal.json`](../../results/metadata/phase2_research/protocol_seal.json) (LF SHA-256 `6f09d5fa67ec064163591fee98c9a53beaf494d7d08e7f2559cb914c6259fd35`)  
**Sealed commit:** `b401ebe01408fa3d19f4b308fd7a1dc560a4ed837e778fcb10d94c9c027cf1dd` (branch `phase-2`, verified clean prior to opening confirmation data)  
**Access log:** [`results/metadata/phase2_research/confirmation_access_log.json`](../../results/metadata/phase2_research/confirmation_access_log.json) (opened `2026-12-27T14:13:34+00:00`)

---

## 1. Executive Verdict

Under the pre-registered decision rule in `reports/phase2/protocol.md`, the overall Phase II confirmation verdict is:

> **Genuine weakness, remedied by direct estimation:** standard constant-correlation covariance shrinkage (`lw_cc`) induces a large, bias-dominated pricing error on at-the-money (ATM) exchange options for highly correlated pairs in **both** controlled simulations and sealed 2020–2026 real pairs (`H1` and `H1_real` both supported at one-sided \(\alpha = 0.05\)). However, the pre-selected targeted estimator (`c3_combo`) does **not** achieve a practically meaningful improvement over direct univariate GARCH spread-variance estimation (`direct_garch`): it is statistically better but below the 5% / 0.5 bp threshold in simulation (`-1.73%`, `-0.43 bp`) and slightly **worse** within the \(\pm 5\%\) equivalence margin on sealed real pairs (`+0.88%`, `+0.49 bp`). The remedy is therefore direct (or unshrunk) estimation of the spread itself; version 1's apparent gain over matrix shrinkage was an advantage over an unnecessarily general matrix benchmark.

### Summary of Pre-Registered Confirmatory Hypotheses

| Hypothesis | Study & Scope | Comparison (`a` vs `b`) | Relative RMSE (95% CI; 90% CI) | Absolute RMSE (95% CI) | \(p\)-value (percentile) | Pre-Registered Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| **H1 (Primary)** | Simulation (`R = 1,000`, core \(\rho \in \{0.95, 0.98, 0.99\}\), 72 cells) | `lw_cc` vs `direct_sample` | **+1,116.10%** (`[+1,090.70%, +1,143.12%]`; 90% `[+1,094.84%, +1,138.98%]`) | **+226.91 bp** (`[+224.94, +228.85]`; `diff_lo90 = +225.23 bp`) | `0.0002` (two-sided) | **SUPPORTED** (all 3 conditions pass; all 3 structures & 4 regimes pass) |
| **H1\_real (Primary, Real Data)** | Sealed 2020–2026 `eligible_high_rho` (6 pairs, 480 contracts, 80 dates, `block_dates = 12`) | `lw_cc` vs `direct_sample` | **+150.35%** (`[+76.22%, +272.95%]`; 90% `[+86.04%, +258.52%]`) | **+86.54 bp** (`[+50.22, +129.10]`; `diff_lo90 = +55.20 bp`) | `0.0004` (two-sided) | **SUPPORTED** (all 3 conditions pass across blocks 6, 12, 15; 6/6 pairs worsen) |
| **H2 (Key Secondary)** | Simulation (`R = 1,000`, core \(\rho \in \{0.95, 0.98, 0.99\}\)) | `c3_combo` vs `direct_garch` | **-1.73%** (`[-3.72%, -0.30%]`; 90% `[-3.40%, -0.43%]`) | **-0.43 bp** (`[-1.30, +0.12]`) | `p_a_better = 0.0029`, `p_two_sided = 0.0058`, `p_tost = 0.0013` | **CONFIRMATORY (not gated): better, but below meaningful size** (also TOST-equivalent within \(\pm 5\%\)) |
| **H2\_real (Key Secondary, Real Data)** | Sealed 2020–2026 `eligible_high_rho` (`block_dates = 12`) | `c3_combo` vs `direct_garch` | **+0.88%** (`[-0.12%, +1.74%]`; 90% `[+0.03%, +1.56%]`) | **+0.49 bp** (`[-0.05, +0.94]`) | `p_a_better = 0.9558`, `p_a_worse = 0.0444`, `p_two_sided = 0.0888` | **CONFIRMATORY (not gated): equivalent within \(\pm 5\%\)** *(plain negative result: slightly worse than `direct_garch`; 5/6 pairs favour `direct_garch`)* |

- **Gatekeeping:** Neither `H2` nor `H2_real` was gated. Both `H1` and `H1_real` passed all three pre-registered criteria (`absolute`, `relative`, and `grows_with_correlation` / `larger_than_moderate_rho`), granting `H2` and `H2_real` full confirmatory status.
- **No market option prices were used:** all option prices and hedge paths are synthetic model-based evaluations under Margrabe's formula; no trading profitability is claimed.
- **Deviations from protocol:** **None.** The run executed verbatim from sealed commit `b401ebe` using `SeedSequence([20261227, 103, rep])` (`R = 1,000`), the frozen 26-pair (`2010-07-01..2015-12-31`) screen, and exact pre-registered estimators, thresholds, and inference code.

---

## 2. Part A — Controlled Simulation Confirmation (`R = 1,000`, Stream `103`)

- **Runtime:** `10,920.5 s` wall (`3h 02m 01s`; `86,777.2 s` CPU across 8 workers; 200 checkpointed 5-replicate blocks across 311 cells).
- **Inference:** Whole-replicate nonparametric percentile bootstrap (`10,000` draws) with matching percentile-inverted \(p\)-values.

### 2.1 Primary Hypothesis `H1` (`lw_cc` vs `direct_sample`) and Dispersion

- **Pooled (`72` core cells, \(\rho \in \{0.95, 0.98, 0.99\}\)):** RMSE `253.33 bp` (`lw_cc`) vs `26.42 bp` (`direct_sample`), relative increase **`+1,116.10%`** (`95% CI [+1,090.70%, +1,143.12%]`), absolute increase **`+226.91 bp`** (`95% CI [+224.94, +228.85]`).
- **Bias dominance:** **`95.87%`** of `lw_cc`'s pricing MSE is squared bias.
- **Correlation slope vs reference \(\{0.50, 0.70\}\):** contrast **`+557.90%`** (`slope_lo90 = +547.69% > 0`).
- **Per-cell dispersion (`72` primary cells):** **72/72 (100%)** cells worsen (`pct` min `+70.6%`, Q25 `+432.2%`, median `+1,051.7%`, Q75 `+2,476.3%`, max `+15,740.1%`; `diff_bp` min `+39.10 bp`, median `+204.31 bp`, max `+485.44 bp`).
- **Leave-one-group-out ranges:** `LOSO = [+828.7%, +1,374.1%]`; `LORO = [+795.2%, +1,519.4%]`.

| Dimension | Group | Relative RMSE (`pct`) | 95% Percentile CI | Absolute (`diff_bp`) | 90% Lower Bound (`diff_lo90`) | `p_two_sided` |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Structure | `equi` | **+1,985.4%** | `[+1,942.3%, +2,031.7%]` | +367.51 bp | +365.64 bp | `0.0002` |
| Structure | `factor` | **+942.0%** | `[+918.7%, +966.9%]` | +176.78 bp | +174.77 bp | `0.0002` |
| Structure | `peers` | **+727.7%** | `[+709.2%, +747.0%]` | +136.43 bp | +134.69 bp | `0.0002` |
| Regime | `static` | **+2,949.1%** | `[+2,858.7%, +3,044.9%]` | +230.24 bp | +229.14 bp | `0.0002` |
| Regime | `student_t` | **+2,247.2%** | `[+2,143.5%, +2,361.0%]` | +286.84 bp | +283.85 bp | `0.0002` |
| Regime | `sv` | **+493.4%** | `[+465.9%, +523.2%]` | +219.30 bp | +215.20 bp | `0.0002` |
| Regime | `rho_switch` | **+415.0%** | `[+397.6%, +433.2%]` | +171.26 bp | +169.11 bp | `0.0002` |

### 2.2 Key Secondary Hypothesis `H2` (`c3_combo` vs `direct_garch`) and Dispersion

- **Pooled (`72` core cells):** RMSE `25.13 bp` (`c3_combo`) vs `25.55 bp` (`direct_garch`), **`-1.73%`** (`95% CI [-3.72%, -0.30%]`, `90% CI [-3.40%, -0.43%]`), **`-0.43 bp`** (`95% CI [-1.30, +0.12]`), `p_a_better = 0.0029`, `p_two_sided = 0.0058`, TOST `p_tost = 0.0013`.
- **Plain interpretation:** `c3_combo` achieves a small, real improvement over `direct_garch` in simulation (all **72/72** cells negative, median `-1.66%`, range `-4.53%` to `-0.29%`; `LOSO = [-1.79%, -1.61%]`, `LORO = [-2.06%, -1.43%]`), but fails both pre-registered practical-significance thresholds (`<= -5.0%` AND `<= -0.50 bp`) and is statistically equivalent to `direct_garch` within \(\pm 5\%\). Within individual regimes, the reduction is statistically clear in `static` (`-1.28%`, `p = 0.0002`) and `student_t` (`-2.64%`, `p = 0.0002`), while **not established** in `sv` (`-2.27%`, 95% CI `[-9.66%, +2.74%]`, `p = 0.693`) or `rho_switch` (`-0.73%`, 95% CI `[-1.64%, +0.17%]`, `p = 0.118`).

| Dimension | Group | Relative RMSE (`pct`) | 95% Percentile CI | Absolute (`diff_bp`) | `p_two_sided` |
| --- | --- | ---: | --- | ---: | ---: |
| Structure | `equi` | -1.98% | `[-4.39%, -0.28%]` | -0.57 bp | `0.0076` |
| Structure | `factor` | -1.61% | `[-3.39%, -0.30%]` | -0.36 bp | `0.0068` |
| Structure | `peers` | -1.61% | `[-3.39%, -0.30%]` | -0.36 bp | `0.0068` |
| Regime | `static` | -1.28% | `[-2.03%, -0.63%]` | -0.12 bp | `0.0002` |
| Regime | `student_t` | -2.64% | `[-4.37%, -1.08%]` | -0.36 bp | `0.0002` |
| Regime | `sv` | -2.27% | `[-9.66%, +2.74%]` | -0.98 bp | `0.6925` |
| Regime | `rho_switch` | -0.73% | `[-1.64%, +0.17%]` | -0.25 bp | `0.1184` |

### 2.3 Secondary Family `S1`–`S6` (Holm-Bonferroni Adjusted, Family-Wise \(\alpha = 0.05\))

| ID | Metric | Comparison (`a` vs `b`) | Relative (`pct`, 95% CI) | Absolute (`diff_bp`, 95% CI) | `p_two_sided` | `p_holm` | Direction |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| **S1** | Pricing | `lw_identity` vs `direct_sample` | **+387.54%** (`[+376.96%, +398.71%]`) | +72.43 bp (`[+70.81, +74.08]`) | `0.0002` | `0.0012` | **`a worse`** |
| **S2** | Pricing | `nls` vs `direct_sample` | **+23.67%** (`[+22.24%, +25.14%]`) | +3.06 bp (`[+2.80, +3.32]`) | `0.0002` | `0.0012` | **`a worse`** |
| **S3** | Pricing | `ds_combined` vs `direct_garch` | +1.15% (`[-1.01%, +2.94%]`) | +0.91 bp (`[+0.02, +1.58]`) | `0.2592` | `0.5183` | **not established** |
| **S4** | Pricing | `dcc` (all-pairs) vs `direct_garch` | **+4.40%** (`[+2.57%, +6.39%]`) | +1.03 bp (`[+0.66, +1.40]`) | `0.0002` | `0.0012` | **`a worse`** |
| **S5** | Hedging (0 bps) | `lw_cc` vs `direct_sample` | **+106.50%** (`[+98.70%, +115.22%]`) | +24.24 bp (`[+22.79, +25.75]`) | `0.0002` | `0.0012` | **`a worse`** |
| **S6** | Hedging (0 bps) | `c3_combo` vs `direct_garch` | +0.14% (`[-0.31%, +0.57%]`) | +0.04 bp (`[-0.09, +0.16]`) | `0.5455` | `0.5455` | **not established** |

- **Null/inconclusive secondary outcomes reported plainly:** Version 1's derivative-specific shrinkage (`ds_combined`, `S3`) does **not** differ significantly from `direct_garch` on log-ratio RMSE (`p_holm = 0.518`), and `c3_combo` does **not** change daily hedging RMSE relative to `direct_garch` (`S6`, `+0.14%`, `p_holm = 0.546`). Order-invariant all-pairs `dcc` (`S4`) is significantly **worse** than direct univariate GARCH (`+4.40%`, `p_holm = 0.0012`).

### 2.4 Full Simulation Ranking (`core, rho >= 0.90`) and Hedging vs. ORACLE

Top-to-bottom mean log ATM RMSE relative to `direct_sample` (`sample` = `direct_sample` and `ewma_\lambda` = `direct_ewma_\lambda` verified identically to machine precision `1.8e-15`):

- `c3_combo` (`-2.61%`), `c4_kalman` (`-1.41%`), `direct_garch` (`-0.87%`), `direct_sample` = `sample` (`0.00%`), `ds_price_cv` (`+0.10%`), `ds_combined` (`+0.37%`), `c1_gated_log` (`+1.37%`), `dcc` (`+4.79%`), `direct_ewma_0.99` = `ewma_0.99` (`+7.58%`), `c5_combo_eb` (`+10.60%`), `c2_peer_eb` (`+13.48%`), `nls` (`+25.27%`), `lw_identity` (`+486.27%`), `lw_cc` (`+1,316.36%`), `factor_pca` (`+1,962.71%`).

**Simulation daily hedging against infeasible ORACLE (`core factor, rho >= 0.90`, `rebalance = 1`):**
- **At 0 bps transaction cost:** **ORACLE** true-variance hedging RMSE is **`24.19 bp`**. `direct_garch` adds **`+13.07%`** (`+2.95 bp`, `27.14 bp`) over **ORACLE**, `direct_sample` is `27.58 bp`, `c3_combo` is `27.18 bp` (`+0.10%` vs `direct_garch`), whereas `lw_cc` reaches **`50.73 bp`** (**`+158.92%`**, `+26.53 bp` over **ORACLE**; **`+125.47%`** over `direct_sample`).
- **Negative / counterintuitive friction result at 10 bps transaction cost:** At 10 bps proportional cost, `lw_cc` yields **lower** total hedging RMSE (**`69.63 bp`**) than both `direct_sample` (`80.12 bp`, `-14.57%`, `-10.49 bp`) and **ORACLE** (`78.01 bp`, `-12.35%`, `-8.39 bp`), while `c3_combo` (`79.86 bp`) and `direct_garch` (`79.86 bp`) are virtually identical (`-0.01%`). Overestimating spread variance flattens option gamma and lowers rebalancing turnover, acting like an accidental Leland volatility adjustment when transaction costs are large.

### 2.5 Simulation Confirmation Figures

- [`results/figures/phase2_research/confirmation/error_by_correlation.png`](../../results/figures/phase2_research/confirmation/error_by_correlation.png)
- [`results/figures/phase2_research/confirmation/shrinkage_bias.png`](../../results/figures/phase2_research/confirmation/shrinkage_bias.png)
- [`results/figures/phase2_research/confirmation/bias_variance.png`](../../results/figures/phase2_research/confirmation/bias_variance.png)
- [`results/figures/phase2_research/confirmation/against_direct.png`](../../results/figures/phase2_research/confirmation/against_direct.png)
- [`results/figures/phase2_research/confirmation/hedging_theory.png`](../../results/figures/phase2_research/confirmation/hedging_theory.png)

---

## 3. Part B — Sealed 2020–2026 Real-Pair Confirmation

- **Window:** `2020-01-01` to `2026-11-30` (`80` shared calendar start dates from `2020-01-02` to `2026-08-11`; `data/raw/phase2/export/sealed/` opened once).
- **Runtime:** `644.3 s` wall (`10m 44s` across 8 workers).
- **Screen (frozen on 2010-07-01..2015-12-31 open data):** **26 eligible pairs** (6 `eligible_high_rho` = `480` contracts; 20 `eligible_moderate_rho` = `1,600` contracts), **24 `model_does_not_apply`** (`1,920` contracts, reported separately), **8 `descriptive_asynchronous`** dual listings, **1** late start, **15** missing data.

### 3.1 `H1_real` (`lw_cc` vs `direct_sample` on `eligible_high_rho`) — **SUPPORTED**

- **Primary (`block_dates = 12`):** RMSE **`144.10 bp`** (`lw_cc`) vs **`57.56 bp`** (`direct_sample`), **`+150.35%`** (`95% CI [+76.22%, +272.95%]`, `90% CI [+86.04%, +258.52%]`), **`+86.54 bp`** (`95% CI [+50.22, +129.10]`, `diff_lo90 = +55.20 bp`), `p_two_sided = 0.0004`.
- **Sensitivity across block lengths:**
  - `block_dates = 6`: `+150.35%`, 95% CI `[+71.19%, +279.88%]`, 90% CI `[+80.79%, +262.30%]`, `diff_lo90 = +54.26 bp`, `p_two_sided = 0.0004`.
  - `block_dates = 15`: `+150.35%`, 95% CI `[+81.88%, +255.81%]`, 90% CI `[+92.21%, +241.92%]`, `diff_lo90 = +56.56 bp`, `p_two_sided = 0.0004`.
- **Correlation gradient:** `+150.35%` on `eligible_high_rho` vs **`+34.74%`** (`211.59 bp` vs `157.03 bp`) on `eligible_moderate_rho` (`1,600` contracts).
- **Date concentration:** Top 5 start dates contribute `23.3%` of `lw_cc` squared error and `48.9%` of `direct_sample` squared error (driven by the 2020 volatility shock).
- **Per-pair dispersion across the 6 `eligible_high_rho` pairs (all 6/6 worsen; `LOPO = [+117.4%, +193.8%]`):**

| Pair | Category | `lw_cc` RMSE | `direct_sample` RMSE | Relative (`pct`) | Absolute (`diff_bp`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `XLE/VDE` | `related_etfs` | 177.44 bp | 18.15 bp | **+877.6%** | +159.29 bp |
| `XLK/VGT` | `related_etfs` | 131.57 bp | 19.41 bp | **+577.7%** | +112.15 bp |
| `NWSA/NWS` | `share_classes` | 241.42 bp | 76.45 bp | **+215.8%** | +164.96 bp |
| `SPY/RSP` | `related_etfs` | 69.31 bp | 56.06 bp | **+23.6%** | +13.25 bp |
| `SPY/QQQ` | `related_etfs` | 76.14 bp | 62.78 bp | **+21.3%** | +13.35 bp |
| `SPY/IWM` | `related_etfs` | 83.13 bp | 79.01 bp | **+5.2%** | +4.12 bp |

- **Per-category `lw_cc` vs `direct_sample` (`block_dates = 12`):** `related_etfs +128.7%` (`+64.49 bp`), `share_classes +210.2%` (`+196.86 bp`), `same_sector +33.5%` (`+53.61 bp`). Across all 26 eligible pairs, **24/26 (92.3%)** worsen (`AMGN/GILD -0.83%` and `TGT/DG -0.67%` are the only slight exceptions; `LOPO = [+37.7%, +46.6%]`).

### 3.2 `H2_real` (`c3_combo` vs `direct_garch` on `eligible_high_rho`) — **NEGATIVE / EQUIVALENT WITHIN \(\pm 5\%\)**

- **Primary (`block_dates = 12`):** RMSE **`55.67 bp`** (`c3_combo`) vs **`55.19 bp`** (`direct_garch`), **`+0.88%`** (`95% CI [-0.12%, +1.74%]`, `90% CI [+0.03%, +1.56%]`), **`+0.49 bp`** (`95% CI [-0.05, +0.94]`), `p_a_better = 0.9558`, `p_a_worse = 0.0444`, `p_two_sided = 0.0888`.
- **Sensitivity across block lengths:**
  - `block_dates = 6`: `+0.88%`, 95% CI `[-0.47%, +2.18%]`, 90% CI `[-0.23%, +1.92%]`, `p_a_worse = 0.0906`, `p_two_sided = 0.1812`.
  - `block_dates = 15`: `+0.88%`, 95% CI `[-0.01%, +1.67%]`, 90% CI `[+0.15%, +1.49%]`, `p_a_worse = 0.0262`, `p_two_sided = 0.0524`.
- **Plain negative result:** The small `-1.73%` simulation advantage of `c3_combo` over `direct_garch` did **not** transfer to sealed 2020–2026 high-correlation real pairs. Instead, `c3_combo` was slightly **worse** than `direct_garch` on **5 of 6** eligible high-\(\rho\) pairs (`XLK/VGT +3.85%`, `SPY/RSP +3.35%`, `SPY/QQQ +2.01%`, `NWSA/NWS +0.57%`, `XLE/VDE +0.48%`; only `SPY/IWM -0.73%` favoured `c3_combo`; `LOPO = [+0.46%, +1.65%]`). Because the entire 90% CI `[+0.03%, +1.56%]` lies well inside `(-5%, +5%)`, the protocol classifier assigns `"equivalent within the margin"` (note also `pct_lo90 > 0`, reflecting the slight directional edge for `direct_garch`). On `eligible_all` (26 pairs), `c3_combo` vs `direct_garch` is **`+0.06%`** (10/26 better, 16/26 worse; `LOPO = [-0.11%, +0.27%]`).
- **Other benchmarks on sealed `eligible_high_rho`:** `direct_ewma_0.99` (`54.90 bp`), `c4_kalman` (`55.12 bp`), and `direct_garch` (`55.19 bp`) led pricing RMSE, tightly clustered ahead of `c3_combo` (`55.67 bp`), `direct_sample` (`57.56 bp`), `ds_combined` (`57.67 bp`), `nls` (`58.37 bp`), and `dcc` (`59.56 bp`), with `lw_identity` (`106.24 bp`), `factor_pca` (`115.30 bp`), and `lw_cc` (`144.10 bp`) far behind.

### 3.3 Real-Pair Daily Hedging (`eligible_high_rho`, `block_dates = 12`)

| Comparison (`a` vs `b`) | Cost | Relative RMSE (`pct`, 95% CI) | Absolute (`diff_bp`) | `p_two_sided` |
| --- | --- | --- | ---: | ---: |
| `lw_cc` vs `direct_sample` | 0 bps | **+21.76%** (`[+0.23%, +96.39%]`) | +7.78 bp | `0.0460` |
| `lw_cc` vs `direct_sample` | 5 bps | -8.43% (`[-20.68%, +4.55%]`) | -4.12 bp | `0.1928` |
| `lw_cc` vs `direct_sample` | 10 bps | **-21.11%** (`[-25.38%, -17.16%]`) | -16.67 bp | `0.0004` |
| `c3_combo` vs `direct_garch` | 0 bps | **+2.16%** (`[+0.05%, +5.15%]`) | +0.73 bp | `0.0472` |
| `c3_combo` vs `direct_garch` | 5 bps | +2.17% (`[-0.96%, +4.32%]`) | +1.01 bp | `0.2088` |
| `c3_combo` vs `direct_garch` | 10 bps | +1.00% (`[-1.02%, +3.13%]`) | +0.77 bp | `0.4031` |

- As in simulation, `lw_cc` significantly worsens frictionless daily hedging (`+21.76%`, `+7.78 bp`, `p = 0.046`) but reduces turnover (`5.62x` vs `7.02x`), reversing the sign at 10 bps cost (`-21.11%`, `p = 0.0004`). Meanwhile `c3_combo` slightly worsens frictionless hedging vs `direct_garch` (`+2.16%`, `p = 0.047`) and is statistically indistinguishable at 5–10 bps (`p >= 0.209`). Interestingly, `dcc` achieved the lowest frictionless hedging RMSE on sealed `eligible_high_rho` (`31.17 bp` vs `direct_garch` `34.02 bp`), despite having higher pricing RMSE (`59.56 bp` vs `55.19 bp`), again reflecting positive volatility bias smoothing delta turnover during the 2020 shock.

### 3.4 Separate Non-Confirmatory & Descriptive Strata (`2020–2026`)

- **`model_does_not_apply` (`24` synchronous pairs with `vr21 >= 2.0` or untradable indices, `1,920` contracts — excluded from confirmatory tests):** Because mean-reverting microstructure/tracking noise violates Brownian scaling, daily-to-63-day diffusion pricing fails for all estimators (`direct_garch 57.95 bp`, `c3_combo 58.29 bp [+0.59%, p = 0.759]`, `direct_sample 60.66 bp`, `lw_cc 178.17 bp [+193.72%, +117.51 bp]`; `etf_index` alone: `lw_cc +323.6%`, `dual_listings` Toronto alone: `lw_cc +327.4%`).
- **Asynchronous cross-time-zone dual listings (`8` non-Toronto pairs — descriptive only):** Daily spread variance ratios `vr_21d` range from **`9.54`** (`HSBC/HSBA.L`) to **`15.37`** (`ASML/ASML.AS`), and 1-day correlations (`0.353` for `BHP/BHP.AX` to `0.925` for `HSBC/HSBA.L`) climb to **`0.941–0.995`** at 21-day aggregation, confirming severe close-time asynchrony.
