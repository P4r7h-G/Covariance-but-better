# Independent Audit of Version 1 (`v1.0`, commit `d92bb0d`)

**Scope and method.** This report audits version 1 of CovarianceLab (`tag: v1.0`, commit `d92bb0d`) independently of the v1 analysis code before Phase II opens any confirmation dataset. All checks were executed from read-only v1 artifacts and standalone audit scripts (`scripts/audit_*.py`, `tests/test_audit_v1.py`), writing outputs solely under `results/tables/phase2_audit/`. Independent external references were used wherever feasible: QuantLib (`BlackCalculator`, `AnalyticEuropeanMargrabeEngine`), 22-digit `mpmath` quadrature, `statsmodels` (`SARIMAX`), published Ledoit–Wolf (2004, 2020) formulas and author reference packages (`covCor.py`, `nonlinshrink`), pathwise Monte Carlo with a geometric-basket control variate, analytic influence functions, and exact delete-one jackknife variance.

**Headline verdict.** **No critical error invalidates version 1's confirmatory numbers or its `"small"` verdict** (`-9.00%` vs `lw_cc`, `-4.52%` vs `dcc`; 19/19 replayed sealed test replicates match stored raw files bit-for-bit; zero data leakage across all 28 deployable estimators). However, the audit identifies **four major findings** that materially qualify v1's interpretation or would invalidate Phase II if left unaddressed, plus **six minor findings**:

1. **Spread-option quadrature breaks down for $\rho \ge 0.99$** (up to `1.39e-2` delta error and `4.58e-3` price error at $\rho = 0.999$): harmless in v1 ($\rho \le 0.92$), **a blocker for Phase II's high-correlation real-market pairs**.
2. **Fixed regime-mix inference hides regime-selection uncertainty**: resampling the 9 simulated regimes widens both primary 95% CIs across zero (`[-22.70%, +1.46%]` vs `lw_cc`; `[-10.28%, +1.33%]` vs `dcc`).
3. **Historical block bootstrap uses `block_dates = 6` (half the 252-day estimation-window overlap) and pairs percentile CIs with basic/reflected p-values**, causing internal CI/p-value contradictions on skewed COVID-era dates.
4. **Protocol pre-registration is locally self-recorded and committed post-hoc in a single bulk commit** (`b5145e0`, after all runs executed on a dirty `4813733` tree), so git history cannot independently prove pre-registration or non-tampering prior to that commit.

**Automated test suite run:** `.venv\Scripts\python.exe -m pytest tests/test_audit_v1.py -v` — **47 passed, 1 xfailed** (in `5.35s`; the single `xfail` is `test_spread_quadrature_fails_near_perfect_correlation`, explicitly documenting Finding M1).

---

## 1. Severity-Ranked Findings Summary

| ID | Severity | Area | Finding | File / Line Evidence | Impact on v1 Conclusions |
| --- | --- | --- | --- | --- | --- |
| — | **Critical** | All | **None found.** Confirmatory numbers, replayability, and leak-freeness hold. | `results/tables/phase2_audit/{intervals,sealed_replay}.csv`, `tests/test_audit_v1.py` | Core verdict (`"small"`) stands for v1's exact protocol estimand. |
| **M1** | **Major** | Prices & Greeks | Fixed 160-node Gauss–Legendre quadrature in `spread_call` fails to resolve the payoff kink at $\rho \ge 0.99$: max price error `4.58e-3`, max delta error `1.39e-2` at $\rho = 0.999$ (`1.28e-4` / `3.59e-4` at $\rho = 0.99$). | `src/covariancelab/derivatives/analytic.py:11-13,78-99`; `results/tables/phase2_audit/pricing_checks.csv` | **None in v1** (max true $\rho = 0.92$, where error $\le 4.97\times 10^{-14}$). **Blocker for Phase II** high-correlation pairs. |
| **M2** | **Major** | Inference | Simulation CIs condition on a fixed equal-weight mix of 9 author-designed regimes. Treating regimes as the sampling unit widens P1 to `[-22.70%, +1.46%]` (5/9 regimes favour `ds_combined`), P2 to `[-10.28%, +1.33%]` (7/9), and hedging vs `lw_cc` to `[-6.74%, +1.45%]` (4/9; leave-one-regime-out flips sign to `+0.45%`). | `src/covariancelab/evaluation/inference.py:44-72`; `results/tables/phase2_audit/intervals.csv` | Qualifies interpretation: narrow CIs (`±0.2–0.4 pp`) measure Monte Carlo precision for one synthetic mix, not generalisability (partially noted in `reports/limitations.md:7`). |
| **M3** | **Major** | Inference (Historical) | (a) `block_dates = 6` (~126 trading days) covers two 63-day horizons but only half of the 252-day estimation-window overlap (12 steps; lag-1..3 influence autocorrelation `0.71–0.78`, `0.47–0.56`; lag-8..12 `-0.55` to `-0.75`). (b) `_summary()` computes **percentile** CIs alongside **basic/reflected** p-values (`p(draws - stat <= stat)`), which invert skew in opposite directions (`ds_price_cv` vs `lw_cc` `b=6`: percentile `[-8.00%, -0.88%]` excludes 0 while basic `[-6.75%, +0.46%]` includes 0). | `src/covariancelab/experiments/historical.py:159-160`; `src/covariancelab/evaluation/inference.py:29-41`; `results/tables/phase2_audit/historical_intervals.csv` | Does not flip v1's historical verdict ("inconclusive", Holm $p = 0.883$), because v1 used Holm p-values. Explains the CI/p-value conflict in `limitations.md:37`. |
| **M4** | **Major** | Protocol & Post-Test Fixes | Protocol hash and timestamps are locally self-recorded on a dirty repo (`git_commit = 4813733`, `git_dirty = true`); `source_sha256` changed between `run_test.json` (`6b8cccfe...`), `historical/run.json` (`f0411251...`), and `v1.0` (`24e5ac73...`); all v1 artifacts and post-test reporting fixes entered git in a single post-hoc commit (`b5145e0`). | `results/metadata/research/{protocol_seal,run_test,analysis}.json`; `results/metadata/historical/run.json`; `git log` | Cannot cryptographically prove pre-registration or non-previewing from git history alone. Mitigated by 19/19 bit-for-bit replay matches (`sealed_replay.csv`). |
| **m1** | **Minor** | Inference | Basket MC pricing shares one Sobol draw matrix `Z` (4,096 paths) and one reference matrix `Zr` (32,768 paths) across all replicates in a split/dimension (`rep` omitted from seed). Replicate bootstrap misses this shared MC variance; repricing baskets across 5 draw sets moves basket-only effect by `0.236 pp` range (`SD 0.122 pp`) vs `dcc` and `0.038 pp` (`SD 0.014 pp`) vs `lw_cc` (~`0.05–0.09 pp` on 5-family headline). | `src/covariancelab/experiments/replicate.py:64-66,143-144`; `results/tables/phase2_audit/shared_draws.csv` | Negligible vs v1's `-9.00%` and `-4.52%` effects; non-trivial fraction of P2's `0.20 pp` replicate SE. |
| **m2** | **Minor** | Basket Hedge Ratios & Docs | Levy moment-matched basket deltas have median one-day risk error `0.015%–0.383%` and max `2.82%` (63d OTM concentrated basket); ATM 63d price bias mean `+0.20%` (max `+0.85%`). Re-hedging 8,640 sealed hedges with accurate pathwise CV MC deltas shifts `ds_combined` vs `dcc` by `-0.247 pp` on baskets (`-0.099 pp` all 5 families) and vs `lw_cc` by `-0.002 pp`. Also, `historical.py` uses Levy for basket *pricing* errors, contradicting `limitations.md:23` ("Basket *prices* use Monte Carlo"). | `src/covariancelab/derivatives/analytic.py:135-153`; `src/covariancelab/experiments/historical.py:65,81`; `src/covariancelab/experiments/replicate.py:221`; `results/tables/phase2_audit/basket_{delta_accuracy,rehedge_summary}.csv` | No hedging sign or verdict changes; small documentation inaccuracy for historical basket pricing. |
| **m3** | **Minor** | Benchmarks (DCC / GARCH) | DCC uses contiguous-pair `(i, i+1)` composite likelihood, making it **asset-order dependent** (corr RMSD up to `0.0141` in `corr_switch`, `0.0100` in `high_corr_pairs`), and a 5-step coarse grid leaves NLL gaps up to `3.57` (DCC, 17/36 at `a=0`) and `0.98` (GARCH, 14/108 with gap `> 0.1`). However, continuous composite MLE (`+0.09%` to `+0.50%` worse) and full Gaussian DCC MLE (`+7.40%` worse in `corr_switch`) are *not* stronger benchmarks. Aielli cDCC and DCC-NL remain untested. | `src/covariancelab/covariance/dynamic.py:38-53,89-125`; `results/tables/phase2_audit/{dcc_checks,garch_checks,dcc_benchmark_strength}.csv` | Did **not** unfairly handicap v1's DCC benchmark; permutation sensitivity is undesirable hygiene. |
| **m4** | **Minor** | Benchmarks (Kalman) & Tuning | At validation-selected `kalman_block = 10` (25 blocks on $T=252$), Kalman QML collapses to zero state variance (`sd < 1e-3`, reducing to static variance) in 75% (`factor`), 35% (`shock`), and 20% (`tv_factor_vol`) of windows. All three validation-tuned hyperparameters hit grid boundaries (`ewma_lambda=0.99`, `combined_alpha=0.75`, `kalman_block=10`). | `src/covariancelab/state_space/kalman.py:47-103`; `src/covariancelab/experiments/pipeline.py:17-21`; `results/tables/phase2_audit/kalman_checks.csv` | Explains weak Kalman gains in v1 (`S2`, `S6`, `S7`); grid boundaries already disclosed in `limitations.md:17`. |
| **m5** | **Minor** | Inference Details | Delete-one jackknife SE is `1.121×` clustered bootstrap SE on hedging `ds_combined` vs `dcc` (mild heavy-tail leverage: `[+0.97%, +1.97%]` vs `[+1.02%, +1.91%]`). TOST equivalence uses `m = log1p(0.05) = +0.04879` symmetrically vs `|log1p(-0.05)| = 0.05129` (`0.25%` asymmetry). | `src/covariancelab/evaluation/inference.py:31,39-40`; `results/tables/phase2_audit/intervals.csv` | Negligible numerical impact; no conclusion changes. |
| **m6** | **Minor** | Engineering / Portability | (a) `verify_protocol()` hashes raw bytes of `protocol.json`, failing if git converts CRLF to LF across OSes (`61f530f0...` CRLF vs `0fdb255a...` LF). (b) `ewma_cov`, `garch_fit`, and `historical.py` realised covariance use zero-mean second moments (exact in simulation; ~`0.1%` variance bias on trending historical equities). | `src/covariancelab/experiments/pipeline.py:122-127`; `src/covariancelab/covariance/dynamic.py:18-23,74`; `src/covariancelab/experiments/historical.py:63` | Cross-platform reproducibility hazard; negligible statistical effect. |
| **V1** | **None (Verified)** | Inference (Clustering) | v1's `pooled_log_rmse_ratio` properly resamples replicates as clusters across all 5 families and both estimators, avoiding the `1.15×–1.50×` SE understatement of independent-family resampling. | `src/covariancelab/evaluation/inference.py:44-59`; `results/tables/phase2_audit/intervals.csv` | Recomputed 10k clustered bootstrap, influence-function, and jackknife CIs match v1 within `0.01–0.06 pp`. |
| **V2** | **None (Verified)** | Analytic & Shrinkage Accuracy | Black–Scholes, Margrabe, Ledoit–Wolf CC, Ledoit–Wolf 2020 NLS, and Kalman log-likelihood match independent references to machine/near-machine precision. | `results/tables/phase2_audit/{pricing_checks,shrinkage_checks,kalman_checks}.csv` | Formulas and reference implementations are sound. |
| **V3** | **None (Verified)** | Data Leakage | All 28 deployable estimators in `REGISTRY` are isolated from true covariances and future returns by `Workspace` construction and verified bit-for-bit under adversarial scrambling. | `src/covariancelab/covariance/registry.py:37-43`; `src/covariancelab/experiments/replicate.py:135-145,207-214`; `tests/test_audit_v1.py:119-146` | No leakage detected in simulation or historical walk-forward. |

---

## 2. Detailed Findings Across the Seven Audit Areas

### 2.1 Area 1 — Statistical Inference (Simulation and Historical)

#### A. Simulation: Old vs Recomputed Confidence Intervals (Side by Side)

Version 1's `pooled_log_rmse_ratio` (`src/covariancelab/evaluation/inference.py:44-59`) computes the equal-weight mean over 36 core cells (9 regimes × 4 dimensions) and 5 payoff families of $\tfrac{1}{2}\log(\text{MSE}_a / \text{MSE}_b)$, resampling replicates jointly across families and estimators within each cell (`5,000` bootstrap draws).

`scripts/audit_inference.py` independently re-read the raw per-replicate parquet files (`results/raw/research/test/core_*__{pricing,hedging}.parquet`, without importing `covariancelab`) and computed five interval families:
1. **Replicate-clustered paired bootstrap** (`10,000` draws),
2. **Analytic influence-function (delta-method) normal 95% CI**,
3. **Exact delete-one jackknife 95% CI**,
4. **Deliberately wrong independent-family bootstrap** (to quantify the cross-family correlation penalty),
5. **Regime-level bootstrap** (resampling the 9 regimes with replacement, treating regimes as the sampling unit) plus **leave-one-regime-out (LORO)** range.

**Table 1 — Simulation Core Cells (36 cells, 7,200 replicates): Old (v1) vs Recomputed 95% CIs (% change in RMSE; negative favours `a`)**

| Metric | `a` vs `b` | Point (%) | v1 95% CI (5k boot) | Cluster Boot (10k) | Influence Func. | Delete-1 Jackknife | Naive Indep.-Family (wrong) | Regime Boot (9 regimes) | Regimes fav. `a` | LORO Range (%) |
| --- | --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pricing | `ds_combined` vs `lw_cc` | `-9.00` | `[-9.19, -8.82]` | `[-9.19, -8.82]` | `[-9.19, -8.82]` | `[-9.19, -8.82]` | `[-9.14, -8.87]` | `[-22.70, +1.46]` | `5 / 9` | `[-10.73, -1.77]` |
| Pricing | `ds_combined` vs `dcc` | `-4.52` | `[-4.88, -4.14]` | `[-4.89, -4.13]` | `[-4.91, -4.14]` | `[-4.92, -4.13]` | `[-4.77, -4.26]` | `[-10.28, +1.33]` | `7 / 9` | `[-6.23, -2.49]` |
| Pricing | `ds_combined` vs `abl_000` | `-3.02` | — | `[-3.28, -2.74]` | `[-3.29, -2.75]` | `[-3.29, -2.75]` | `[-3.24, -2.78]` | `[-13.57, +7.89]` | `6 / 9` | `[-6.75, +1.44]` |
| Pricing | `ds_combined` vs `abl_100` | `+0.14` | — | `[-0.14, +0.46]` | `[-0.17, +0.44]` | `[-0.18, +0.46]` | `[-0.10, +0.42]` | `[-4.12, +7.06]` | `8 / 9` | `[-2.86, +1.10]` |
| Pricing | `ds_combined` vs `frob_jack` | `-8.05` | — | `[-8.21, -7.88]` | `[-8.21, -7.88]` | `[-8.22, -7.88]` | `[-8.17, -7.92]` | `[-21.01, +1.28]` | `5 / 9` | `[-9.45, -1.35]` |
| Pricing | `ds_combined` vs `sample` | `-5.99` | — | `[-6.19, -5.78]` | `[-6.20, -5.78]` | `[-6.20, -5.78]` | `[-6.16, -5.81]` | `[-10.55, -2.15]` | `9 / 9` | `[-6.62, -4.22]` |
| Pricing | `abl_000` vs `dcc` | `-1.55` | — | `[-1.97, -1.11]` | `[-1.97, -1.12]` | `[-1.98, -1.11]` | `[-1.85, -1.24]` | `[-14.98, +11.39]` | `5 / 9` | `[-5.70, +4.58]` |
| Pricing | `abl_100` vs `dcc` | `-4.65` | — | `[-5.08, -4.24]` | `[-5.08, -4.23]` | `[-5.09, -4.22]` | `[-4.97, -4.35]` | `[-14.86, +3.11]` | `7 / 9` | `[-6.53, +0.39]` |
| Hedging | `ds_combined` vs `lw_cc` | `-1.86` | `[-2.19, -1.60]` | `[-2.20, -1.59]` | `[-2.17, -1.56]` | `[-2.19, -1.54]` | `[-2.15, -1.63]` | `[-6.74, +1.45]` | `4 / 9` | `[-2.68, +0.45]` |
| Hedging | `ds_combined` vs `dcc` | `+1.47` | `[+1.01, +1.90]` | `[+1.02, +1.91]` | `[+1.01, +1.92]` | `[+0.97, +1.97]` | `[+1.13, +1.79]` | `[-0.16, +4.26]` | `4 / 9` | `[+0.16, +1.72]` |
| Hedging | `ds_combined` vs `sample` | `-0.23` | — | `[-0.31, -0.15]` | `[-0.30, -0.15]` | `[-0.31, -0.15]` | `[-0.29, -0.16]` | `[-0.43, -0.08]` | `9 / 9` | `[-0.25, -0.14]` |

*Source: `results/tables/phase2_audit/intervals.csv`, `results/tables/research/{primary,secondary}.csv`.*

Key takeaways from Table 1:
- **Replicate-level uncertainty is verified (V1).** Clustered bootstrap, influence-function, and jackknife SEs agree tightly on pricing (`se_jack / se_cluster` = `1.014` for P1, `1.037` for P2; v1 intervals match to within `0.02 pp`). Naive independent-family resampling understates SE by **`1.32×`** on P1 (`0.00077` vs `0.00102`) and **`1.50×`** on P2 (`0.00135` vs `0.00204`); v1 did **not** make this mistake.
- **Mild leverage in hedging P&L (m5).** On hedging `ds_combined` vs `dcc`, delete-one jackknife SE (`0.00252`) is **`1.121×`** clustered bootstrap SE (`0.00224`), widening the CI slightly from `[+1.02%, +1.91%]` to `[+0.97%, +1.97%]` due to heavy-tailed P&L replicates.
- **Fixed regime-mix assumption dominates total uncertainty (M2).** Against `lw_cc`, `ds_combined` wins in only **5 of 9 regimes** (dominated by `high_corr_pairs` `-50.66%` and `sector_block` `-18.22%`, while losing in `shock` `+6.09%`, `constant_corr` `+2.14%`, `independent` `+1.99%`, `corr_switch` `+0.20%`). Against `dcc`, it wins in 7 of 9 regimes (losing in `shock` `+10.34%` and `corr_switch` `+6.55%`, while gaining most in `independent` `-19.34%` and `constant_corr` `-15.36%`). Under a regime-level bootstrap, every comparison except vs `sample` crosses zero. On hedging vs `lw_cc`, dropping a single regime (`high_corr_pairs`) flips the pooled estimate from `-1.86%` to `+0.45%`.
- **Shared Sobol path draws across replicates (m1).** In `src/covariancelab/experiments/replicate.py:143-144`, `Z = _normals(paths, cell.n, rng_seed(seed, split, "paths"))` and `Zr = _normals(ref_paths, cell.n, rng_seed(seed, "reference", "paths"))` reuse the exact same Sobol draws for every replicate `rep = 0..199`. Because the replicate bootstrap holds `(Z, Zr)` fixed, it omits MC draw variance. Repricing sealed basket contracts across 5 independent draw sets (`scripts/audit_sensitivity.py`, 20 reps/cell × 5 regimes × $N \in \{10, 50\}$; `results/tables/phase2_audit/shared_draws.csv`) yields basket-only pooled effects of `+0.323%` to `+0.361%` vs `lw_cc` (range `0.038 pp`, SD `0.014 pp`) and `-2.857%` to `-2.622%` vs `dcc` (range `0.236 pp`, SD `0.122 pp`). Scaled by baskets' `2/5` weight in the 5-family average, this adds roughly `0.05–0.09 pp` of unmodelled uncertainty to P2 (non-negligible next to its `0.20 pp` replicate SE, though far too small to alter v1's verdict).

#### B. Historical Case Study: Block Length and Percentile-vs-Basic Inconsistency (M3)

In `src/covariancelab/experiments/historical.py`, test start dates (`n = 80`, `2020-01-06` to `2026-08-13`) step every `step = 21` trading days (~30 calendar days), with option horizon `H = 63` trading days (**3 steps**) and estimation window `T = 252` trading days (**12 steps**). Consequently:
- **`block_dates = 6` (~126 trading days) does NOT cover the 252-day estimation-window overlap.** Direct autocorrelation checks on the 80 test-date per-date influence series show strong positive dependence at lags 1–3 (`0.776, 0.472, 0.113` for pricing `ds_price_cv` vs `lw_cc`; `0.743, 0.490, 0.425` vs `ewma`; `0.713, 0.564, 0.458` for hedging vs `lw_cc`) and large negative autocorrelation at lags 8–12 (`-0.41` to `-0.75`) as the March 2020 volatility shock enters and exits the rolling 252-day window.
- **Internal CI vs p-value contradiction in `_summary()` (`inference.py:30-34`).** `_summary()` constructs confidence intervals from raw **percentile** quantiles `np.quantile(draws, [0.025, 0.975])`, but computes one-sided p-values via `c = draws - stat; p(c <= stat)` — which tests `2 * stat - draws >= 0`, i.e., **basic (reflected) bootstrap** inversion. On the strongly skewed historical distribution (5 start dates account for `44.5%` of squared pricing error and `58.8%` of squared hedging error; `results/metadata/historical/influence.json`), percentile and basic intervals invert skewness in opposite directions.

**Table 2 — Historical Test Period (80 start dates): Old (v1, `b=6`) vs Recomputed Block-Bootstrap 95% CIs (`block_dates = 1, 3, 6, 12`)**

| Metric | `a` vs `b` | Point (%) | `block_dates` | Percentile 95% CI (%) | Basic (Reflected) 95% CI (%) | Unadj. `p_improve` | v1 95% CI (`b=6`) | v1 Holm `p` |
| --- | --- | ---: | ---: | :---: | :---: | ---: | :---: | ---: |
| Pricing | `ds_price_cv` vs `lw_cc` | `-3.86` | `1` | `[-6.32, -2.03]` | `[-5.66, -1.34]` | `0.0006` | `[-7.85, -0.84]` | `0.883` |
| Pricing | `ds_price_cv` vs `lw_cc` | `-3.86` | `3` | `[-7.55, -1.19]` | `[-6.46, -0.02]` | `0.0244` | `[-7.85, -0.84]` | `0.883` |
| Pricing | `ds_price_cv` vs `lw_cc` | `-3.86` | **`6` (v1)** | `[-8.00, -0.88]` | **`[-6.75, +0.46]`** | `0.0404` | `[-7.85, -0.84]` | `0.883` |
| Pricing | `ds_price_cv` vs `lw_cc` | `-3.86` | **`12` (252d)** | `[-7.97, -0.80]` | **`[-6.83, +0.43]`** | `0.0395` | `[-7.85, -0.84]` | `0.883` |
| Pricing | `ds_price_cv` vs `ewma` | `+2.57` | `1` | `[-3.35, +10.11]` | `[-4.44, +8.87]` | `0.786` | `[-6.30, +22.86]` | `1.000` |
| Pricing | `ds_price_cv` vs `ewma` | `+2.57` | `6` (v1) | `[-6.27, +22.08]` | `[-13.81, +12.26]` | `0.669` | `[-6.30, +22.86]` | `1.000` |
| Pricing | `ds_price_cv` vs `ewma` | `+2.57` | `12` (252d) | `[-3.87, +23.11]` | `[-14.54, +9.45]` | `0.651` | `[-6.30, +22.86]` | `1.000` |
| Hedging | `ds_price_cv` vs `lw_cc` | `+0.06` | `1` | `[-2.06, +1.12]` | `[-0.98, +2.23]` | `0.557` | `[-3.66, +1.52]` | `1.000` |
| Hedging | `ds_price_cv` vs `lw_cc` | `+0.06` | `6` (v1) | `[-3.75, +1.55]` | `[-1.40, +4.02]` | `0.526` | `[-3.66, +1.52]` | `1.000` |
| Hedging | `ds_price_cv` vs `lw_cc` | `+0.06` | `12` (252d) | `[-3.86, +1.51]` | `[-1.36, +4.15]` | `0.514` | `[-3.66, +1.52]` | `1.000` |
| Hedging | `ds_price_cv` vs `ewma` | `+2.10` | `1` | `[-2.83, +6.66]` | `[-2.27, +7.28]` | `0.825` | `[-2.09, +12.76]` | `1.000` |
| Hedging | `ds_price_cv` vs `ewma` | `+2.10` | `6` (v1) | `[-1.93, +12.85]` | `[-7.63, +6.29]` | `0.713` | `[-2.09, +12.76]` | `1.000` |
| Hedging | `ds_price_cv` vs `ewma` | `+2.10` | `12` (252d) | `[-0.28, +12.29]` | `[-7.17, +4.54]` | `0.730` | `[-2.09, +12.76]` | `1.000` |

*Source: `results/tables/phase2_audit/historical_intervals.csv`, `results/tables/historical/comparisons.csv`.*

Notice that for `ds_price_cv` vs `lw_cc` pricing, moving from `block_dates = 1` to `6` or `12` widens the basic CI across zero (`+0.46%` at `b=6`, `+0.43%` at `b=12`) and increases unadjusted `p_improve` by ~65× (`0.0006` → `0.040`). Using `b = 12` (or non-overlapping dates / stationary bootstrap with data-driven block length) and a single consistent inference method (e.g., BCa or studentised block bootstrap, where CIs and p-values invert the same test) is required in Phase II.

---

### 2.2 Area 2 — Closed-Form Prices and Greeks

`scripts/audit_pricing.py` exported v1 outputs across **588 test cases** spanning deep ITM/OTM strikes, short to long maturities ($T \in \{1, 5, 21, 91, 365\}$ days), equal and strongly unequal volatilities ($(0.15, 0.45)$, $(0.50, 0.20)$), and correlations up to $\rho = 0.999$, and verified them in an isolated environment against QuantLib and 22-digit `mpmath` adaptive quadrature (`results/tables/phase2_audit/pricing_checks.csv`).

**Table 3 — Pricing & Greeks Verification Against QuantLib and 22-Digit `mpmath`**

| Contract | Quantity | Reference | Cases | Median Abs. Diff | Max Abs. Diff | Verdict |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Black–Scholes call | `price` | QuantLib `BlackCalculator` | 60 | `2.41e-15` | `2.13e-14` | Verified (V2) |
| Black–Scholes call | `price` | `mpmath` payoff integral | 60 | `5.22e-15` | `2.84e-14` | Verified (V2) |
| Black–Scholes put | `put` | `mpmath` + put-call parity | 60 | `3.57e-15` | `2.84e-14` | Verified (V2) |
| Black–Scholes call | `delta` | QuantLib `BlackCalculator` | 60 | `8.17e-22` | `3.77e-15` | Verified (V2) |
| Black–Scholes call | `vega` | QuantLib `BlackCalculator` | 60 | `1.39e-17` | `4.53e-14` | Verified (V2) |
| Margrabe exchange | `price` | QuantLib `AnalyticEuropeanMargrabeEngine` | 288 | `5.33e-15` | `3.27e-14` | Verified (V2) |
| Margrabe exchange | `price` | `mpmath` conditional integral | 288 | `3.55e-15` | `2.13e-14` | Verified (V2) |
| Margrabe exchange | `delta1` / `delta2` | QuantLib `AnalyticEuropeanMargrabeEngine` | 288 | `1.11e-16` / `4.16e-17` | `1.90e-13` / `1.90e-13` | Verified (V2) |
| Margrabe exchange | `drho` | `mpmath` central diff ($h=10^{-6}$) | 288 | `1.15e-13` | `1.07e-05`\* | Verified (V2)\* |
| Spread call ($K=5$) | `price` ($\rho \le 0.92$) | `mpmath` conditional integral | 144 | `~1.5e-14` | `4.97e-14` | Verified in v1 range |
| Spread call ($K=5$) | `delta1` / `delta2` ($\rho \le 0.92$) | `mpmath` conditional integral | 144 | `~2.4e-15` | `1.72e-14` | Verified in v1 range |
| **Spread call ($K=5$)** | **`price` ($\rho = 0.99$ / $0.999$)** | `mpmath` conditional integral | 48 / 48 | — | **`1.28e-04` / `4.58e-03`** | **FAIL (M1)** |
| **Spread call ($K=5$)** | **`delta1,2` ($\rho = 0.99$ / $0.999$)** | `mpmath` conditional integral | 48 / 48 | — | **`3.59e-04` / `1.39e-02`** | **FAIL (M1)** |

*\*For Margrabe `drho`, `1.07e-05` occurs solely at $\rho = 0.999$ where the $h = 10^{-6}$ finite difference has $O(h^2 / (1-\rho)^2)$ truncation error; closed-form verification in `test_margrabe_identities_and_greeks` matches to `< 1e-10` relative error at $\rho = 0.999$.*

**Table 4 — Spread Call Maximum Absolute Error by Correlation $\rho$ and Maturity `days`**

| Quantity | $\rho$ | `days = 1` | `days = 5` | `days = 21` | `days = 91` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `price` | `0.000` | `2.84e-14` | `3.55e-14` | `2.66e-14` | `4.62e-14` |
| `price` | `0.650` | `3.55e-14` | `3.73e-14` | `3.73e-14` | `4.80e-14` |
| `price` | `0.920` | `3.55e-14` | `3.55e-14` | `3.73e-14` | `4.97e-14` |
| `price` | **`0.990`** | `1.06e-05` | `3.20e-06` | `6.37e-05` | **`1.28e-04`** |
| `price` | **`0.999`** | `4.00e-04` | `1.11e-04` | `2.62e-03` | **`4.58e-03`** |
| `delta1` | `0.920` | `1.38e-14` | `1.64e-14` | `5.66e-15` | `1.72e-14` |
| `delta1` | **`0.990`** | `2.35e-04` | **`3.59e-04`** | `2.38e-04` | `1.73e-04` |
| `delta1` | **`0.999`** | `7.28e-03` | **`1.39e-02`** | `6.21e-03` | `9.31e-03` |
| `delta2` | **`0.999`** | `7.29e-03` | **`1.39e-02`** | `5.91e-03` | `1.05e-02` |

**Root cause (M1):** `src/covariancelab/derivatives/analytic.py:11-13,89-98` integrates the conditional Black price and its conditional exercise probabilities $N(d_1(z))$, $N(d_2(z))$ over a fixed 160-node Gauss–Legendre grid on $[-8.5, 8.5]$. As $\rho \to 1$, the conditional standard deviation $\sigma_{\text{cond}} = \sigma_1 \sqrt{(1 - \rho^2) T}$ shrinks toward zero, turning $N(d_1(z))$ into a near-step function at the root(s) $z^*$ of $F_1(z) = X_2(z) + K$. A global polynomial rule across the discontinuity loses accuracy catastrophically (worst case: $S_1 = 100, S_2 = 95, K = 5, \sigma_1 = 0.15, \sigma_2 = 0.45, \rho = 0.999, T = 5/365$, giving `delta1 = 0.4959` vs true `0.5098`, error `0.0139`; price error `0.0046` at $T = 91/365$). In v1, no simulated regime exceeded true $\rho = 0.92$, so v1 results were unaffected; in Phase II (where real equity/ETF pairs regularly exceed $\rho = 0.99$), this bug **must** be fixed before confirmation.

---

### 2.3 Area 3 — Basket Hedge Ratios and Hedging Impact

Version 1 uses the moment-matched lognormal ("Levy") approximation `levy_basket_delta` (`analytic.py:143-153`) for all basket delta hedges, and `levy_basket_call` for basket hedging premiums (`replicate.py:221`) as well as historical basket pricing errors (`historical.py:65,81`).

#### A. Accuracy of `levy_basket_delta` vs Pathwise Control-Variate Monte Carlo

`scripts/audit_basket.py accuracy` evaluated 864 train-split contract states (9 regimes × 4 dimensions × 2 basket families × 4 maturities × 3 moneynesses; 740 live cases with `delta_sum_mc > 0.05`) against a $2^{17} = 131,072$-path pathwise Monte Carlo delta using an aligned Gaussian geometric-basket control variate (`results/tables/phase2_audit/basket_delta_accuracy.csv`):

- **One-day hedging risk error** $\sqrt{(\Delta_{\text{Levy}} - \Delta_{\text{MC}})^\top \text{diag}(S)\Sigma\text{diag}(S)(\Delta_{\text{Levy}} - \Delta_{\text{MC}})} / \text{risk}(\Delta_{\text{MC}})$:
  - `basket_equal`: median `0.026%` (1d), `0.061%` (5d), `0.115%` (21d), `0.290%` (63d); max **`1.619%`** (63d; MC noise median `0.015%`).
  - `basket_concentrated`: median `0.015%` (1d), `0.073%` (5d), `0.163%` (21d), `0.383%` (63d); max **`2.816%`** (`student_t`, $N=10$, 63d, $m=0.95$; MC noise `0.059%`).
- **Levy basket price bias** (63d ATM, 72 cases): mean `+0.196%`, median `+0.119%`, max `+0.846%` (max abs error `0.134` vs max MC SE `0.0043`).

#### B. Impact of Re-Hedging Sealed Test Baskets With Accurate Deltas

`scripts/audit_basket.py rehedge 30` and `scripts/audit_basket_summary.py` re-ran **8,640 sealed-test basket hedges** (first 30 replicates/cell × 36 core cells × 2 basket families × 4 estimators: `ds_combined`, `lw_cc`, `dcc`, `oracle_cov`) using 2,048-point scrambled Sobol pathwise control-variate MC deltas and exact premiums, paired replicate-by-replicate against v1's stored Levy P&Ls (`results/tables/phase2_audit/basket_rehedge_summary.csv`). Across all 8,640 hedges, Levy and exact P&Ls have correlation **`0.99945`** (`sd(pnl_levy - pnl_exact) = 0.0319` vs `sd(pnl_levy) = 0.9598`; max premium error `0.199` on mean premium `4.405`).

**Table 5 — Sealed-Test Hedging Comparison (30 reps/cell, 36 cells): v1 Levy Deltas vs Accurate Pathwise CV-MC Deltas**

| Scope | `a` vs `b` | v1 Levy (%) [95% CI] | Accurate MC (%) [95% CI] | Shift (pp) [95% CI] | Conclusion Changed? |
| --- | --- | :---: | :---: | :---: | --- |
| Baskets only | `ds_combined` vs `lw_cc` | `+0.014` `[-0.028, +0.059]` | `+0.012` `[-0.118, +0.138]` | `-0.002` `[-0.128, +0.115]` | No |
| Baskets only | `ds_combined` vs `dcc` | `+1.468` `[+0.869, +2.101]` | `+1.219` `[+0.581, +1.895]` | `-0.247` `[-0.462, -0.035]` | No (`dcc` still wins) |
| Baskets only | `ds_combined` vs `oracle_cov` | `+18.702` `[+15.877, +22.311]` | `+18.607` `[+15.806, +22.245]` | `-0.080` `[-0.350, +0.213]` | No |
| All 5 families | `ds_combined` vs `lw_cc` | `-2.354` `[-2.958, -1.612]` | `-2.354` `[-2.958, -1.618]` | `-0.001` `[-0.051, +0.046]` | No |
| All 5 families | `ds_combined` vs `dcc` | `+0.258` `[-0.917, +1.774]` | `+0.159` `[-1.013, +1.672]` | `-0.099` `[-0.185, -0.014]` | No |
| All 5 families | `ds_combined` vs `oracle_cov` | `+12.055` `[+10.527, +14.308]` | `+12.019` `[+10.495, +14.279]` | `-0.032` `[-0.142, +0.084]` | No |

*Source: `results/tables/phase2_audit/basket_rehedge_summary.csv`.*

**Verdict (m2):** Levy delta approximation error caused a statistically detectable but substantively tiny `-0.25 pp` shift on basket-only `ds_combined` vs `dcc` (`-0.10 pp` across all five families) and virtually zero shift (`-0.001 pp`) vs `lw_cc`. No hedging conclusion changes. One minor documentation flaw exists: `reports/limitations.md:23` states *"Basket prices use Monte Carlo"* without noting that `src/covariancelab/experiments/historical.py:65,81` and hedging premiums (`replicate.py:221`) use `price()`, which defaults to `basket="levy"`.

---

### 2.4 Area 4 — The Two Post-Sealed-Test Reporting Corrections

`reports/limitations.md:50-52` records:
> *"The sealed test ran once. Afterwards, two reporting errors were fixed: a table compared oracle estimators with a baseline from a different set of regimes, and a chart title was cut off. Same-scope figures for the oracle comparison and the historical influence check were added. No estimator, protocol item, simulated result or confirmatory number changed."*

**What the repository artifacts confirm:**
1. **Oracle scope fix is visible in `analysis.py` and `all_estimators.csv`:** `src/covariancelab/experiments/analysis.py:90-94` explicitly evaluates `oracle_lambda_price`, `oracle_lambda_frob`, and `ds_combined` on `st = core[~core.regime.isin(DYNAMIC_REGIMES)]` (`scope == "static"`, 24 cells, 4,800 replicates), and line 114 drops oracle rows from `frobenius_vs_pricing.csv`.
2. **Chart formatting and exploratory historical influence check are visible in `figures.py` and `historical/influence.json`:** `results/metadata/historical/influence.json` is timestamped `2026-12-26T23:19:59+00:00` with explicit status `"exploratory, run after the test results were seen"`, and `results/metadata/research/analysis.json` is timestamped `2026-12-26T23:32:53+00:00` (25 minutes after `run_test.json` finished at `23:07:49+00:00`).
3. **`source_sha256` progression is consistent with post-test edits to reporting/analysis code:**
   - `run_validation.json` (`21:45:38Z`) and `run_test.json` (`22:01:35Z`) share the **identical** `source_sha256 = 6b8cccfe9ecf...`.
   - `historical/run.json` (which calls `source_hash()` at completion, `23:09:47Z`) records `f041125192e1...`.
   - Tag `v1.0` (`b5145e0` / `d92bb0d`) hashes to `24e5ac736c8f...`.
4. **Independent bit-for-bit replay (`scripts/audit_replay.py`, `results/tables/phase2_audit/sealed_replay.csv`):** Re-running **19 sealed test replicates** (all 9 regimes × `{(n=10, rep=0), (n=25, rep=137)}` plus `(high_corr_pairs, n=100, rep=199)`) using the current `v1.0` codebase reproduces all 57 stored table slices (`pricing`, `matrix`, `hedging`) with **`max_rel_diff = 0.0`**, identical row counts, and identical finite/NaN patterns. This directly verifies that the simulation, pricing, estimator, and hedging code in `v1.0` is functionally identical to the code that generated `results/raw/research/test/*.parquet`.

**What git history CANNOT prove (M4):**
The repository has only four commits up to `v1.0`: `4813733` (`Initial commit`), `b5145e0` (`Add CovarianceLab: derivative-specific covariance estimation study`), `480f7b8` (NIFTY report stats), and `d92bb0d` (CI checkout action). All validation, test, and historical runs executed against a dirty working tree on `4813733` (`"git_dirty": true`). Because no commit was recorded before opening the sealed test or before applying the two reporting fixes, git history **cannot** independently prove:
- which exact lines changed between `source_sha256 = 6b8cccfe...` and `24e5ac73...`,
- whether any unpublished exploratory checks preceded the recorded post-test fixes, or
- that all 7,181 non-replayed replicates were untouched (though 19/19 exact `0.0` matches across all 9 regimes and 3 asset counts make estimator modification implausible).

---

### 2.5 Area 5 — Benchmark Label Accuracy and Fairness

`scripts/audit_benchmarks.py` and `scripts/audit_sensitivity.py` tested every benchmark family on fresh train-split windows (never touching the sealed test).

**Table 6 — Benchmark Audit Summary**

| Benchmark | Label in v1 | Implementation Check vs Reference | Fairness & Structural Assessment |
| --- | --- | --- | --- |
| `lw_cc` | Ledoit–Wolf constant correlation | Matches LW (2004, JPM) paper formula (`< 2.39e-16`) and authors' `covCor.py` (`< 2.16e-16`) across all 9 regimes, $N \in \{10, 50\}$ (`shrinkage_checks.csv`). Preserves sample variances (`< 1.53e-16`). | **Accurate & fair.** Exact canonical implementation. |
| `lw_identity` | Ledoit–Wolf linear (identity) | Wraps `sklearn.covariance.ledoit_wolf` scaled by `T/(T-1)` to match unbiased sample covariance (`static.py:33-37`). | **Accurate & fair.** |
| `nls` | Ledoit–Wolf 2020 nonlinear | Matches LW (2020) Sec. 4.7 analytical formula (`< 1.83e-16`) and PyPI `nonlinshrink` (`< 2.79e-9`) across all 9 regimes, $N \in \{10, 50\}$. | **Accurate & fair.** Alters sample variances by `0.7%–19.3%` (`variances_changed_nls`), explaining poor pricing vs variance-preserving `lw_cc` on structured pairs. |
| `dcc` | DCC-GARCH (composite likelihood) | Variance-targeted GARCH(1,1) + correlation-targeted DCC(1,1) with **contiguous-pair `(i, i+1)`** composite likelihood (Pakel et al. 2021) + 5-step coarse grid (`dynamic.py:89-150`). | **Label accurate; quirks do NOT weaken it (m3).** See detailed checks below. Missing Aielli cDCC and DCC-NL (already noted in `limitations.md:12`). |
| `ewma` | EWMA | RiskMetrics zero-mean exponentially weighted covariance (`dynamic.py:18-23`), normalised weights; validation selected $\lambda = 0.99$ (grid edge `{0.94, 0.97, 0.99}`). | **Accurate.** Zero-mean assumption exact in simulation, negligible (~`0.1%` var) on historical data. |
| `kalman_factor` | PCA factor + Kalman factor variance | Scalar AR(1) QML on bias-corrected log block variances (`kalman.py:47-122`); log-likelihood matches `statsmodels.SARIMAX` to `< 6.85e-9` (`kalman_checks.csv`). | **Formula accurate, weak identification (m4).** At selected `m = 10` (25 obs on $T=252$), collapses to zero state variance (`sd < 1e-3`) in 75% (`factor`), 35% (`shock`), 20% (`tv_factor_vol`) of windows. |
| `direct_garch` | Direct GARCH on payoff projection | Fits variance-targeted GARCH(1,1) to `X @ a` (`a = c.direction(mkt)`: `[1,-1]` exchange, Kirk spread, forward-weighted basket) and scales `w.S` uniformly to match forecast variance (`registry.py:211-224`). | **Accurate & fair.** Algebraically exact for Margrabe; inherits GARCH grid-search noise. |

**Closer look at DCC-GARCH fairness (`dcc_checks.csv`, `garch_checks.csv`, `dcc_benchmark_strength.csv`):**
- **Grid-search suboptimality:** Univariate GARCH (`108` series) shows median NLL gap `3e-5` vs continuous Nelder–Mead, but `14/108` series exceed `0.1` (max `0.984`) and `59/108` sit at `alpha = 0`. DCC (`36` windows, $N=10$) shows median NLL gap `0.0089`, mean `0.262`, max `3.567` (`student_t`), with `17/36` at the boundary `a = 0` (`0/4` in `corr_switch`).
- **Asset-ordering dependence:** Because `_dcc_nll` sums only over contiguous pairs `(0,1), (1,2), ..., (n-2,n-1)`, permuting the asset columns changes forecast correlations by mean RMSD `0.0106` (max `0.0141`) in `corr_switch`, `0.0046` in `shock`, and `0.0026` (max `0.0100`) in `high_corr_pairs` (where unpermuted contiguous pairs fortuitously include all $N/2$ high-correlation pairs!).
- **Does this handicap DCC as a v1 benchmark? No.** On 40 train replicates per regime ($N = 10$, Margrabe pricing RMSE across all 45 pairs; `dcc_benchmark_strength.csv`):

| Regime | `dcc_composite_optimum` vs `dcc_v1` (%) [95% CI] | `dcc_full_likelihood` vs `dcc_v1` (%) [95% CI] | `lw_cc` vs `dcc_v1` (%) |
| --- | :---: | :---: | ---: |
| `corr_switch` | `+0.50` `[-0.07, +1.30]` | **`+7.40`** `[-1.20, +16.99]` | `+7.16` |
| `shock` | `+0.19` `[+0.05, +0.40]` | `+1.16` `[-0.05, +2.84]` | `+7.24` |
| `tv_factor_vol` | `+0.34` `[-0.08, +1.12]` | `+0.98` `[-0.42, +2.66]` | `-3.29` |
| `high_corr_pairs` | `+0.09` `[+0.00, +0.24]` | `-0.03` `[-0.08, +0.01]` | `+12.40` |

Continuous optimisation of the composite likelihood is marginally *worse* out of sample (`+0.09%` to `+0.50%`), and full Gaussian DCC MLE is markedly worse in `corr_switch` (`+7.40%`) due to the well-known finite-sample downward bias in `a` (`a_full = 0.010–0.022` vs `a_v1 = 0.052–0.074`). Thus v1's DCC benchmark was not unfairly weakened, though Phase II should eliminate asset-order dependence (using all pairs or random/stratified pair subsets) and add DCC with nonlinear shrinkage / Aielli cDCC where appropriate.

---

### 2.6 Area 6 — Data Leakage Verification (V3)

Leakage was audited by three independent methods:
1. **Architectural & static audit:** `Workspace` (`src/covariancelab/covariance/registry.py:37-43`) accepts only `returns` (past window), `contracts`, `mkt`, `H`, and `opts`. Static search across `src/covariancelab/` confirms `SimulatedMarket.true_cov`, `average_cov`, and `variances()` are referenced strictly in `regimes.py` and in reference/oracle blocks of `replicate.py:141,202,215,218`.
2. **Adversarial runtime scrambling (`tests/test_audit_v1.py:119-146`):** For `high_corr_pairs` and `shock`, future returns `s.returns[T:]` were overwritten with random Gaussian noise and all hidden covariance matrices `s.states` were replaced by `1e-3 * I`. Every contract-level matrix produced by all **28 deployable estimators** in `REGISTRY` was **bit-for-bit identical** (`np.array_equal`).
3. **Hedging & historical window boundary check:**
   - In `replicate.py:207-214`, hedging re-estimates at days `d in {0, 21, 42}` on `sim.returns[d : T + d].copy()` using spot `S[d]` (built from returns up to `T + d - 1`). No return at index `>= T + d` enters `Workspace`; `sim.average_cov(T + d, T + H)` is stored strictly under `oracle_cov`.
   - In `historical.py:69-70,140-142`, each walk-forward window uses `X[s + d - T : s + d].copy()`, and validation/test period splits require the entire `[date, date + H - 1]` option life to fall inside the period (no overlapping horizons between validation and test; early 2020 test estimation windows naturally include 2019 past returns, as standard in rolling walk-forward).

**Verdict:** Zero leakage into any deployable estimator.

---

### 2.7 Area 7 — Protocol Integrity and Timestamp Ordering

**Recorded hash verification (`tests/test_audit_v1.py:149-159`):**
- `results/metadata/research/protocol_seal.json` records `sha256 = 61f530f0f0705d6f0a8a55c64477cf2340c59e1cc8b2b81dfa6f200afd303d4d`, which matches `results/metadata/research/protocol.json` raw bytes (CRLF on Windows; LF bytes hash to `0fdb255a...`).
- `results/metadata/historical/run.json` records `protocol_sha256 = e56a237a1dfba2669b3c208661f9d13d8de93b0c87d223926fa0ebb57283cc8d`, matching `results/metadata/historical/protocol.json` (CRLF bytes; LF bytes hash to `8f0b43b0...`).

**Recorded chronological sequence (2026-12-26 UTC):**

| Timestamp (UTC) | Artifact | `source_sha256` | Notes |
| --- | --- | --- | --- |
| `21:32:05` – `21:40:31` | `research/run_gate_train.json` | `fba10ede...` | Train gate run |
| `21:40:59` | `research/gate_development.json` | — | Development gate recorded |
| `21:45:38` – `22:00:51` | `research/run_validation.json` | `6b8cccfe...` | 36 core cells × 60 reps |
| `22:00:52` | `research/selection.json` | — | Selected `ds_combined`, `dcc`, `abl_100` |
| `22:01:28` | `research/protocol.json` & `protocol_seal.json` | — | Sealed (`61f530f0...`) |
| `22:01:35` | `research/test_access_log.json` | — | Single access entry (`len == 1`) |
| `22:01:35` – `23:07:49` | `research/run_test.json` | `6b8cccfe...` | 68/68 cells × 200 reps (`3974s`) |
| `23:09:41` / `23:09:47` | `historical/{protocol,run}.json` | `f0411251...` | `wall_seconds = 1190s` (started ~`22:50`, concurrent with test) |
| `23:19:59` | `historical/influence.json` | — | Exploratory post-test influence check |
| `23:32:53` | `research/analysis.json` | — | Re-run after reporting fixes |
| Post-run commit | `git b5145e0` / `tag v1.0` (`d92bb0d`) | `24e5ac73...` | Single bulk commit of study + reporting fixes |

**Limits of self-recorded timestamps (M4):** All timestamps and hashes were generated locally on one machine with no external timestamp authority or pre-test git commit/tag (`git_commit = 4813733`, `git_dirty = true` in every metadata file). Local timestamps are trivially forgeable in principle and prove only internal consistency of the logged pipeline, not cryptographic pre-registration. What *is* independently established is that `v1.0` code replays the sealed test raw files bit-for-bit (`19/19` replicates, `max_rel_diff = 0.0`).

---

## 3. Proposed Patches (Documented Only — Do Not Edit Version 1)

These patches are specified for Phase II (or any v2 fork); **version 1 files are intentionally left unmodified**.

### Patch 1 — Kink-Split Quadrature for `spread_call` (Fixes M1)

Replace the single global 160-node rule on `[-8.5, 8.5]` in `analytic.py:spread_call` with kink-split Gauss–Legendre integration around the exercise root(s) $z^*$ of $g(z) = \log(F_1(z) / (X_2(z) + K)) = 0$ (plus a small window $z^* \pm 6 \sigma_{\text{cond}} / |\beta - s_2|$):

```python
def spread_call_accurate(S1, S2, K, v1, v2, c12, T, r, q1=0.0, q2=0.0, with_delta=False):
    # For each scalar/pair: find sign changes of g(z) = log(F1(z) / (X2(z) + K)) on [-10, 10],
    # refine roots with Brent's method, add transition brackets z* +/- 6*sqrt(cond)/max(|beta-s2|, 1e-3),
    # and apply composite 32-node Gauss-Legendre on each sub-interval.
    # For rho <= 0.95, the fast vectorised 160-node rule already achieves < 1e-13 and can remain the fast path.
    ...
```

### Patch 2 — Consistent Bootstrap Inversion and Block Length (Fixes M3, m5)

In `evaluation/inference.py`:
- Replace mixed percentile-CI / basic-p-value logic in `_summary()` with a single consistent method: either **studentised (bootstrap-t) / BCa** intervals paired with matching test-inverted p-values, or at minimum percentile p-values `p(draws >= 0)` paired with percentile CIs (or basic CIs paired with basic p-values) — never mixing the two.
- Use symmetric log-scale equivalence bounds `[-m, +m]` where `m = -np.log1p(-margin)` (or specify the margin directly in log-RMSE points).
- For rolling historical walk-forwards with window `T` and step `s`, set the minimum block length to at least $\lceil T / s \rceil$ (`block_dates >= 12` for $T=252, s=21$) and report sensitivity across `block_dates` (or use Politis–White automatic stationary block length / non-overlapping windows).

### Patch 3 — Per-Replicate Paired Sobol Draws (Fixes m1)

In `experiments/replicate.py:143-144`:

```python
# Before (shared across all replicates):
Z  = _normals(paths, cell.n, rng_seed(seed, split, "paths"))
Zr = _normals(ref_paths, cell.n, rng_seed(seed, "reference", "paths"))

# After (paired across estimators within rep, independent across reps):
Z  = sobol_normals(paths, cell.n, rng_seed(seed, split, cell.key, rep, "paths"))
Zr = sobol_normals(ref_paths, cell.n, rng_seed(seed, split, cell.key, rep, "ref"))
```

### Patch 4 — Permutation-Invariant Composite DCC + Continuous Polishing (Fixes m3)

In `covariance/dynamic.py`:
- Replace contiguous-pair `(i, i+1)` composite likelihood with all $\binom{N}{2}$ pairs (for $N \le 30$) or a deterministic, asset-order-invariant random/complete-graph pair subset (seeded independently of asset order or averaging over balanced $k$-regular pairings) and polish the coarse grid winner with L-BFGS-B / Nelder–Mead.
- Where dynamic benchmarks are primary, include Aielli (2013) cDCC and DCC-NL (Engle–Ledoit–Wolf 2019).

### Patch 5 — Line-Ending-Safe Protocol Hashing & Git-Tagged Pre-Registration (Fixes M4, m6)

In `experiments/pipeline.py:116-127`:

```python
def canonical_json_bytes(obj: dict) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")

# Always hash normalised LF bytes so Windows/Linux checkouts agree:
raw = (P.meta / "protocol.json").read_bytes().replace(b"\r\n", b"\n")
h = hashlib.sha256(raw).hexdigest()
```

And commit + tag the sealed `protocol.json` and `protocol_seal.json` on a **clean** git tree (`git_dirty == False`) **before** executing the confirmation run.

---

## 4. Explicit Pre-Confirmation Checklist for Phase II

Before Phase II opens its confirmation dataset, every item below must be verified:

- [ ] **Fix spread-option pricing and deltas for $\rho \ge 0.99$ (M1).** Verify against `mpmath` adaptive quadrature across $\rho \in [0.95, 0.9999]$, unequal vols, and $T \in \{1, 5, 21, 63, 252\}$ days with max price & delta error $< 10^{-8}$.
- [ ] **Do not rely on fixed-regime-mix CIs as evidence of cross-regime generality (M2).** Report both replicate-clustered CIs (Monte Carlo precision) and per-regime / leave-one-regime-out / regime-level dispersion; pre-specify primary claims per market structure or pair class rather than only an equal-weighted cross-regime grand mean.
- [ ] **Fix bootstrap CI / p-value consistency and historical block length (M3).** Ensure CIs and p-values invert the same bootstrap distribution (no percentile-CI + basic-p-value mismatch). For rolling real-data walk-forwards, use `block_dates >= ceil(T / step)` (covering the full estimation-window overlap) and report block-length sensitivity (`1, 3, 6, 12+`) and top-date influence.
- [ ] **Commit and tag the sealed protocol on a clean git tree BEFORE running confirmation (M4, m6).** Require `git_dirty == False` when sealing and running confirmation; canonicalise LF line endings in `verify_protocol()`; freeze `source_sha256` before the confirmation run and keep post-run reporting scripts strictly separate from simulation/estimator code.
- [ ] **Use per-replicate paired Monte Carlo draws if any MC pricer is scored (m1).** Never share a single Sobol draw matrix across replicates; verify MC draw noise is captured inside the replicate bootstrap.
- [ ] **Use accurate basket deltas (pathwise CV-MC) and state clearly wherever Levy is used (m2).** Do not use Levy for scored basket pricing errors while claiming Monte Carlo pricing.
- [ ] **Make composite DCC permutation-invariant and broaden hyperparameter grids (m3, m4).** Avoid contiguous-pair `(i, i+1)` dependence on asset order; expand any tuning grid that hit a boundary in v1 (`ewma_lambda`, `combined_alpha`, `kalman_block`) during development/validation before sealing.
- [ ] **Add a hedging-loop leakage test alongside the pricing leakage test.** Verify by automated adversarial scrambling that neither pricing nor multi-step hedging re-estimation can see future returns or hidden covariance states.

---

## 5. What Could Not Be Verified

In keeping with a sceptical audit, the following points remain **unverifiable** from the repository:

1. **True pre-registration and single-look integrity of v1's sealed test.** Because all runs took place locally on a dirty `4813733` tree and were committed in one post-hoc commit (`b5145e0`), neither git history nor local JSON timestamps can rule out a prior unpublished test preview or re-run before the recorded `22:01:35Z` run.
2. **Exact diff of the two post-sealed-test reporting fixes.** Because `source_sha256` changed from `6b8cccfe...` (`run_test.json`) to `24e5ac73...` (`v1.0`) without intermediate commits, the exact pre-fix reporting code cannot be inspected line by line.
3. **Bit-for-bit equality of the remaining 7,181 sealed core replicates and side-grid cells.** Only 19 representative replicates (all 9 regimes × `n=10, 25`, plus `high_corr_pairs n=100 rep=199`) were replayed (`19/19` matched with `max_rel_diff = 0.0`).
4. **Full 200-replicate basket re-hedging.** Accurate pathwise CV-MC re-hedging covered `30` replicates per cell (`8,640` hedges across all 36 core cells), not all `200` replicates (`57,600` hedges), though the paired shift CI (`[-0.185, -0.014] pp` on all 5 families vs `dcc`, `[-0.051, +0.046] pp` vs `lw_cc`) is already tight enough to rule out any conclusion change.
5. **DCC benchmark strength at $N = 50$ or $N = 100$, and against DCC-NL / Aielli cDCC.** `dcc_benchmark_strength.csv` tested $N = 10$ (40 reps/regime) because full Gaussian DCC MLE is prohibitively slow and ill-conditioned at $N = 100$; stronger modern dynamic benchmarks (DCC-NL, cDCC) were not implemented in v1.
6. **Historical Yahoo Finance raw price integrity and survivorship.** `results/raw/historical/` uses a local opt-in Yahoo Finance download (`49` surviving large-cap tickers; `EA` dropped for missing data) that is not redistributed and cannot be audited against point-in-time delisted equity data or real market option prices.
