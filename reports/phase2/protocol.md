# Phase II Pre-Registered Confirmation Protocol

**Title:** CovarianceLab Phase II — Covariance Shrinkage and Exchange Options on Highly Correlated Assets  
**Status:** Finalised draft ready for sealing (confirmation seeds and sealed 2020–2026 real prices have **NOT** been opened)  
**Machine-readable mirror:** [`results/metadata/phase2_research/protocol.json`](../../results/metadata/phase2_research/protocol.json)  
**Configurations covered:** `configs/phase2_research.yaml` (controlled simulation) and `configs/phase2_pairs.yaml` (sealed 2020–2026 real pairs)

---

## 1. Research Questions and Scope

Phase II tests two linked claims arising from version 1 of CovarianceLab, on **fresh** synthetic and empirical data:

1. **Primary question (shrinkage failure at high correlation):** Does standard covariance shrinkage toward constant
   correlation (`lw_cc`) induce a large, economically meaningful pricing error on at-the-money (ATM) exchange options
   written on highly correlated pairs—driven overwhelmingly by squared bias—across every simulated market structure and
   on eligible high-correlation real pairs?
2. **Key secondary question (targeted vs. direct estimation):** Given that matrix-level shrinkage fails at high
   correlation, does a pre-selected targeted spread estimator (`c3_combo`) outperform the strongest **direct**
   univariate spread-variance estimator (`direct_garch`), or is the remedy simply unshrunk / direct estimation of the
   spread itself?

No observed market option prices are used. All option values and delta-hedging paths are synthetic, model-based
evaluations under Margrabe's formula; no trading profitability is claimed.

---

## 2. Frozen Estimator Selection and Benchmarks

### 2.1 Selection Rule (Validation Only)

All estimator choices were frozen exclusively on **Phase II simulation validation data** (`phase2_research/validation`,
200 replicates, core cells with \(\rho \ge 0.90\), ranked by lowest mean log ATM price RMSE). Neither version 1's sealed
test set nor any Phase II confirmation data (synthetic or 2020–2026 real pairs) played any role in selection.

Five pre-specified candidates (`c1_gated_log`, `c2_peer_eb`, `c3_combo`, `c4_kalman`, `c5_combo_eb`) and three EWMA
decays (\(\lambda \in \{0.94, 0.97, 0.99\}\)) were evaluated:

- **Selected targeted candidate:** **`c3_combo`** — geometric mean (equal-weight log average) of `direct_sample` and
  `direct_garch` spread variances, \(\hat v_{\text{C3}} = \exp\bigl(\tfrac{1}{2}\log \hat v_{\text{sample}} + \tfrac{1}{2}\log \hat v_{\text{GARCH}}\bigr)\).
  Ranked #1 on validation (`-1.53%` vs `direct_garch`, 95% CI `[-3.52%, +0.56%]`).
- **Strongest direct benchmark:** **`direct_garch`** — direct univariate GARCH(1,1) multi-step average spread variance.
- **Selected EWMA decay:** **`0.99`** (dominant over `0.97` and `0.94` on both development and validation).
- **Strongest conventional matrix benchmark:** **`sample`** (algebraically identical to `direct_sample`).
- **Pre-registered expectation for H2:** Because validation shows `-1.45%` (`[-3.43%, +0.62%]`, `-0.03 bp`) on the
  primary correlation set \(\{0.95, 0.98, 0.99\}\), a **null / equivalence outcome** (within \(\pm 5\%\)) is expected on
  confirmation.

### 2.2 All 11 Benchmarks (with Algebraic Identities Flagged)

Every confirmation run evaluates the selected candidate `c3_combo` alongside all 11 benchmarks below (plus the other four
screened candidates logged for transparency):

| # | Benchmark ID | Description | Algebraic Identity / Notes |
| --- | --- | --- | --- |
| 1 | `direct_sample` | Direct sample variance of \(r_1 - r_2\) | Algebraically identical to matrix `sample` (\(a'Sa\)); counted once |
| 2 | `lw_identity` | Ledoit-Wolf linear shrinkage, scaled-identity target | Matrix estimator (version 1 registry, unchanged) |
| 3 | `lw_cc` | Ledoit-Wolf linear shrinkage, constant-correlation target | Primary test subject (`H1`, `H1_real`, `S5`) |
| 4 | `nls` | Ledoit-Wolf (2020) analytical nonlinear shrinkage | Secondary test (`S2`) |
| 5 | `factor_pca` | PCA factor covariance (Bai-Ng factor count) | Matrix estimator |
| 6 | `direct_ewma_0.99` | Direct EWMA spread variance (\(\lambda = 0.99\)) | Algebraically identical to matrix `ewma_0.99`; counted once |
| 7 | `dcc` | DCC-GARCH (all-pairs composite, order-invariant) | Phase II `dcc.py` over all \(N(N-1)/2\) unordered pairs (m3); secondary test (`S4`) |
| 8 | `direct_garch` | Direct univariate GARCH(1,1) spread variance | Strongest direct benchmark (`H2`, `H2_real`, `S3`, `S4`, `S6`) |
| 9 | `ds_combined` | Derivative-specific shrinkage (version 1 selection, \(\alpha=0.75\)) | Secondary test (`S3`) |
| 10 | `ds_price_cv` | Derivative-specific shrinkage (block cross-validation) | Matrix estimator |
| 11 | `oracle` | True average spread variance over \([t, t+H)\) | Infeasible theoretical lower bound (hedging only; simulation only) |

---

## 3. Part A — Controlled Simulation Confirmation Study

### 3.1 Experimental Design, Seeds, and Replicates

- **Configuration:** `configs/phase2_research.yaml` (311 cells across `core`, `size`, `window`, and `maturity` stages;
  common random numbers shared across all 311 cells within each replicate).
- **Primary correlation set:** \(\rho \in \{0.95, 0.98, 0.99\}\) (core stage: 3 market structures \(\{\text{equi}, \text{factor}, \text{peers}\} \times 4\) regimes \(\{\text{static}, \text{student\_t}, \text{sv}, \text{rho\_switch}\} \times 2\) volatility ratios \(\{1.0, 1.5\} \times 3\) correlations \(= 72\) cells).
- **Reference correlation set:** \(\rho \in \{0.50, 0.70\}\) (48 core cells), used to test that relative shrinkage damage
  grows with correlation.
- **Outcome metric:** At-the-money Margrabe exchange-option price RMSE, evaluated via the exact Margrabe formula (never
  first-order Taylor approximation), averaged with equal weight per core cell, reported as both **mean log RMSE ratio**
  (back-transformed to percentage change) and **mean RMSE difference in basis points (bp) of spot**.
- **Confirmation sample size:** **`R = 1,000` independent replicates**.
- **Seed rule:** `np.random.SeedSequence([20261227, 103, replicate])` for `replicate = 0, ..., 999`. Development used
  stream `101` and validation used stream `102`; stream `103` is locked in `simulate.py` until unlocked by `phase2 confirm`.
- **Inference:** Whole-replicate nonparametric bootstrap with **10,000 draws** (resampling replicates with common weights
  across all cells, estimators, and horizons; never treating cells or contracts within a replicate as independent).

### 3.2 Pre-Registered Simulation Hypotheses and Effect-Size Margins

| ID | Comparison (`a` vs `b`) | Scope & Metric | Minimum Meaningful Effect Size | Confirmation Rule |
| --- | --- | --- | --- | --- |
| **H1 (Primary)** | `lw_cc` vs `direct_sample` | Core \(\rho \in \{0.95, 0.98, 0.99\}\), ATM pricing RMSE, evaluated separately within each of the 3 market structures + slope vs \(\{0.50, 0.70\}\) | **Absolute:** \(> +5.0\text{ bp}\) of spot **AND** **Relative:** \(> +10\%\) RMSE | **All three** must pass at one-sided \(\alpha = 0.05\) (lower 90% CI bound exceeds threshold): (i) `diff_lo90 > +5.0 bp` in every structure, (ii) `pct_lo90 > +10%` in every structure, and (iii) correlation contrast `slope_lo90 > 0`. |
| **H2 (Key Secondary)** | `c3_combo` vs `direct_garch` | Core \(\rho \in \{0.95, 0.98, 0.99\}\), ATM pricing RMSE | **Absolute:** \(\le -0.5\text{ bp}\) **AND** **Relative:** \(\le -5\%\) RMSE; **Equivalence margin:** \(\pm 5\%\) | **Hierarchical gatekeeping:** tested confirmatively **only if H1 is supported**. Classified via 90% CI (two one-sided tests at \(\alpha = 0.05\) each): *meaningfully better* (`pct_hi90 < 0` and point estimate \(\le -5\%\) and \(\le -0.5\text{ bp}\)), *better below meaningful size* (`pct_hi90 < 0` otherwise), *equivalent within \(\pm 5\%\)* (`-5% < pct_lo90` and `pct_hi90 < +5%`), *worse* (`pct_lo90 > 0`), or *inconclusive*. |
| **S1** | `lw_identity` vs `direct_sample` | Core \(\rho \in \{0.95, 0.98, 0.99\}\), ATM pricing RMSE | Two-sided, Holm-adjusted | Scaled-identity shrinkage also adds error |
| **S2** | `nls` vs `direct_sample` | Core \(\rho \in \{0.95, 0.98, 0.99\}\), ATM pricing RMSE | Two-sided, Holm-adjusted | Analytical nonlinear shrinkage also adds error |
| **S3** | `ds_combined` vs `direct_garch` | Core \(\rho \in \{0.95, 0.98, 0.99\}\), ATM pricing RMSE | Two-sided, Holm-adjusted | Version 1 derivative-specific shrinkage differs from direct GARCH |
| **S4** | `dcc` vs `direct_garch` | Core \(\rho \in \{0.95, 0.98, 0.99\}\), ATM pricing RMSE | Two-sided, Holm-adjusted | Multivariate DCC-GARCH differs from direct univariate GARCH |
| **S5** | `lw_cc` vs `direct_sample` | Core factor \(\rho \in \{0.95, 0.98, 0.99\}\), daily hedging P&L RMSE (0 bps cost) | Two-sided, Holm-adjusted | Shrinkage also worsens daily delta-hedging error |
| **S6** | `c3_combo` vs `direct_garch` | Core factor \(\rho \in \{0.95, 0.98, 0.99\}\), daily hedging P&L RMSE (0 bps cost) | Two-sided, Holm-adjusted | Targeted estimator changes daily delta-hedging error |

**Justification of minimum meaningful effect sizes:**
- **H1 (`5.0 bp` absolute and `10%` relative):** At \(\rho = 0.98\) and \(\sigma = 25\%\), a 63-day ATM exchange option is
  worth roughly 100 bp of spot (spread vol \(\approx 5\%\)). A 5 bp absolute and 10% relative RMSE penalty exceeds typical
  institutional bid-ask spreads and sampling noise from a 252-day window (~4.5% price RMSE), ensuring statistical
  significance cannot be confused with economic triviality. Requiring both absolute and relative thresholds prevents
  inflation from vanishing denominators at \(\rho \to 1\).
- **H2 (`0.5 bp` absolute and `5%` relative; \(\pm 5\%\) TOST equivalence):** A gain smaller than 5% of RMSE (or 0.5 bp)
  reduces daily hedging RMSE by less than 0.1% (by the second-order hedging inflation law) and does not justify moving
  beyond a simple direct univariate spread estimator.

### 3.3 Multiplicity Control, Bootstrap Consistency, and Dispersion Reporting

1. **Primary and Key Secondary (`H1` \(\to\) `H2`):** Fixed-sequence hierarchical gatekeeping controls family-wise Type I
   error at \(\alpha = 0.05\) with no Bonferroni penalty: `H2` receives confirmatory status if and only if `H1` passes all
   three conditions.
2. **Equivalence (`H2`):** Two one-sided tests (TOST) at \(\alpha = 0.05\) each, implemented via the 90% percentile
   replicate-bootstrap interval lying strictly inside \((-5\%, +5\%)\), paired with the matching percentile TOST
   \(p\)-value from the same 10,000 bootstrap draws.
3. **Secondary family (`S1`–`S6`):** Two-sided **percentile-bootstrap \(p\)-values** inverted from the exact same
   10,000-draw replicate bootstrap distribution as the 95% percentile CIs (`p_two_sided = min(1, 2 * min(P(BL <= 0), P(BL >= 0)))`
   with `(k + 1) / (B + 1)` finite-sample resolution), adjusted across all 6 tests by the **Holm-Bonferroni** step-down
   procedure at family-wise \(\alpha = 0.05\). Percentile CIs are never mixed with basic or normal-approximation \(p\)-values.
4. **Per-structure, per-regime, and cell-level dispersion (M2):** Every primary and key-secondary simulation evaluation
   reports not only pooled replicate-bootstrap CIs, but also separate estimates and CIs for each of the 3 market
   structures (`equi`, `factor`, `peers`), each of the 4 return regimes (`static`, `student_t`, `sv`, `rho_switch`),
   per-cell quantiles (`min`, `Q25`, `median`, `Q75`, `max`, `IQR`, `SD`, share favouring `a`), and leave-one-regime-out
   (`LORO`) / leave-one-structure-out (`LOSO`) ranges (`dispersion_H1_H2.csv` and `hypotheses_*.json`).

### 3.4 Power Calculation

Using the **larger** standard error across the 200-replicate development and validation splits (`power()` in
`protocol.py`), the replicates required for 90% power at one-sided \(\alpha = 0.05\) are:

| Test / Criterion | Replicates Needed for 90% Power | Planned Confirmation Replicates |
| --- | --- | --- |
| `H1_absolute` (`> +5.0 bp`) | **1** | 1,000 |
| `H1_relative` (`> +10%`) | **1** | 1,000 |
| `H2_detect_margin` (detect a 5% improvement) | **86** | 1,000 |
| `H2_equivalence_if_equal` (TOST within \(\pm 5\%\) if true diff = 0) | **120** | 1,000 |
| `H2_detect_1pct` (illustrative: detect a 1% improvement) | **2,238** | 1,000 (not targeted; below 5% meaningful size) |

`R = 1,000` replicates provides \(> 99.9\%\) power for `H1`, `H2` superiority at the 5% margin, and `H2` equivalence
within \(\pm 5\%\), while keeping single-run confirmation runtime tractable.

### 3.5 Pre-Seal Audit Compliance (Phase II Code Only; Version 1 Unchanged)

All Phase II blockers identified in `reports/phase2/audit.md` are resolved inside `src/covariancelab/phase2/` while
leaving version 1 source files untouched for reproducibility:

- **M1 (kink-split spread quadrature):** Phase II simulation and real-pair runs price two-asset exchange options
  (\(K = 0\)) exclusively via exact closed-form Margrabe formulas (verified `< 3.3e-14` price / `< 1.9e-13` delta vs
  QuantLib and `mpmath` in the audit). For any nonzero-strike spread option, `src/covariancelab/phase2/pricing.py`
  implements `spread_call_accurate` using kink-split composite 32-node Gauss–Legendre quadrature around every exercise
  root \(z^*\) and its transition layer, verified to `< 1.6e-14` absolute price/delta error against all 720 audit
  `mpmath` spread references and `< 1e-14` across \(\rho \in [0.95, 0.9999]\), unequal volatilities, and 1–91 day
  maturities (`tests/test_phase2_pricing.py`).
- **M2 (per-structure / per-pair-class dispersion):** Reported across structures, regimes, LORO/LOSO, categories,
  individual pairs, and leave-one-pair-out (LOPO) pools in both simulation and real-pair evaluations.
- **M3 (bootstrap CI / \(p\)-value consistency):** All replicate-bootstrap and moving-block-bootstrap CIs and \(p\)-values
  invert the exact same percentile bootstrap distribution (`tests/test_phase2_core.py`, `tests/test_phase2_pairs.py`).
- **m1 (per-replicate Monte Carlo draws):** Phase II scores closed-form Margrabe prices only (no Monte Carlo pricing).
  `phase2/pricing.py` provides `per_replicate_sobol_normals` keyed to `(master_seed, split, cell_key, rep, role)` so any
  future Monte Carlo extension uses independent per-replicate draws paired across estimators within a replicate.
- **m2 (accurate hedging deltas):** Phase II hedges two-asset exchange options exclusively via exact analytical Margrabe
  deltas (zero Levy basket approximation). Any future basket-option extension must use pathwise control-variate MC
  deltas and document any remaining approximation.
- **m3 (order-invariant DCC-GARCH):** `src/covariancelab/phase2/dcc.py` replaces version 1's contiguous-pair composite
  likelihood with an all-pairs composite likelihood summed over all \(N(N-1)/2\) unordered pairs with canonical column
  ordering, verified invariant to column permutation to `< 1e-15` (`tests/test_phase2_core.py`).
- **m6 (line-ending-normalised hashes):** Every SHA-256 digest in `protocol.json` and `protocol_seal.json` normalises
  CRLF (`\r\n`) to LF (`\n`) before hashing (`tests/test_phase2_core.py`).

---

## 4. Part B — Sealed 2020–2026 Real-Pair Confirmation Study

### 4.1 Data Source, Split-Adjustment, and Sealing

- **Universe:** All 5 categories defined in `configs/phase2_pair_universe.yaml` and wired in `configs/phase2_pairs.yaml`
  (`share_classes`, `related_etfs`, `etf_index`, `same_sector`, `dual_listings`), deliberately excluding every ticker
  from version 1 so `2020-01-01` to `2026-11-30` is a fresh out-of-sample window (noting shared macro shocks such as the
  2020 crisis and survivorship bias from Yahoo's lack of delisted tickers).
- **Split adjustment:** Yahoo's `Close` is already split-adjusted; all exported CSVs set `split = 1.0` so splits are
  never double-counted. Documented vendor corrections (`BF-A`, `^RUTTR`, `ASML`, London pence, FX close alignment) were
  fixed strictly from single-ticker checks and pre-2020 data.
- **Sealed boundary:** Open periods (`development`: `2011-07-01` to `2015-12-31`; `validation`: `2016-01-01` to
  `2019-12-31`) read `data/raw/phase2/export/open/` only. The confirmation period (`2020-01-01` to `2026-11-30`, with
  252-day lookback into 2019) reads `data/raw/phase2/export/sealed/` **only once**, after sealing and committing, via
  `phase2 confirm`.

### 4.2 Pre-Specified Screening, Index, and Asynchrony Rules (Frozen on Development Data Only)

1. **Variance-ratio screening rule (`vr21 < 2.0`):** Computed strictly on development-period open returns (`2010-07-01`
   through `2015-12-31`, matching `reports/phase2/pair_data.md`), using the ratio of daily spread variance to per-day
   21-session spread variance,
   \(\text{VR}_{21} = \widehat{\operatorname{Var}}(x_t) / \bigl[\widehat{\operatorname{Var}}(\sum_{j=0}^{20} x_{t-j}) / 21\bigr]\).
   - **Eligible (`vr21 < 2.0`, synchronous, tradable, \(\ge 252\) dev returns):** **26 pairs** total, stratified by
     development-period correlation into **`eligible_high_rho`** (\(\hat\rho_{\text{dev}} \ge 0.90\): **6 pairs** —
     `XLK/VGT`, `XLE/VDE`, `SPY/RSP`, `SPY/QQQ`, `SPY/IWM`, `NWSA/NWS`) and **`eligible_moderate_rho`**
     (\(\hat\rho_{\text{dev}} < 0.90\): **20 pairs** — 18 `same_sector` pairs plus `XLF/KRE` and `HEI/HEI-A`).
     Borderline `VNQ/IYR` (\(\text{VR}_{21} = 2.02\)) and `LEN/LEN-B` (\(\text{VR}_{21} = 2.51\)) fail the `2010-07-01`
     screen and are excluded from eligible pools.
   - **Model does not apply (`vr21 >= 2.0` or untradable):** **24 synchronous pairs** (same-index ETFs such as `SPY/IVV`,
     `IVV/VOO`, `VNQ/IYR`, bond/international ETFs, `BRK-A/BRK-B`, `LEN/LEN-B`, 4 other share classes, 4 Toronto dual
     listings, and 4 canonical `etf_index` pairs). Because mean-reverting tracking/microstructure noise violates Brownian
     scaling, scaling daily variance to 63 days breaks the diffusion pricing model itself for *every* estimator; these
     pairs are reported in a separate table explicitly labelled `"model does not apply"` and excluded from confirmatory
     tests.
   - **Other exclusions:** **8** `descriptive_asynchronous` non-Toronto dual listings, **1** `descriptive_late_start`
     (`Z/ZG`, fewer than 252 dev returns), and **15** `missing_data` pairs (delisted/merged/post-2015 tickers absent from
     the 2010–2015 open window).
2. **Asynchronous cross-time-zone dual listings (descriptive only):** All 8 non-Toronto dual listings (London `BP`,
   `HSBC`, `RIO`; Europe `SAP`, `ASML`, `NVS`; Sydney `BHP`; Tokyo `TM`) have mismatched exchange closing times
   (`close_utc != 21:00`). They are excluded from confirmatory model-based pricing/hedging tests and reported
   descriptively across 1, 5, 10, and 21-day horizons side by side.
3. **Index dividend and tradability handling:** `SPY/^SP500TR` and `IWM/^RUTTR` compare total-return ETF returns against
   total-return indices; `QQQ/^NDX` and `DIA/^DJI` compare price-only ETF returns (`dividend = 0`) against price-only
   indices (redundant price indices `^GSPC` and `^RUT` are excluded from the background matrix). Because indices cannot
   be traded, `etf_index` produces variance-forecast / pricing-error diagnostics only (hedging columns set to `NaN`).

### 4.3 Real-Pair Block-Bootstrap Inference, Dispersion, and Hypotheses

Because contracts start every 21 sessions with 63-session option lives (3 overlapping starts) and 252-session estimation
windows (12 overlapping starts), i.i.d. standard errors are invalid. All real-pair comparisons use moving-block
bootstrap over a shared calendar start-date grid (5,000 draws), resampling all pairs starting on a date jointly, with
**percentile CIs and percentile-inverted \(p\)-values** computed from the exact same bootstrap distribution:

- **Primary block length:** **`block_dates = 12`** (covers overlapping 252-day estimation windows).
- **Sensitivity block lengths reported in every table:** **`block_dates = 6`** (overlapping 63-day option lives) and
  **`block_dates = 15`** (extended buffer for volatility persistence).
- **Per-category, per-pair, and date-concentration reporting (M2, M3):** Every real-pair evaluation reports separate
  category tables (`related_etfs`, `share_classes`, `same_sector`, `etf_index`, `dual_listings`, `model_does_not_apply`),
  per-pair RMSE dispersion (`*_pair_dispersion.csv`), leave-one-pair-out (`LOPO`) pooled ranges, and the share of
  squared error contributed by the 5 highest-SE start dates (`top5_date_share_a`, `top5_date_share_b`).

Pre-registered real-pair confirmatory tests on sealed 2020–2026 **`eligible_high_rho`** (under `block_dates = 12`):

- **`H1_real` (`lw_cc` vs `direct_sample`, ATM pricing RMSE):** Supported if `diff_lo90 > +5.0 bp`, `pct_lo90 > +10%`,
  and the point relative error on `eligible_high_rho` exceeds the point relative error on `eligible_moderate_rho`.
- **`H2_real` (`c3_combo` vs `direct_garch`, ATM pricing RMSE):** Evaluated on `eligible_high_rho` (and reported on
  `eligible_all`) using the same `-5%` / `-0.5 bp` superiority and \(\pm 5\%\) TOST equivalence rules as `H2`.
- **Hedging check:** Daily hedging P&L RMSE for `lw_cc` vs `direct_sample` and `c3_combo` vs `direct_garch` on
  `eligible_high_rho` (and at 5 bps and 10 bps transaction costs).

---

## 5. Decision Rules: Genuine Weakness vs. Simulation-Specific Advantage

After the single confirmation run completes, the overall Phase II verdict is assigned mechanically by the table below:

| Outcome Label | Condition | Interpretation |
| --- | --- | --- |
| **Genuine weakness, remedied by direct estimation** *(expected)* | Simulation `H1` supported **AND** real-pair `H1_real` supported on sealed eligible high-\(\rho\) pairs, **AND** `H2` is equivalent within \(\pm 5\%\) (or below 5% / 0.5 bp, or worse) | Matrix shrinkage genuinely misprices highly correlated options in both simulation and real markets; direct spread estimation fixes the problem, and version 1's apparent derivative-specific gain was largely an advantage over an overly general benchmark. |
| **Genuine weakness, plus targeted gain** | Simulation `H1` supported **AND** real-pair `H1_real` supported, **AND** `H2` is meaningfully better (\(\le -5\%\) and \(\le -0.5\text{ bp}\), 90% CI \(< 0\)) with `H2_real` concordant | Matrix shrinkage fails genuinely, and the targeted estimator `c3_combo` delivers meaningful value beyond direct GARCH estimation. |
| **Simulation-specific advantage** | Simulation `H1` supported (or `H2` meaningfully better in simulation) **BUT** `H1_real` (or `H2_real`) fails to replicate on sealed 2020–2026 eligible high-\(\rho\) pairs under `block_dates = 12` | The effect holds in the synthetic factor/diffusion DGP but does not survive real-market dynamics even after screening out non-diffusive (`vr21 >= 2`) spreads. |
| **Primary not supported** | Simulation `H1` fails (any market structure below +5 bp or +10% relative, or correlation slope \(\le 0\)) | No disproportionate shrinkage error demonstrated. |
| **Unresolved targeted gain** | Simulation `H1` supported **AND** `H2` 90% CI straddles the \(\pm 5\%\) margin without establishing superiority or equivalence | Shrinkage weakness is confirmed; targeted improvement over direct estimation remains unresolved. |

---

## 6. Single-Run Rule, Sealing, and Audit Trail

1. **Sealing:** Running `python -m covariancelab phase2 seal --config configs/phase2_research.yaml` writes
   `results/metadata/phase2_research/protocol_seal.json` containing LF-normalised SHA-256 hashes of `protocol.json`,
   `reports/phase2/protocol.md`, `configs/phase2_research.yaml`, `configs/phase2_pairs.yaml`, and all 9 Phase II
   decision source files (`simulate.py`, `estimators.py`, `run.py`, `analysis.py`, `protocol.py`, `theory.py`,
   `pairs.py`, `pricing.py`, `dcc.py`).
2. **Git commit gate:** `phase2 confirm` refuses to execute unless `protocol.json`, `protocol_seal.json`,
   `reports/phase2/protocol.md`, `configs/phase2_research.yaml`, `configs/phase2_pairs.yaml`, and
   `src/covariancelab/phase2/` are tracked, clean, and committed to git, and all LF-normalised hashes match the seal
   verbatim.
3. **Single-run lock:** `phase2 confirm` appends a UTC timestamp and protocol hash to
   `results/metadata/phase2_research/confirmation_access_log.json`, unlocks stream `103` and `export/sealed/`, runs the
   confirmation sweep once (resumable if interrupted mid-run via per-block checkpoints), and writes
   `hypotheses_confirmation.json`. Once `hypotheses_confirmation.json` exists, any subsequent call to `confirm` is
   blocked permanently.
4. **No post-hoc edits:** Any exploratory analysis performed after opening confirmation data must be labelled
   `EXPLORATORY (POST-CONFIRMATION)` and reported separately from the pre-registered verdict.
