<!-- Generated from reports/templates/research_report.md. -->
# Derivative-specific covariance estimation: research report

## Abstract

This study asks when it helps to choose covariance shrinkage using the sensitivities of a specific derivative. The method was compared with standard shrinkage, dynamic models, random matrix theory (RMT) and a Kalman volatility filter in nine simulated markets where the true covariance is known. A protocol fixed the hypothesis, benchmarks and 5% practical threshold in advance.

Derivative-specific shrinkage reduced pricing RMSE by 9.0% against Ledoit-Wolf and 4.5% against DCC-GARCH. The second figure is below the threshold, so the pre-set verdict is **"small"**. The gain was concentrated in markets where the shrinkage target was wrong for the contract. It added almost nothing on average to a factor target, did not carry over to hedging against DCC-GARCH, and was not confirmed on historical returns.

## 1. Question and hypotheses

> Under what conditions does derivative-specific covariance estimation improve pricing accuracy and out-of-sample hedging performance relative to conventional covariance shrinkage and dynamic covariance estimators?

**Primary hypothesis.** The derivative-specific estimator has lower pricing RMSE than *both* Ledoit-Wolf constant-correlation shrinkage and the strongest conventional estimator. Twelve secondary hypotheses cover RMT, Kalman filtering, the combined pipeline, direct estimation and hedging.

Theory limits what to expect. With no restriction on the estimator, the best forecast under squared loss is the conditional mean, whatever the option. Weighting by the option can help only through a restricted family, a finite sample, nonlinear pricing or a wrong model. See [methodology.md](methodology.md). The closest earlier work is described in [literature_review.md](literature_review.md).

## 2. Design

| Item | Choice |
| --- | --- |
| Main grid | 9 regimes x 4 asset counts (10, 25, 50, 100), 252-day window, 3-month at-the-money options |
| Side grids (exploratory) | Windows of 126 and 504 days; 1- and 6-month maturities; moneyness 0.9 and 1.1 |
| Simulations | 60 development, 60 validation and 200 test per cell, from separate seed streams |
| Scored payoffs | Exchange (same and cross sector), spread, equal-weight basket, concentrated basket |
| Measure | Log ratio of RMSE, averaged equally over cells and payoffs |
| Inference | Paired bootstrap (5000 draws); both benchmarks must be beaten; Holm correction for secondary tests |
| Selected on validation data | `ds_combined` as the candidate, `dcc` as the strongest conventional estimator |
| Protocol | Sealed 2026-12-26T22:01:28+00:00, SHA-256 `61f530f0f0705d6f0a8a55c64477cf2340c59e1cc8b2b81dfa6f200afd303d4d` |

The candidate minimises a weighted sum of whole-matrix loss and the option's first-order price loss. All single-intensity methods share the same target, so differences come from the intensity alone.

## 3. Primary result

| Comparison | Change in pricing RMSE | p, any improvement | p, improvement of at least 5% |
| --- | --- | --- | --- |
| vs Ledoit-Wolf | -9.0% (95% CI -9.2% to -8.8%) | < 0.001 | < 0.001 |
| vs DCC-GARCH | -4.5% (95% CI -4.9% to -4.1%) | < 0.001 | 0.994 |

**By regime.**

| Regime | vs Ledoit-Wolf constant correlation | vs DCC-GARCH (composite likelihood) |
| --- | --- | --- |
| Constant correlation | +2.1% (95% CI +1.5% to +2.8%) | -15.4% (95% CI -16.3% to -14.4%) |
| Correlation switching | +0.2% (95% CI +0.1% to +0.3%) | +6.5% (95% CI +4.8% to +8.4%) |
| Factor | -1.1% (95% CI -1.5% to -0.8%) | -2.4% (95% CI -3.1% to -1.8%) |
| High-corr. pairs | -50.7% (95% CI -51.1% to -50.2%) | -6.0% (95% CI -6.6% to -5.3%) |
| Independent | +2.0% (95% CI +1.5% to +2.5%) | -19.3% (95% CI -20.3% to -18.4%) |
| Sector blocks | -18.2% (95% CI -18.9% to -17.5%) | -3.3% (95% CI -4.0% to -2.7%) |
| Shock | +6.1% (95% CI +5.8% to +6.4%) | +10.3% (95% CI +9.3% to +11.5%) |
| Student-t factor | -2.8% (95% CI -3.6% to -2.0%) | -6.6% (95% CI -8.3% to -5.0%) |
| Time-varying factor vol. | -0.4% (95% CI -0.6% to -0.2%) | -0.9% (95% CI -2.1% to +0.4%) |

![Primary comparison by regime](../results/figures/research/primary_by_regime.png)

- **Against Ledoit-Wolf**, the gain comes from near-duplicate pairs and sector blocks. The method is slightly worse where the target is right, and worse in the shock regime.
- **Against DCC-GARCH**, much of the gain comes from regimes with independent assets or one constant correlation. The simple target is right there and DCC adds noise. DCC wins when correlation switches or a shock occurs.
- **Leaving out one regime at a time** never changes the sign. The smallest gains are -1.8% against Ledoit-Wolf and -2.5% against DCC-GARCH.

**By number of assets.**

| N | vs Ledoit-Wolf constant correlation | vs DCC-GARCH (composite likelihood) |
| --- | --- | --- |
| 10 | -4.1% (95% CI -4.6% to -3.7%) | -2.7% (95% CI -3.5% to -1.9%) |
| 25 | -7.7% (95% CI -8.1% to -7.4%) | -4.6% (95% CI -5.5% to -3.7%) |
| 50 | -10.2% (95% CI -10.5% to -9.8%) | -5.5% (95% CI -6.2% to -4.8%) |
| 100 | -13.7% (95% CI -14.1% to -13.4%) | -5.3% (95% CI -5.9% to -4.5%) |

**By payoff.** Worst-of options are an exploratory extension and are not in the average.

| Family | vs Ledoit-Wolf constant correlation | vs DCC-GARCH (composite likelihood) |
| --- | --- | --- |
| Exchange (same sector) | -25.1% (95% CI -25.5% to -24.7%) | -5.8% (95% CI -6.3% to -5.2%) |
| Exchange (cross sector) | -0.4% (95% CI -0.8% to +0.0%) | -7.1% (95% CI -7.6% to -6.5%) |
| Spread | -16.7% (95% CI -17.0% to -16.4%) | -6.8% (95% CI -7.3% to -6.3%) |
| Equal-weight basket | +0.0% (95% CI -0.0% to +0.1%) | +1.2% (95% CI +0.8% to +1.6%) |
| Concentrated basket | +0.4% (95% CI +0.1% to +0.6%) | -3.9% (95% CI -4.5% to -3.2%) |
| Worst-of | -15.2% (95% CI -15.9% to -14.6%) | -15.3% (95% CI -15.8% to -14.8%) |

Equal-weight baskets barely move, because the constant-correlation target keeps the average correlation. Single calls cannot move, because the target keeps the sample variances. They act as a negative control.

**Side grids (exploratory).** The gain over Ledoit-Wolf holds in sign. The gain over DCC-GARCH survives only with the 126-day window. These grids use four regimes, two of them dynamic.

| Windows | vs Ledoit-Wolf constant correlation | vs DCC-GARCH (composite likelihood) |
| --- | --- | --- |
| T=126 | -7.2% (95% CI -7.6% to -6.8%) | -2.5% (95% CI -3.1% to -1.8%) |
| T=504 | -5.5% (95% CI -5.7% to -5.2%) | +0.9% (95% CI +0.0% to +1.8%) |

| Contracts | vs Ledoit-Wolf constant correlation | vs DCC-GARCH (composite likelihood) |
| --- | --- | --- |
| H=21,m=0.9 | -2.2% (95% CI -2.5% to -1.8%) | +2.0% (95% CI +0.2% to +3.8%) |
| H=21,m=1.1 | -2.8% (95% CI -3.2% to -2.5%) | +1.3% (95% CI -0.3% to +3.0%) |
| H=126,m=0.9 | -2.9% (95% CI -3.3% to -2.5%) | -0.5% (95% CI -1.3% to +0.3%) |
| H=126,m=1.1 | -3.1% (95% CI -3.5% to -2.7%) | -0.5% (95% CI -1.3% to +0.3%) |

## 4. All estimators

| Estimator | Group | Pricing RMSE vs Ledoit-Wolf CC |
| --- | --- | --- |
| ORACLE price intensity (static regimes) | ORACLE | -16.3% (95% CI -16.6% to -16.0%) |
| Ablation: RMT + Kalman | ablation | -9.8% (95% CI -10.3% to -9.2%) |
| Ablation: RMT | ablation | -9.1% (95% CI -9.5% to -8.8%) |
| Combined Frobenius + price | derivative | -9.0% (95% CI -9.2% to -8.8%) |
| Book-level sensitivity-weighted | derivative | -8.2% (95% CI -8.4% to -8.0%) |
| Hedge-sensitive (per contract) | derivative | -7.3% (95% CI -7.6% to -7.1%) |
| Ablation: Kalman + Derivative | ablation | -7.3% (95% CI -7.8% to -6.8%) |
| Price-sensitive (per contract) | derivative | -7.1% (95% CI -7.4% to -6.8%) |
| Ablation: Kalman | ablation | -6.8% (95% CI -7.3% to -6.3%) |
| Price-sensitive (block CV) | derivative | -6.6% (95% CI -6.9% to -6.4%) |
| Ablation: Derivative | ablation | -6.5% (95% CI -6.9% to -6.2%) |
| Ablation: RMT + Kalman + Derivative | ablation | -6.5% (95% CI -7.0% to -6.0%) |
| Ablation: None | ablation | -6.2% (95% CI -6.5% to -5.9%) |
| Ablation: RMT + Derivative | ablation | -5.8% (95% CI -6.1% to -5.5%) |
| DCC-GARCH (composite likelihood) | conventional | -4.7% (95% CI -5.1% to -4.3%) |
| Direct GARCH on payoff projection | conventional | -3.7% (95% CI -4.2% to -3.3%) |
| Sample covariance | conventional | -3.2% (95% CI -3.5% to -2.9%) |
| Frobenius shrinkage (jackknife control) | control | -1.0% (95% CI -1.1% to -1.0%) |
| MP factor + cleaned residual | rmt | -0.1% (95% CI -0.6% to +0.4%) |
| ORACLE Frobenius intensity (static regimes) | ORACLE | +1.4% (95% CI +1.2% to +1.5%) |
| RMT eigenvalue clipping | rmt | +4.6% (95% CI +4.3% to +4.9%) |
| Ledoit-Wolf linear (identity) | conventional | +4.6% (95% CI +4.2% to +5.1%) |
| PCA factor (MP count) | rmt | +7.6% (95% CI +7.1% to +8.2%) |
| EWMA | conventional | +8.4% (95% CI +7.6% to +9.2%) |
| PCA factor + Kalman factor variance | dynamic | +9.1% (95% CI +8.5% to +9.8%) |
| PCA factor (Bai-Ng) | conventional | +9.7% (95% CI +9.2% to +10.1%) |
| Ledoit-Wolf 2020 nonlinear | conventional | +10.3% (95% CI +9.9% to +10.8%) |
| PCA factor + EWMA factor variance | dynamic | +11.8% (95% CI +11.0% to +12.5%) |
| Diagonal | conventional | +214.8% (95% CI +212.4% to +218.0%) |

![All estimators](../results/figures/research/all_estimators.png)

- The plain sample covariance also beat Ledoit-Wolf here (-3.2%). Beating Ledoit-Wolf on option pricing is therefore a low bar.
- Nonlinear shrinkage did worse than Ledoit-Wolf (+10.3%). Its whole-matrix (Frobenius) error was also 19.0% higher here. It keeps the sample eigenvectors, so it cannot use the pairwise structure these options depend on.
- In static regimes, the ORACLE intensity gained 16.3% and the feasible method 14.0%. The oracle uses the true covariance and cannot be achieved, but the small gap suggests little is left to gain from a better *intensity* with this target.

Pricing RMSE against Ledoit-Wolf by regime:

| Estimator | Independent | Constant correlation | Sector blocks | Factor | High-corr. pairs | Student-t factor | Time-varying factor vol. | Correlation switching | Shock |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sample covariance | +26% | +20% | -16% | +1% | -48% | +3% | +1% | +1% | +7% |
| EWMA | +52% | +46% | +2% | +21% | -36% | +23% | +2% | -3% | -2% |
| DCC-GARCH (composite likelihood) | +26% | +21% | -15% | +1% | -48% | +4% | +0% | -6% | -4% |
| Direct GARCH on payoff projection | +27% | +22% | -15% | +3% | -47% | +5% | -2% | -3% | -0% |
| Combined Frobenius + price | +2% | +2% | -18% | -1% | -51% | -3% | -0% | +0% | +6% |
| Ablation: RMT | -20% | +10% | -16% | -1% | -48% | +3% | +0% | +1% | +7% |
| Ablation: RMT + Kalman | -20% | +14% | -14% | +1% | -47% | -2% | -3% | -2% | +0% |
| Ablation: RMT + Kalman + Derivative | +1% | +18% | -13% | +3% | -46% | -1% | -2% | -1% | +0% |
| PCA factor + Kalman factor variance | -24% | +24% | +26% | +19% | +55% | +3% | +3% | -1% | -5% |

## 5. When does the intensity change?

| Regime | Payoff | ORACLE price intensity | ORACLE Frobenius intensity | Ledoit-Wolf estimate | Pricing RMSE change |
| --- | --- | --- | --- | --- | --- |
| Constant correlation | Exchange (same sector) | 1.00 | 1.00 | 1.00 | +3% |
| Constant correlation | Exchange (cross sector) | 1.00 | 1.00 | 1.00 | +4% |
| Constant correlation | Equal-weight basket | 1.00 | 1.00 | 1.00 | -0% |
| Factor | Exchange (same sector) | 0.49 | 0.26 | 0.22 | -2% |
| Factor | Exchange (cross sector) | 0.48 | 0.26 | 0.22 | -2% |
| Factor | Equal-weight basket | 0.96 | 0.26 | 0.22 | +0% |
| Sector blocks | Exchange (same sector) | 0.14 | 0.25 | 0.22 | -38% |
| Sector blocks | Exchange (cross sector) | 0.57 | 0.25 | 0.22 | -7% |
| Sector blocks | Equal-weight basket | 1.00 | 0.25 | 0.22 | +0% |
| High-corr. pairs | Exchange (same sector) | 0.00 | 0.33 | 0.30 | -87% |
| High-corr. pairs | Exchange (cross sector) | 0.84 | 0.33 | 0.30 | +2% |
| High-corr. pairs | Equal-weight basket | 1.00 | 0.33 | 0.30 | +0% |

The intensities separate when the target is unusually wrong, or unusually right, for the pair concerned. With near-duplicate stocks the ideal intensity for a same-sector exchange option is 0.0, against about 0.3 from Ledoit-Wolf. In that regime Ledoit-Wolf had an RMSE of 1.47 on these options, against 0.14 for the derivative-specific method. The sample covariance scored 0.14: the benefit there is mostly from *not shrinking*.

A different ideal intensity does not guarantee a gain. For equal-weight baskets the ideal is near one, yet pricing does not change, because the sample and target imply almost the same basket variance.

## 6. What explains the gain? (exploratory)

| Model | Term (per 1 s.d.) | Log-points x 100 | Clustered s.e. | R2 |
| --- | --- | --- | --- | --- |
| concentration only | log_eff_directions | +8.3 | 6.4 | 0.03 |
| error size only | relative_error_sd | -11.1 | 7.7 | 0.05 |
| intensity gap only | abs_intensity_gap | +0.5 | 5.3 | 0.00 |
| all | log_eff_directions | +6.1 | 4.3 | 0.06 |
| all | relative_error_sd | -9.8 | 6.9 | 0.06 |
| all | abs_intensity_gap | -4.8 | 3.9 | 0.06 |

![Explanation](../results/figures/research/explanation.png)

Neither concentration of sensitivities nor size of estimation error explains much. The largest R2 is 0.06, no coefficient is twice its standard error, and there are only 6 regimes to learn from.

Exchange options all have the same concentration, yet their results range from slightly worse to dramatically better. Concentration is therefore not sufficient. The realised gain does line up with the gain of the ORACLE intensity (rank correlation 0.71). That points to the target's error in the option's own direction, which is what the theory predicts.

**First-order accuracy.** For Ledoit-Wolf, the linear approximation tracks actual pricing error, with a sizeable remainder for baskets and same-sector exchange options.

| Payoff | Actual RMSE | First-order RMSE | Residual / actual |
| --- | --- | --- | --- |
| Concentrated basket | 1.851 | 1.361 | 27% |
| Equal-weight basket | 1.948 | 1.399 | 30% |
| Single call | 1.736 | 1.349 | 23% |
| Exchange (cross sector) | 0.823 | 0.769 | 13% |
| Exchange (same sector) | 1.034 | 1.124 | 26% |
| Spread | 0.889 | 0.871 | 16% |

## 7. RMT, Kalman filtering and the full pipeline

Changes are relative to the same estimator with all three components off. All cells use a factor target.

| Components | All regimes | Static | Dynamic |
| --- | --- | --- | --- |
| Derivative | -0.4% (95% CI -0.7% to -0.1%) | -1.2% (95% CI -1.7% to -0.8%) | +1.3% (95% CI +1.2% to +1.5%) |
| Kalman | -0.7% (95% CI -1.1% to -0.2%) | +0.9% (95% CI +0.4% to +1.5%) | -3.8% (95% CI -4.5% to -3.1%) |
| Kalman + Derivative | -1.2% (95% CI -1.7% to -0.7%) | -0.6% (95% CI -1.2% to +0.1%) | -2.5% (95% CI -3.2% to -1.8%) |
| RMT | -3.2% (95% CI -3.4% to -2.9%) | -5.2% (95% CI -5.6% to -4.9%) | +1.1% (95% CI +1.0% to +1.2%) |
| RMT + Derivative | +0.4% (95% CI +0.2% to +0.7%) | -0.1% (95% CI -0.5% to +0.3%) | +1.6% (95% CI +1.4% to +1.7%) |
| RMT + Kalman | -3.8% (95% CI -4.3% to -3.3%) | -4.2% (95% CI -4.8% to -3.6%) | -3.0% (95% CI -3.7% to -2.3%) |
| RMT + Kalman + Derivative | -0.4% (95% CI -0.9% to +0.1%) | +0.7% (95% CI +0.0% to +1.4%) | -2.6% (95% CI -3.3% to -1.9%) |

![Ablation](../results/figures/research/ablation.png)

- **RMT** helps when used to choose the number of factors in the target. Most of the gain is in the near-duplicate regime, where it keeps extra factors: pricing error against Ledoit-Wolf goes from -27% to -48%. In dynamic regimes it is slightly harmful. As simple eigenvalue clipping it was worse than Ledoit-Wolf (+4.6%).
- **Kalman filtering** helps in dynamic regimes and costs a little in static ones.
- **Derivative weighting** has a near-zero average effect on a factor target because large effects cancel. It helps with near-duplicates (-27% to -49%) and hurts with independent assets (-23% to +0%), where the target is right and a noisy contract-level intensity throws that away. Combined with RMT it only hurts, because RMT has already fixed the near-duplicate case.
- **RMT + Kalman** had the lowest average pricing error of any deployable estimator. It was not the pre-specified candidate, so this is a hypothesis for a new test.

## 8. Secondary hypotheses

|  | Claim | Metric | Change in RMSE | Holm p | Outcome |
| --- | --- | --- | --- | --- | --- |
| S1 | RMT alone improves pricing | pricing | -3.2% (95% CI -3.4% to -2.9%) | 0.002 | improves (small) |
| S2 | Kalman alone improves pricing | pricing | -0.7% (95% CI -1.1% to -0.2%) | 0.011 | improves (small) |
| S3 | Derivative weighting alone improves pricing (factor target) | pricing | -0.4% (95% CI -0.7% to -0.1%) | 0.029 | improves (small) |
| S4 | Full pipeline beats best single component | pricing | +2.9% (95% CI +2.4% to +3.4%) | 1.000 | worse (within margin) |
| S5 | Full pipeline beats strongest conventional | pricing | -1.9% (95% CI -2.4% to -1.5%) | 0.002 | improves (small) |
| S6 | Kalman factor model beats EWMA in dynamic regimes | pricing | +0.1% (95% CI -0.7% to +1.0%) | 1.000 | equivalent within margin |
| S7 | Kalman factor model beats DCC-GARCH in dynamic regimes | pricing | +2.1% (95% CI +1.4% to +2.9%) | 1.000 | worse (within margin) |
| S8 | Hedge-sensitive beats price-sensitive intensity | pricing | -0.2% (95% CI -0.4% to -0.1%) | 0.002 | improves (small) |
| S9 | Direct GARCH beats DCC-GARCH in dynamic regimes | pricing | +1.5% (95% CI +1.1% to +2.1%) | 1.000 | worse (within margin) |
| S10 | Derivative-specific lowers hedging RMSE vs Ledoit-Wolf | hedging | -1.9% (95% CI -2.2% to -1.6%) | 0.002 | improves (small) |
| S11 | Derivative-specific lowers hedging RMSE vs strongest conventional | hedging | +1.5% (95% CI +1.0% to +1.9%) | 1.000 | worse (within margin) |
| S12 | Full pipeline lowers hedging RMSE vs strongest conventional | hedging | -0.0% (95% CI -0.4% to +0.4%) | 1.000 | equivalent within margin |

"Within margin" means the difference is demonstrably smaller than 5%.

## 9. Hedging

| Estimator | Hedging RMSE vs Ledoit-Wolf CC |
| --- | --- |
| ORACLE true covariance | -12.7% (95% CI -13.4% to -12.2%) |
| Ablation: RMT + Kalman + Derivative | -3.3% (95% CI -3.7% to -2.9%) |
| DCC-GARCH (composite likelihood) | -3.3% (95% CI -3.8% to -2.8%) |
| Direct GARCH on payoff projection | -3.2% (95% CI -3.7% to -2.9%) |
| EWMA | -3.0% (95% CI -3.4% to -2.6%) |
| Combined Frobenius + price | -1.9% (95% CI -2.2% to -1.6%) |
| Sample covariance | -1.6% (95% CI -2.0% to -1.4%) |
| Ledoit-Wolf 2020 nonlinear | -1.0% (95% CI -1.4% to -0.7%) |
| PCA factor + Kalman factor variance | +0.3% (95% CI +0.0% to +0.7%) |
| PCA factor (Bai-Ng) | +2.1% (95% CI +1.8% to +2.3%) |

Even the ORACLE covariance improves hedging RMSE by only 12.7%, because daily rebalancing leaves error that no covariance estimate can remove.

![Pricing and hedging](../results/figures/research/pricing_vs_hedging.png)

Pricing and hedging rankings are related (rank correlation 0.73 across 10 estimators) but not interchangeable. EWMA priced badly (+8.4%) and hedged well (-3.0%). The derivative-specific method did the opposite relative to DCC-GARCH.

**Transaction costs.** Derivative-specific shrinkage against Ledoit-Wolf:

| Cost (bps) | Daily rebalancing | Every 5 days |
| --- | --- | --- |
| 0 | -1.9% (95% CI -2.2% to -1.6%) | -0.6% (95% CI -0.8% to -0.5%) |
| 5 | -0.5% (95% CI -0.8% to -0.3%) | -0.4% (95% CI -0.6% to -0.2%) |
| 10 | +0.5% (95% CI +0.3% to +0.7%) | -0.2% (95% CI -0.4% to -0.0%) |
| 25 | +1.1% (95% CI +1.0% to +1.2%) | +0.3% (95% CI +0.2% to +0.4%) |

With daily rebalancing the advantage is gone by 10 basis points. With rebalancing every five days it was small to begin with.

## 10. Historical case study

49 large US stocks, 2009-06-02 to 2026-11-30, 80 test start dates from 2020. Contracts are synthetic. "Forecast" compares the covariance forecast with the covariance later realised, in option-price units. The candidate `ds_price_cv` and benchmark `ewma` were chosen on 2016-2019 data.

| Outcome | Cost (bps) | Comparison | Change in RMSE | Holm p |
| --- | --- | --- | --- | --- |
| Forecast (price units) | 0 | Price-sensitive (block CV) vs Ledoit-Wolf constant correlation | -3.9% (95% CI -7.8% to -0.8%) | 0.883 |
| Forecast (price units) | 0 | Price-sensitive (block CV) vs EWMA | +2.6% (95% CI -6.3% to +22.9%) | 1.000 |
| Forecast (price units) | 0 | Ablation: RMT + Kalman + Derivative vs EWMA | -2.7% (95% CI -13.8% to +7.1%) | 1.000 |
| Forecast (price units) | 0 | Ablation: RMT + Kalman + Derivative vs Ledoit-Wolf constant correlation | -8.8% (95% CI -21.7% to -1.5%) | 1.000 |
| Forecast (price units) | 0 | Ablation: Kalman vs Ablation: None | -4.8% (95% CI -14.3% to -0.7%) | 1.000 |
| Forecast (price units) | 0 | Ablation: RMT vs Ablation: None | -0.1% (95% CI -0.7% to +0.3%) | 1.000 |
| Forecast (price units) | 0 | Ablation: Derivative vs Ablation: None | -0.4% (95% CI -1.4% to +0.3%) | 1.000 |
| Forecast (price units) | 0 | PCA factor + Kalman factor variance vs EWMA | +0.8% (95% CI -9.1% to +14.7%) | 1.000 |
| Forecast (price units) | 0 | PCA factor + Kalman factor variance vs DCC-GARCH (composite likelihood) | -1.6% (95% CI -6.2% to +4.6%) | 1.000 |
| Forecast (price units) | 0 | Sample covariance vs Ledoit-Wolf constant correlation | -3.6% (95% CI -7.4% to -0.7%) | 0.920 |
| Hedging P&L | 0 | Price-sensitive (block CV) vs Ledoit-Wolf constant correlation | +0.1% (95% CI -3.7% to +1.5%) | 1.000 |
| Hedging P&L | 0 | Price-sensitive (block CV) vs EWMA | +2.1% (95% CI -2.1% to +12.8%) | 1.000 |
| Hedging P&L | 0 | Ablation: RMT + Kalman + Derivative vs EWMA | +4.0% (95% CI -5.2% to +5.9%) | 1.000 |
| Hedging P&L | 0 | Ablation: RMT + Kalman + Derivative vs Ledoit-Wolf constant correlation | +1.9% (95% CI -13.9% to +6.1%) | 1.000 |
| Hedging P&L | 0 | Ablation: Kalman vs Ablation: None | +2.6% (95% CI -9.6% to +5.2%) | 1.000 |
| Hedging P&L | 0 | Ablation: RMT vs Ablation: None | +0.4% (95% CI -0.2% to +0.6%) | 1.000 |
| Hedging P&L | 0 | Ablation: Derivative vs Ablation: None | +0.3% (95% CI -0.3% to +0.6%) | 1.000 |
| Hedging P&L | 0 | PCA factor + Kalman factor variance vs EWMA | +4.3% (95% CI -3.0% to +6.8%) | 1.000 |
| Hedging P&L | 0 | PCA factor + Kalman factor variance vs DCC-GARCH (composite likelihood) | +10.5% (95% CI -0.5% to +12.9%) | 1.000 |
| Hedging P&L | 0 | Sample covariance vs Ledoit-Wolf constant correlation | -0.3% (95% CI -3.9% to +1.2%) | 1.000 |
| Hedging P&L | 5 | Price-sensitive (block CV) vs Ledoit-Wolf constant correlation | +0.9% (95% CI -2.1% to +2.2%) | 1.000 |
| Hedging P&L | 5 | Price-sensitive (block CV) vs EWMA | +2.2% (95% CI -1.7% to +10.3%) | 1.000 |
| Hedging P&L | 10 | Price-sensitive (block CV) vs Ledoit-Wolf constant correlation | +1.7% (95% CI -0.3% to +2.7%) | 1.000 |
| Hedging P&L | 10 | Price-sensitive (block CV) vs EWMA | +2.1% (95% CI -1.4% to +6.9%) | 1.000 |

**No comparison is significant after Holm correction**, so the historical study neither confirms nor refutes the simulation result.

The evidence is fragile. Five start dates produce 44% of the squared pricing error. In an exploratory check, dropping starts from January to June 2020 moved the full pipeline's hedging result against Ledoit-Wolf from +1.9% to -10.6%. Without those dates the candidate also hedged worse than EWMA (+8.2%).

## 11. Answers to the research questions

| | Question | Answer | Status |
| --- | --- | --- | --- |
| 1 | When does weighting materially change the optimal intensity? | When the target is unusually wrong or right for the option's assets: near-duplicates, sector pairs, broad baskets. Not when the target is right everywhere | Supported in simulation (ORACLE intensities) |
| 2 | Which payoffs benefit most? | Same-sector exchange options (-25.1% vs Ledoit-Wolf), then spreads (-16.7%). Baskets do not benefit | Supported |
| 3 | Does sensitivity concentration explain the improvement? | Not by itself. Equally concentrated options had very different results | Not sufficient; exploratory |
| 4 | Does the distribution of errors matter more than concentration? | Error size explains slightly more, but both explain very little | **Not resolved** |
| 5 | Does RMT improve derivative-relevant estimates? | Yes on average as a factor-count rule (-3.2%, below the 5% threshold), mostly with near-duplicates. No as eigenvalue clipping | Small |
| 6 | Does Kalman improve on EWMA and DCC-GARCH? | No. In dynamic regimes it was equivalent to EWMA (+0.1%) and slightly worse than DCC-GARCH (+2.1%) | Not supported |
| 7 | Does the full pipeline beat its strongest component? | No. It was 2.9% worse than RMT alone | Rejected |
| 8 | Does better pricing become better hedging? | Only partly. -1.9% vs Ledoit-Wolf, but +1.5% (worse) vs DCC-GARCH | Not supported vs strongest benchmark |
| 9 | Do transaction costs eliminate the improvement? | Yes with daily rebalancing: -0.5% at 5 bps and +0.5% at 10 bps | Supported |
| 10 | When is direct variance estimation preferable? | Never clearly more accurate here: +1.5% vs DCC-GARCH in dynamic regimes, inside the margin. Its case is simplicity for a single option | Partly resolved |
| 11 | When should the proposed estimator not be used? | During shocks or correlation switches, when the target is already good, for broad baskets, or when many options need one consistent matrix | Supported in simulation |

## 12. Conclusion

Derivative-specific shrinkage works mainly as **protection against a bad target**. It recognises when shrinking would damage the one quantity an option depends on. If the target already suits the market, or volatility is moving, the effort is better spent on the target or the dynamics.

The most useful next steps are a fresh sealed test of RMT + Kalman, a DCC benchmark with nonlinear shrinkage, and a historical study using data that include delisted companies.

Read this together with [limitations.md](limitations.md).
