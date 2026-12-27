<!-- Generated from reports/templates/research_report.md. -->
# Derivative-specific covariance estimation: research report

## Abstract

This study asks when it helps to choose covariance shrinkage using the sensitivities of a specific derivative. The method was compared with standard shrinkage, dynamic models, random matrix theory (RMT) and a Kalman volatility filter in nine simulated markets where the true covariance is known. A protocol fixed the hypothesis, benchmarks and 5% practical threshold in advance.

Derivative-specific shrinkage reduced pricing RMSE by {{ pct(-prim('P1')['pct'])[1:] }} against Ledoit-Wolf and {{ pct(-prim('P2')['pct'])[1:] }} against DCC-GARCH. The second figure is below the threshold, so the pre-set verdict is **"{{ A['primary_verdict'] }}"**. The gain was concentrated in markets where the shrinkage target was wrong for the contract. It added almost nothing on average to a factor target, did not carry over to hedging against DCC-GARCH, and was not confirmed on historical returns.

## 1. Question and hypotheses

> Under what conditions does derivative-specific covariance estimation improve pricing accuracy and out-of-sample hedging performance relative to conventional covariance shrinkage and dynamic covariance estimators?

**Primary hypothesis.** The derivative-specific estimator has lower pricing RMSE than *both* Ledoit-Wolf constant-correlation shrinkage and the strongest conventional estimator. Twelve secondary hypotheses cover RMT, Kalman filtering, the combined pipeline, direct estimation and hedging.

Theory limits what to expect. With no restriction on the estimator, the best forecast under squared loss is the conditional mean, whatever the option. Weighting by the option can help only through a restricted family, a finite sample, nonlinear pricing or a wrong model. See [methodology.md](methodology.md). The closest earlier work is described in [literature_review.md](literature_review.md).

## 2. Design

| Item | Choice |
| --- | --- |
| Main grid | 9 regimes x 4 asset counts (10, 25, 50, 100), 252-day window, 3-month at-the-money options |
| Side grids (exploratory) | Windows of 126 and 504 days; 1- and 6-month maturities; moneyness 0.9 and 1.1 |
| Simulations | {{ PROT['replications']['train'] }} development, {{ PROT['replications']['validation'] }} validation and {{ PROT['replications']['test'] }} test per cell, from separate seed streams |
| Scored payoffs | Exchange (same and cross sector), spread, equal-weight basket, concentrated basket |
| Measure | Log ratio of RMSE, averaged equally over cells and payoffs |
| Inference | Paired bootstrap ({{ PROT['bootstrap_draws'] }} draws); both benchmarks must be beaten; Holm correction for secondary tests |
| Selected on validation data | `{{ A['derivative_specific'] }}` as the candidate, `{{ A['strongest_conventional'] }}` as the strongest conventional estimator |
| Protocol | Sealed {{ SEAL['sealed_utc'] }}, SHA-256 `{{ SEAL['sha256'] }}` |

The candidate minimises a weighted sum of whole-matrix loss and the option's first-order price loss. All single-intensity methods share the same target, so differences come from the intensity alone.

## 3. Primary result

| Comparison | Change in pricing RMSE | p, any improvement | p, improvement of at least 5% |
| --- | --- | --- | --- |
| vs Ledoit-Wolf | {{ ci(prim('P1')) }} | {{ pv(prim('P1')['p_improve']) }} | {{ pv(prim('P1')['p_practical']) }} |
| vs DCC-GARCH | {{ ci(prim('P2')) }} | {{ pv(prim('P2')['p_improve']) }} | {{ pv(prim('P2')['p_practical']) }} |

**By regime.**

{{ regime_table() }}

![Primary comparison by regime](../results/figures/research/primary_by_regime.png)

- **Against Ledoit-Wolf**, the gain comes from near-duplicate pairs and sector blocks. The method is slightly worse where the target is right, and worse in the shock regime.
- **Against DCC-GARCH**, much of the gain comes from regimes with independent assets or one constant correlation. The simple target is right there and DCC adds noise. DCC wins when correlation switches or a shock occurs.
- **Leaving out one regime at a time** never changes the sign. The smallest gains are {{ pct(sens('without_regime','high_corr_pairs','lw_cc')['pct']) }} against Ledoit-Wolf and {{ pct(sens('without_regime','independent','dcc')['pct']) }} against DCC-GARCH.

**By number of assets.**

{{ cut_table('n') }}

**By payoff.** Worst-of options are an exploratory extension and are not in the average.

{{ family_table() }}

Equal-weight baskets barely move, because the constant-correlation target keeps the average correlation. Single calls cannot move, because the target keeps the sample variances. They act as a negative control.

**Side grids (exploratory).** The gain over Ledoit-Wolf holds in sign. The gain over DCC-GARCH survives only with the 126-day window. These grids use four regimes, two of them dynamic.

{{ cut_table('windows') }}

{{ cut_table('contracts') }}

## 4. All estimators

{{ estimator_table() }}

![All estimators](../results/figures/research/all_estimators.png)

- The plain sample covariance also beat Ledoit-Wolf here ({{ pct(est('sample')['pct']) }}). Beating Ledoit-Wolf on option pricing is therefore a low bar.
- Nonlinear shrinkage did worse than Ledoit-Wolf ({{ pct(est('nls')['pct']) }}). Its whole-matrix (Frobenius) error was also {{ pct(frob('nls'))[1:] }} higher here. It keeps the sample eigenvectors, so it cannot use the pairwise structure these options depend on.
- In static regimes, the ORACLE intensity gained {{ pct(-est('oracle_lambda_price', scope='static')['pct'])[1:] }} and the feasible method {{ pct(-est('ds_combined', scope='static')['pct'])[1:] }}. The oracle uses the true covariance and cannot be achieved, but the small gap suggests little is left to gain from a better *intensity* with this target.

Pricing RMSE against Ledoit-Wolf by regime:

{{ regime_matrix(['sample','ewma','dcc','direct_garch','ds_combined','abl_100','abl_110','abl_111','kalman_factor']) }}

## 5. When does the intensity change?

{{ intensity_table() }}

The intensities separate when the target is unusually wrong, or unusually right, for the pair concerned. With near-duplicate stocks the ideal intensity for a same-sector exchange option is {{ round(cells('high_corr_pairs','exchange_within','lambda_price_oracle'), 2) }}, against about {{ round(cells('high_corr_pairs','exchange_within','lw_lambda'), 2) }} from Ledoit-Wolf. In that regime Ledoit-Wolf had an RMSE of {{ round(rmse('high_corr_pairs','exchange_within','lw_cc'), 2) }} on these options, against {{ round(rmse('high_corr_pairs','exchange_within','ds_combined'), 2) }} for the derivative-specific method. The sample covariance scored {{ round(rmse('high_corr_pairs','exchange_within','sample'), 2) }}: the benefit there is mostly from *not shrinking*.

A different ideal intensity does not guarantee a gain. For equal-weight baskets the ideal is near one, yet pricing does not change, because the sample and target imply almost the same basket variance.

## 6. What explains the gain? (exploratory)

{{ regression_table() }}

![Explanation](../results/figures/research/explanation.png)

Neither concentration of sensitivities nor size of estimation error explains much. The largest R2 is {{ round(t('explanation_regressions').r2.max(), 2) }}, no coefficient is twice its standard error, and there are only {{ int(reg('all','log_eff_directions')['clusters']) }} regimes to learn from.

Exchange options all have the same concentration, yet their results range from slightly worse to dramatically better. Concentration is therefore not sufficient. The realised gain does line up with the gain of the ORACLE intensity (rank correlation {{ round(rank_corr('gain_pct','oracle_gain_pct'), 2) }}). That points to the target's error in the option's own direction, which is what the theory predicts.

**First-order accuracy.** For Ledoit-Wolf, the linear approximation tracks actual pricing error, with a sizeable remainder for baskets and same-sector exchange options.

{{ first_order_table() }}

## 7. RMT, Kalman filtering and the full pipeline

Changes are relative to the same estimator with all three components off. All cells use a factor target.

{{ ablation_table() }}

![Ablation](../results/figures/research/ablation.png)

- **RMT** helps when used to choose the number of factors in the target. Most of the gain is in the near-duplicate regime, where it keeps extra factors: pricing error against Ledoit-Wolf goes from {{ pct(rg('abl_000','high_corr_pairs'), 0) }} to {{ pct(rg('abl_100','high_corr_pairs'), 0) }}. In dynamic regimes it is slightly harmful. As simple eigenvalue clipping it was worse than Ledoit-Wolf ({{ pct(est('rmt_clip')['pct']) }}).
- **Kalman filtering** helps in dynamic regimes and costs a little in static ones.
- **Derivative weighting** has a near-zero average effect on a factor target because large effects cancel. It helps with near-duplicates ({{ pct(rg('abl_000','high_corr_pairs'), 0) }} to {{ pct(rg('abl_001','high_corr_pairs'), 0) }}) and hurts with independent assets ({{ pct(rg('abl_000','independent'), 0) }} to {{ pct(rg('abl_001','independent'), 0) }}), where the target is right and a noisy contract-level intensity throws that away. Combined with RMT it only hurts, because RMT has already fixed the near-duplicate case.
- **RMT + Kalman** had the lowest average pricing error of any deployable estimator. It was not the pre-specified candidate, so this is a hypothesis for a new test.

## 8. Secondary hypotheses

{{ secondary_table() }}

"Within margin" means the difference is demonstrably smaller than 5%.

## 9. Hedging

{{ hedge_table() }}

Even the ORACLE covariance improves hedging RMSE by only {{ pct(-hedge('oracle_cov')['pct'])[1:] }}, because daily rebalancing leaves error that no covariance estimate can remove.

![Pricing and hedging](../results/figures/research/pricing_vs_hedging.png)

Pricing and hedging rankings are related (rank correlation {{ round(A['pricing_hedging_rank_correlation'], 2) }} across {{ len(t('pricing_vs_hedging')) }} estimators) but not interchangeable. EWMA priced badly ({{ pct(est('ewma')['pct']) }}) and hedged well ({{ pct(hedge('ewma')['pct']) }}). The derivative-specific method did the opposite relative to DCC-GARCH.

**Transaction costs.** Derivative-specific shrinkage against Ledoit-Wolf:

{{ cost_table('ds_combined') }}

With daily rebalancing the advantage is gone by 10 basis points. With rebalancing every five days it was small to begin with.

## 10. Historical case study

{{ HR['returns']['assets'] }} large US stocks, {{ HR['returns']['first'] }} to {{ HR['returns']['last'] }}, {{ HR['dates_by_period']['test'] }} test start dates from 2020. Contracts are synthetic. "Forecast" compares the covariance forecast with the covariance later realised, in option-price units. The candidate `{{ HP['derivative_specific'] }}` and benchmark `{{ HP['strongest_conventional'] }}` were chosen on 2016-2019 data.

{{ hist_table() }}

**No comparison is significant after Holm correction**, so the historical study neither confirms nor refutes the simulation result.

The evidence is fragile. Five start dates produce {{ round(100 * INF['price']['top_5_dates_share_of_squared_error']) }}% of the squared pricing error. In an exploratory check, dropping starts from January to June 2020 moved the full pipeline's hedging result against Ledoit-Wolf from {{ pct(infl('hedge','abl_111','lw_cc','all test dates')['pct']) }} to {{ pct(infl('hedge','abl_111','lw_cc','without starts Jan-Jun 2020')['pct']) }}. Without those dates the candidate also hedged worse than EWMA ({{ pct(infl('hedge','ds_price_cv','ewma','without starts Jan-Jun 2020')['pct']) }}).

## 11. Answers to the research questions

| | Question | Answer | Status |
| --- | --- | --- | --- |
| 1 | When does weighting materially change the optimal intensity? | When the target is unusually wrong or right for the option's assets: near-duplicates, sector pairs, broad baskets. Not when the target is right everywhere | Supported in simulation (ORACLE intensities) |
| 2 | Which payoffs benefit most? | Same-sector exchange options ({{ pct(sens('family','exchange_within','lw_cc')['pct']) }} vs Ledoit-Wolf), then spreads ({{ pct(sens('family','spread','lw_cc')['pct']) }}). Baskets do not benefit | Supported |
| 3 | Does sensitivity concentration explain the improvement? | Not by itself. Equally concentrated options had very different results | Not sufficient; exploratory |
| 4 | Does the distribution of errors matter more than concentration? | Error size explains slightly more, but both explain very little | **Not resolved** |
| 5 | Does RMT improve derivative-relevant estimates? | Yes on average as a factor-count rule ({{ pct(sec('S1')['pct']) }}, below the 5% threshold), mostly with near-duplicates. No as eigenvalue clipping | Small |
| 6 | Does Kalman improve on EWMA and DCC-GARCH? | No. In dynamic regimes it was equivalent to EWMA ({{ pct(sec('S6')['pct']) }}) and slightly worse than DCC-GARCH ({{ pct(sec('S7')['pct']) }}) | Not supported |
| 7 | Does the full pipeline beat its strongest component? | No. It was {{ pct(sec('S4')['pct'])[1:] }} worse than RMT alone | Rejected |
| 8 | Does better pricing become better hedging? | Only partly. {{ pct(sec('S10')['pct']) }} vs Ledoit-Wolf, but {{ pct(sec('S11')['pct']) }} (worse) vs DCC-GARCH | Not supported vs strongest benchmark |
| 9 | Do transaction costs eliminate the improvement? | Yes with daily rebalancing: {{ pct(hedge('ds_combined', bps=5.0)['pct']) }} at 5 bps and {{ pct(hedge('ds_combined', bps=10.0)['pct']) }} at 10 bps | Supported |
| 10 | When is direct variance estimation preferable? | Never clearly more accurate here: {{ pct(sec('S9')['pct']) }} vs DCC-GARCH in dynamic regimes, inside the margin. Its case is simplicity for a single option | Partly resolved |
| 11 | When should the proposed estimator not be used? | During shocks or correlation switches, when the target is already good, for broad baskets, or when many options need one consistent matrix | Supported in simulation |

## 12. Conclusion

Derivative-specific shrinkage works mainly as **protection against a bad target**. It recognises when shrinking would damage the one quantity an option depends on. If the target already suits the market, or volatility is moving, the effort is better spent on the target or the dynamics.

The most useful next steps are a fresh sealed test of RMT + Kalman, a DCC benchmark with nonlinear shrinkage, and a historical study using data that include delisted companies.

Read this together with [limitations.md](limitations.md).
