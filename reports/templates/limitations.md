<!-- Generated from reports/templates/limitations.md. -->
# Limitations

Ordered by how much they could change the conclusions.

## Affecting the main conclusion

1. **The average depends on the chosen markets.** The headline gives nine simulated regimes equal weight. The intervals describe simulation noise for that mix, not uncertainty about which markets are realistic. Leaving out one regime moves the gain over Ledoit-Wolf from {{ pct(prim('P1')['pct']) }} to as little as {{ pct(sens('without_regime','high_corr_pairs','lw_cc')['pct']) }}.
2. **Equal weighting of log ratios favours proportional gains.** Same-sector exchange options in the near-duplicate regime show very large proportional gains. Their share of the average is large even though a desk might trade few such contracts.
3. **The advantage over DCC-GARCH is not robust outside the main grid.** In the exploratory window and contract stages the difference ranges from {{ pct(sens('windows','T=126','dcc')['pct']) }} to {{ pct(sens('contracts','H=21,m=0.9','dcc')['pct']) }}. Those stages use only four regimes, two of them dynamic.
4. **The pricing model is assumed to be right.** Returns are mostly Gaussian with deterministic or regime-driven covariance. There is no jump, smile or stochastic-volatility pricing. Only the covariance input is wrong.
5. **A stronger benchmark is missing.** DCC with nonlinear shrinkage was not implemented. DCC here is the standard version, not Aielli's corrected one, and is fitted by composite likelihood on a grid.

## Simulation design

6. **Staged grid, not every combination.** Window length, maturity and moneyness were varied in smaller side experiments, because the full grid is about 14 times larger. Hedging was tested only on the main grid. Interactions between these settings were not studied.
7. **Tuning reached the edge of its grids.** Validation chose an EWMA decay of {{ PROT['selection']['options']['ewma_lambda'] }}, a combined-loss weight of {{ PROT['selection']['options']['combined_alpha'] }} and {{ PROT['selection']['options']['kalman_block'] }}-day Kalman blocks. Each is the end of the range tried, so better values may lie outside it.
8. **In dynamic regimes the reference price uses the volatility path that occurred.** Nobody could forecast that path fully, so part of the measured error cannot be removed by any estimator. This makes percentage differences look smaller.
9. **Regimes were designed by the author.** They include cases expected to favour and to hurt the method. Neither set is calibrated to a market.

## Numerical approximations

10. **Basket deltas and sensitivities are approximate.** They use a moment-matched lognormal, with a bias of roughly 2.5% in the sensitivity check against simulation. All estimators share the approximation. Basket *prices* use Monte Carlo.
11. **Reference prices contain Monte Carlo error** for baskets. It is small next to estimation error; see `results/metadata/profiling.json`.
12. **First-order theory is incomplete.** The estimator minimises a linear approximation of price error. The part it misses is up to {{ round(100 * t('first_order').residual_share.max()) }}% of actual RMSE by payoff.
13. **The Kalman filter treats log chi-square noise as Gaussian.** A 252-day window gives it only 25 ten-day observations, so its parameters are poorly identified.

## Hedging

14. **P&L includes a shared premium.** Costs are not added to the premium, so they appear as a loss common to all estimators. That shrinks percentage differences as costs rise.
15. **Delta hedging only.** No options are used to hedge covariance or volatility risk. Costs are proportional, with no market impact, financing spread or borrow fee.

## Historical study

16. **The stocks were chosen with hindsight.** The list contains large companies that are well known today, which creates selection and survivorship bias. One requested ticker, EA, returned no data and was dropped.
17. **A few dates dominate.** The five worst start dates account for {{ round(100 * INF['price']['top_5_dates_share_of_squared_error']) }}% of squared pricing error and {{ round(100 * INF['hedge']['top_5_dates_share_of_squared_error']) }}% of squared hedging error, mainly in early 2020. Option lives overlap, so {{ HR['dates_by_period']['test'] }} test dates are far fewer independent observations.
18. **Intervals and p-values can disagree here.** Intervals use bootstrap percentiles and p-values use centred draws. With so few influential dates the bootstrap distribution is skewed, and some intervals exclude zero while the p-value is not small. The p-values are the stated test, and such cases should be read as inconclusive.
19. **No observed option prices.** "Pricing error" compares forecast covariance with the covariance realised over the option's life, in option-price units. The hedge premium uses that realised covariance too, so the P&L could not have been traded.
20. **Data terms.** Prices came from one opt-in Yahoo Finance download and are not redistributed. Yahoo restricts automated collection. See [data_sources.md](data_sources.md).

## Evidence and scope

21. **The literature review is targeted, not systematic.** It found no study of this exact estimator. That is not proof of novelty. See [literature_review.md](literature_review.md).
22. **The protocol is self-registered.** It was hashed and timestamped locally, not lodged with an outside registry.
23. **Lecture notes were not available.** Lecture numbers repeat the project brief only.
24. **The NIFTY option file was not used in any result.** It is one snapshot of one index, which cannot identify implied correlations or support a backtest.
25. **Explanatory regressions are weak.** They use {{ int(reg('all','log_eff_directions')['cells']) }} design cells from only {{ int(reg('all','log_eff_directions')['clusters']) }} regimes. They cannot establish causes.

## Changes after the test was opened

The sealed test ran once. Afterwards, two reporting errors were fixed: a table compared oracle estimators with a baseline from a different set of regimes, and a chart title was cut off. Same-scope figures for the oracle comparison and the historical influence check were added. No estimator, protocol item, simulated result or confirmatory number changed.
