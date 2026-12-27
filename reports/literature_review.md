# Targeted literature review

Searches run on 26 December 2026. This is a targeted review, not a systematic one.

## Conclusion on originality

The main ingredients of this project already exist:

- Covariance estimators have been tuned to an economic decision instead of Frobenius loss.
- Shrinkage intensity has been learned from portfolio risk.
- Covariance forecasts have been judged by multi-asset option pricing and hedged trading results.
- Option-model parameters have been chosen by minimising hedging error.
- Correlation estimation error has been carried through to basket-option prices and hedges.

The search did not find a study that chooses covariance **shrinkage intensity** using the
**price or hedge sensitivities of a specific multi-asset derivative**, then tests it out of sample
against standard shrinkage, dynamic models and direct variance estimation. That is a gap in this
search, not proof that no such study exists.

A fair description is: *a controlled, reproducible comparison that applies known ideas from
decision-focused estimation to multi-asset option pricing and hedging.* The project should not be
called the first, a new class of estimator, or a new theory.

## Closest prior work

| Work | What it already does | What it leaves for this project |
| --- | --- | --- |
| Gibson and Boyer (1998) [1] | Scores covariance forecasts by the profits from trading and delta-hedging simulated options on two assets. The option package can be chosen to stress correlation, volatility or both | Uses options to **evaluate** forecasts, not to choose an estimator. Two assets |
| Byström (2002) [2] | Uses simulated currency rainbow options to compare covariance forecasts | Also evaluation, not estimation |
| Rombouts, Stentoft and Violante (2014) [3] | Measures the value of richer multivariate models for pricing Dow Jones index options | Compares models; the search did not show payoff-weighted shrinkage |
| Fengler and Schwendner (2004) [4] | Bootstraps correlation estimates to measure parameter risk in multi-asset option quotes | Measures the error rather than changing the estimator to reduce it |
| Wong (2011) [5] | Studies how correlation errors affect basket-option risk, including after delta hedging | Same |
| Wong (2009, dissertation, chapter 5) [6] | Compares Ledoit-Wolf shrinkage with RiskMetrics in simulations with known correlations. Shrinkage does better with constant correlations and windows of at least 50 observations. Its statistical accuracy falls sharply when correlations vary, although Value-at-Risk violations are little affected | A direct precedent for the regime design here, and a warning that statistical and economic rankings can differ. Judged by estimation error and Value at Risk, not option hedging |
| Neuberg and Glasserman (2018) [7] | Designs covariance loss functions for market risk management and tests them on credit default swap portfolios | Targets accuracy across many portfolios, not one payoff |
| Ledoit and Wolf (2017) [8] | Derives nonlinear shrinkage for a portfolio-selection loss | The decision is portfolio choice |
| De Nard and Kostovic (2026) [9] | Learns a state-dependent shrinkage intensity aimed at portfolio risk | Closest to the tuning method here; the decision is portfolio choice |
| Kim, Tae and Lee (2025) [10] | Trains a covariance predictor on the regret of the minimum-variance portfolio | Same |
| Wang and Wang (2026, preprint) [11] | Blends structured and learned covariance using a portfolio Sharpe-ratio loss | Same |
| Yang, Zhao and Chai (2026, preprint) [61] | Learns a nonlinear eigenvalue-shrinkage function using portfolio risk as the loss | Same |
| Zhang and Fabozzi (2016) [12]; Chen (2020, dissertation) [13] | Choose option-model parameters by minimising hedging error | Single-underlying models, not covariance matrices |
| Park, Moon and Kim (2025) [14] | Trains hedges for equity-linked securities under covariance uncertainty | Learns a robust hedge directly instead of estimating covariance |

Geske, Roll and Zhang also circulated a draft applying James-Stein and Ledoit-Wolf shrinkage to
variances used in single-stock option pricing ([2008 draft](https://www.anderson.ucla.edu/documents/areas/fac/finance/Geske_Roll_Zhang_Alt_Var_052008.pdf)).
The draft asks not to be quoted without permission. It still means that "shrinkage for option
pricing" cannot be claimed as new.

## What is established, by topic

### Ledoit-Wolf shrinkage

Shrinking the sample covariance toward a structured target reduces expected Frobenius loss when
the intensity is chosen well. Targets include a single-factor model [15], scaled identity [16] and
constant correlation [17]. Nonlinear shrinkage adjusts each eigenvalue separately [18], and an
analytical version is available [19]. The best intensity depends on the loss and the target.

**Here:** the fixed-target price-weighted intensity is the same bias-variance calculation with a
different quadratic loss. It is a useful derivation, not a new result.

### Random matrix cleaning

The Marchenko-Pastur law describes sample eigenvalues when there is no true structure [20]. Much of
the spectrum of empirical stock correlations resembles this noise band, with some large eigenvalues
outside it [21, 22]. Cleaning methods beyond simple clipping are reviewed by Bun, Bouchaud and
Potters [23]. Bai and Ng give a standard alternative for choosing the number of factors [24], and
POET combines factors with a thresholded residual matrix [25].

**Here:** test whether cleaning helps the specific directions an option depends on. Eigenvalues
inside the band can still carry information.

### DCC-GARCH

DCC separates univariate volatilities from a correlation recursion [26]. Aielli shows a problem with
the usual correlation-targeting step and proposes a correction [27]. Engle, Ledoit and Wolf combine
DCC with nonlinear shrinkage for large asset sets [28]. Engle and Colacito assess correlation
forecasts by their value in asset allocation [29].

**Here:** state whether standard DCC or Aielli's version is used. DCC with nonlinear shrinkage is a
stronger benchmark than plain DCC at 50 to 100 assets; report its absence if it is not implemented.

### Kalman filtering and stochastic volatility

The Kalman filter is optimal for linear-Gaussian state-space models [30]. Log squared returns can be
written as a noisy linear observation of log variance, which permits Kalman-based estimation, but
the noise is not Gaussian [31]. Kim, Shephard and Chib treat that noise with a normal mixture [32].

**Here:** the filter is an approximation, and forecasts of variance need a correction when converted
back from logs. This application is established. A simple benchmark matters: Hansen and Lunde found
that GARCH(1,1) was hard to beat for exchange rates, though not for IBM stock returns [33].

### Loss functions and decision-focused estimation

Granger set out forecasting under general cost functions [34]. Gneiting explains which losses make
the conditional mean the right forecast [35]. Patton shows which volatility losses rank forecasts
correctly when true volatility is replaced by a noisy proxy [36], and Laurent, Rombouts and Violante
extend this to covariance matrices [37]. The focused information criterion selects a model for the
particular quantity of interest [38]. In optimisation, "smart predict-then-optimize" and task-based
learning train forecasts on decision cost [39, 40]; Mandi and co-authors survey the field [41].

**Here:** the project is a small, transparent case of this idea. Under quadratic loss with no
restriction on the estimator, the conditional mean stays optimal, so gains must come from
restricted estimators, finite samples, nonlinear pricing or misspecification.

### Hedging-loss optimisation

Discrete rebalancing leaves hedging error even when the model is right [42], and transaction costs
change the best hedge [43]. Variance-optimal hedging in discrete time is well developed [44]. Bakshi,
Cao and Chen show that pricing accuracy and hedging accuracy are separate tests [45].
Christoffersen and Jacobs show that the loss used to estimate an option model should match the loss
used to evaluate it [46]. Hull and White estimate a minimum-variance delta empirically [47]. Deep
hedging optimises the trading strategy directly, including costs [48]. A 2026 preprint develops
variance-optimal hedges for covariance risk using additional options [49].

**Here:** changing only the covariance input is a narrower approach than optimising the hedge.
Better prices should not be expected to give better hedges automatically.

### Basket and spread options

Exact formulas exist for European options under Black-Scholes [50] and for exchanging one asset for
another [51]. Margrabe's formula depends on covariance only through the variance of the log-price
ratio. Stulz covers options on the minimum or maximum of two assets [52]. General spread and basket
options need approximation or simulation; see Carmona and Durrleman for spreads [53] and Curran for
baskets [54].

**Here:** the exchange option is the cleanest test case, because one variance is all that matters.
Direct estimation of that variance is therefore an essential benchmark. For Value at Risk, evidence
on modelling the portfolio directly versus modelling all assets is mixed but often favours the
multivariate models [55, 56].

### Implied correlation and dispersion trading

Index and single-stock option prices together give an average implied correlation [57]. Driessen,
Maenhout and Vilkov find that it exceeds realised correlation on average and interpret the gap as a
risk premium [58]. Buss and Vilkov use implied correlations to estimate equity risk [59]. Marshall
studies dispersion trading in US options [60].

**Here:** because of the premium, historical covariance should not be expected to match option-implied
covariance. A gap between them is not evidence of mispricing or trading profit.

## What the experiments could add

If carried out as planned, the project could contribute:

1. A like-for-like test of Frobenius, price-weighted and hedge-weighted shrinkage on the same paths,
   premiums and costs.
2. A comparison with direct variance estimation, which may win because it targets the same quantity
   without estimating a matrix.
3. Evidence on whether sensitivity concentration or the distribution of estimation error better
   explains any gain.
4. An ablation of random matrix cleaning, latent volatility and payoff weighting.
5. A check on whether pricing gains survive hedging, rebalancing and transaction costs.
6. Negative results reported against a protocol fixed in advance.

These are empirical contributions. Their value depends on the results and on simulation designs
that do not favour the proposed estimator.

## Limits of this review

- Searches used one general web search tool, with bibliographic details checked in Crossref,
  arXiv or the hosting institution. Scopus, Web of Science, SSRN full text, patents and
  non-English work were not searched.
- Queries combined terms for covariance shrinkage, payoff- or option-specific estimation, hedging
  loss, sensitivity weighting, basket and rainbow options, and decision-focused learning. Work
  using other vocabulary may have been missed.
- Most papers were checked through abstracts, search extracts or partial text, not read in full.
  Statements about what a paper leaves open should be confirmed before formal publication.
- Banks may use similar methods without publishing them.
- Before making any stronger claim, follow the citations to and from [1], [7], [9] and [10], and ask
  a specialist.

## References

Titles, authors, years and venues for journal and conference items were matched to Crossref records.

1. Gibson, M. S. and Boyer, B. H. (1998). Evaluating Forecasts of Correlation Using Option Pricing. *Journal of Derivatives* 6(2), 18-38. [doi:10.3905/jod.6.2.18](https://doi.org/10.3905/jod.6.2.18)
2. Byström, H. (2002). Using simulated currency rainbow options to evaluate covariance matrix forecasts. *Journal of International Financial Markets, Institutions and Money* 12(3), 216-230. [doi:10.1016/S1042-4431(02)00004-5](https://doi.org/10.1016/s1042-4431%2802%2900004-5)
3. Rombouts, J., Stentoft, L. and Violante, F. (2014). The value of multivariate model sophistication: An application to pricing Dow Jones Industrial Average options. *International Journal of Forecasting* 30(1), 78-98. [doi:10.1016/j.ijforecast.2013.07.006](https://doi.org/10.1016/j.ijforecast.2013.07.006)
4. Fengler, M. and Schwendner, P. (2004). Quoting Multiasset Equity Options in the Presence of Errors from Estimating Correlations. *Journal of Derivatives* 11(4), 43-54. [doi:10.3905/jod.2004.412362](https://doi.org/10.3905/jod.2004.412362)
5. Wong, A. S. K. (2011 online). Quantitative impact of correlation errors on basket options with time-varying correlations. *Journal of Futures Markets* 32(2), 152-165. [doi:10.1002/fut.20515](https://doi.org/10.1002/fut.20515)
6. Wong, A. S. K. (2009). Derivatives in Dynamic Markets. Doctoral thesis, Erasmus University Rotterdam, Tinbergen Institute Research Series no. 445. [Repository copy](https://pure.eur.nl/ws/portalfiles/portal/46330992/Dissertation-A.S.K.-Wong-Tinbergen-Institute-EUR.pdf)
7. Neuberg, R. and Glasserman, P. (2018 online). Estimating a covariance matrix for market risk management and the case of credit default swaps. *Quantitative Finance* 19(1), 77-92. [doi:10.1080/14697688.2018.1494850](https://doi.org/10.1080/14697688.2018.1494850)
8. Ledoit, O. and Wolf, M. (2017). Nonlinear Shrinkage of the Covariance Matrix for Portfolio Selection: Markowitz Meets Goldilocks. *Review of Financial Studies* 30(12), 4349-4388. [doi:10.1093/rfs/hhx052](https://doi.org/10.1093/rfs/hhx052)
9. De Nard, G. and Kostovic, D. (2026). Learning the Shrinkage Intensity: A Data-Driven Approach for Risk-Optimized Portfolios. *Journal of Financial Econometrics* 24(2). [doi:10.1093/jjfinec/nbag002](https://doi.org/10.1093/jjfinec/nbag002)
10. Kim, Tae and Lee (2025). Estimating Covariance for Global Minimum Variance Portfolio: A Decision-Focused Learning Approach. *Proceedings of the 6th ACM International Conference on AI in Finance*, 105-113. [doi:10.1145/3768292.3770378](https://doi.org/10.1145/3768292.3770378)
11. Wang, Yingxiao and Wang, Ranran (2026). Decision-Focused Covariance Hybrid for Portfolio Optimization. Preprint. [arXiv:2611.35766](https://arxiv.org/abs/2611.35766)
12. Zhang and Fabozzi (2016). On the Estimation of the SABR Model's Beta Parameter: The Role of Hedging in Determining the Beta Parameter. *Journal of Derivatives* 24(1), 48-57. [doi:10.3905/jod.2016.24.1.048](https://doi.org/10.3905/jod.2016.24.1.048)
13. Chen, Xiaoyi (2020). Parametric and Non-parametric Option Hedging and Estimation Based on Hedging Error Minimization. PhD dissertation, Ohio State University. [OhioLINK copy](https://etd.ohiolink.edu/acprod/odb_etd/ws/send_file/send?accession=osu1606825135996737&disposition=inline)
14. Park, Moon and Kim (2025). Robust deep hedging of equity-linked securities under covariance uncertainty. *Finance Research Letters* 85, 108261. [doi:10.1016/j.frl.2025.108261](https://doi.org/10.1016/j.frl.2025.108261)
15. Ledoit, O. and Wolf, M. (2003). Improved estimation of the covariance matrix of stock returns with an application to portfolio selection. *Journal of Empirical Finance* 10(5), 603-621. [doi:10.1016/S0927-5398(03)00007-0](https://doi.org/10.1016/s0927-5398%2803%2900007-0)
16. Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88(2), 365-411. [doi:10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/s0047-259x%2803%2900096-4)
17. Ledoit, O. and Wolf, M. (2004). Honey, I Shrunk the Sample Covariance Matrix. *Journal of Portfolio Management* 30(4), 110-119. [doi:10.3905/jpm.2004.110](https://doi.org/10.3905/jpm.2004.110)
18. Ledoit, O. and Wolf, M. (2012). Nonlinear shrinkage estimation of large-dimensional covariance matrices. *Annals of Statistics* 40(2), 1024-1060. [doi:10.1214/12-AOS989](https://doi.org/10.1214/12-aos989)
19. Ledoit, O. and Wolf, M. (2020). Analytical nonlinear shrinkage of large-dimensional covariance matrices. *Annals of Statistics* 48(5), 3043-3065. [doi:10.1214/19-AOS1921](https://doi.org/10.1214/19-aos1921)
20. Marčenko, V. A. and Pastur, L. A. (1967). Distribution of eigenvalues for some sets of random matrices. *Mathematics of the USSR-Sbornik* 1(4), 457-483. [doi:10.1070/SM1967v001n04ABEH001994](https://doi.org/10.1070/sm1967v001n04abeh001994)
21. Laloux, L., Cizeau, P., Bouchaud, J.-P. and Potters, M. (1999). Noise Dressing of Financial Correlation Matrices. *Physical Review Letters* 83(7), 1467-1470. [doi:10.1103/PhysRevLett.83.1467](https://doi.org/10.1103/physrevlett.83.1467)
22. Plerou, V. et al. (2002). Random matrix approach to cross correlations in financial data. *Physical Review E* 65(6), 066126. [doi:10.1103/PhysRevE.65.066126](https://doi.org/10.1103/physreve.65.066126)
23. Bun, J., Bouchaud, J.-P. and Potters, M. (2017). Cleaning large correlation matrices: Tools from Random Matrix Theory. *Physics Reports* 666, 1-109. [doi:10.1016/j.physrep.2016.10.005](https://doi.org/10.1016/j.physrep.2016.10.005)
24. Bai, J. and Ng, S. (2002). Determining the Number of Factors in Approximate Factor Models. *Econometrica* 70(1), 191-221. [doi:10.1111/1468-0262.00273](https://doi.org/10.1111/1468-0262.00273)
25. Fan, J., Liao, Y. and Mincheva, M. (2013). Large Covariance Estimation by Thresholding Principal Orthogonal Complements. *Journal of the Royal Statistical Society B* 75(4), 603-680. [doi:10.1111/rssb.12016](https://doi.org/10.1111/rssb.12016)
26. Engle, R. (2002). Dynamic Conditional Correlation. *Journal of Business & Economic Statistics* 20(3), 339-350. [doi:10.1198/073500102288618487](https://doi.org/10.1198/073500102288618487)
27. Aielli, G. P. (2013). Dynamic Conditional Correlation: On Properties and Estimation. *Journal of Business & Economic Statistics* 31(3), 282-299. [doi:10.1080/07350015.2013.771027](https://doi.org/10.1080/07350015.2013.771027)
28. Engle, R., Ledoit, O. and Wolf, M. (2017 online). Large Dynamic Covariance Matrices. *Journal of Business & Economic Statistics* 37(2), 363-375. [doi:10.1080/07350015.2017.1345683](https://doi.org/10.1080/07350015.2017.1345683)
29. Engle, R. and Colacito, R. (2006). Testing and Valuing Dynamic Correlations for Asset Allocation. *Journal of Business & Economic Statistics* 24(2), 238-253. [doi:10.1198/073500106000000017](https://doi.org/10.1198/073500106000000017)
30. Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. *Journal of Basic Engineering* 82(1), 35-45. [doi:10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
31. Harvey, A., Ruiz, E. and Shephard, N. (1994). Multivariate Stochastic Variance Models. *Review of Economic Studies* 61(2), 247-264. [doi:10.2307/2297980](https://doi.org/10.2307/2297980)
32. Kim, S., Shephard, N. and Chib, S. (1998). Stochastic Volatility: Likelihood Inference and Comparison with ARCH Models. *Review of Economic Studies* 65(3), 361-393. [doi:10.1111/1467-937X.00050](https://doi.org/10.1111/1467-937x.00050)
33. Hansen, P. R. and Lunde, A. (2005). A forecast comparison of volatility models: does anything beat a GARCH(1,1)? *Journal of Applied Econometrics* 20(7), 873-889. [doi:10.1002/jae.800](https://doi.org/10.1002/jae.800)
34. Granger, C. W. J. (1969). Prediction with a Generalized Cost of Error Function. *OR* 20(2), 199. [doi:10.2307/3008559](https://doi.org/10.2307/3008559)
35. Gneiting, T. (2011). Making and Evaluating Point Forecasts. *Journal of the American Statistical Association* 106(494), 746-762. [doi:10.1198/jasa.2011.r10138](https://doi.org/10.1198/jasa.2011.r10138)
36. Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics* 160(1), 246-256. [doi:10.1016/j.jeconom.2010.03.034](https://doi.org/10.1016/j.jeconom.2010.03.034)
37. Laurent, S., Rombouts, J. and Violante, F. (2013). On loss functions and ranking forecasting performances of multivariate volatility models. *Journal of Econometrics* 173(1), 1-10. [doi:10.1016/j.jeconom.2012.08.004](https://doi.org/10.1016/j.jeconom.2012.08.004)
38. Claeskens, G. and Hjort, N. L. (2003). The Focused Information Criterion. *Journal of the American Statistical Association* 98(464), 900-916. [doi:10.1198/016214503000000819](https://doi.org/10.1198/016214503000000819)
39. Elmachtoub, A. N. and Grigas, P. (2022). Smart "Predict, then Optimize". *Management Science* 68(1), 9-26. [doi:10.1287/mnsc.2020.3922](https://doi.org/10.1287/mnsc.2020.3922)
40. Donti, P. L., Amos, B. and Kolter, J. Z. (2017). Task-based End-to-end Model Learning in Stochastic Optimization. [arXiv:1703.04529](https://arxiv.org/abs/1703.04529)
41. Mandi, J. et al. (2024). Decision-Focused Learning: Foundations, State of the Art, Benchmark and Future Opportunities. *Journal of Artificial Intelligence Research* 80, 1623-1701. [doi:10.1613/jair.1.15320](https://doi.org/10.1613/jair.1.15320)
42. Boyle, P. P. and Emanuel, D. (1980). Discretely adjusted option hedges. *Journal of Financial Economics* 8(3), 259-282. [doi:10.1016/0304-405X(80)90003-3](https://doi.org/10.1016/0304-405x%2880%2990003-3)
43. Leland, H. E. (1985). Option Pricing and Replication with Transactions Costs. *Journal of Finance* 40(5), 1283-1301. [doi:10.1111/j.1540-6261.1985.tb02383.x](https://doi.org/10.1111/j.1540-6261.1985.tb02383.x)
44. Schweizer, M. (1995). Variance-Optimal Hedging in Discrete Time. *Mathematics of Operations Research* 20(1), 1-32. [doi:10.1287/moor.20.1.1](https://doi.org/10.1287/moor.20.1.1)
45. Bakshi, G., Cao, C. and Chen, Z. (1997). Empirical Performance of Alternative Option Pricing Models. *Journal of Finance* 52(5), 2003-2049. [doi:10.1111/j.1540-6261.1997.tb02749.x](https://doi.org/10.1111/j.1540-6261.1997.tb02749.x)
46. Christoffersen, P. and Jacobs, K. (2004). The importance of the loss function in option valuation. *Journal of Financial Economics* 72(2), 291-318. [doi:10.1016/j.jfineco.2003.02.001](https://doi.org/10.1016/j.jfineco.2003.02.001)
47. Hull, J. and White, A. (2017). Optimal delta hedging for options. *Journal of Banking & Finance* 82, 180-190. [doi:10.1016/j.jbankfin.2017.05.006](https://doi.org/10.1016/j.jbankfin.2017.05.006)
48. Buehler, H., Gonon, L., Teichmann, J. and Wood, B. (2019). Deep hedging. *Quantitative Finance* 19(8), 1271-1291. [doi:10.1080/14697688.2019.1571683](https://doi.org/10.1080/14697688.2019.1571683)
49. Chatziandreou and Karbach (2026). Semi-Static Variance-Optimal Hedging of Covariance Risk in Multi-Asset Derivatives. Preprint. [arXiv:2603.25320](https://arxiv.org/abs/2603.25320)
50. Black, F. and Scholes, M. (1973). The Pricing of Options and Corporate Liabilities. *Journal of Political Economy* 81(3), 637-654. [doi:10.1086/260062](https://doi.org/10.1086/260062)
51. Margrabe, W. (1978). The Value of an Option to Exchange One Asset for Another. *Journal of Finance* 33(1), 177-186. [doi:10.1111/j.1540-6261.1978.tb03397.x](https://doi.org/10.1111/j.1540-6261.1978.tb03397.x)
52. Stulz, R. M. (1982). Options on the minimum or the maximum of two risky assets. *Journal of Financial Economics* 10(2), 161-185. [doi:10.1016/0304-405X(82)90011-3](https://doi.org/10.1016/0304-405x%2882%2990011-3)
53. Carmona, R. and Durrleman, V. (2003). Pricing and Hedging Spread Options. *SIAM Review* 45(4), 627-685. [doi:10.1137/S0036144503424798](https://doi.org/10.1137/s0036144503424798)
54. Curran, M. (1994). Valuing Asian and Portfolio Options by Conditioning on the Geometric Mean Price. *Management Science* 40(12), 1705-1711. [doi:10.1287/mnsc.40.12.1705](https://doi.org/10.1287/mnsc.40.12.1705)
55. Santos, A. A. P., Nogales, F. J. and Ruiz, E. (2012 online). Comparing Univariate and Multivariate Models to Forecast Portfolio Value-at-Risk. *Journal of Financial Econometrics* 11(2), 400-441. [doi:10.1093/jjfinec/nbs015](https://doi.org/10.1093/jjfinec/nbs015)
56. McAleer, M. and da Veiga, B. (2008). Single-index and portfolio models for forecasting value-at-risk thresholds. *Journal of Forecasting* 27(3), 217-235. [doi:10.1002/for.1054](https://doi.org/10.1002/for.1054)
57. Skintzi, V. D. and Refenes, A. N. (2004 online). Implied correlation index: A new measure of diversification. *Journal of Futures Markets* 25(2), 171-197. [doi:10.1002/fut.20137](https://doi.org/10.1002/fut.20137)
58. Driessen, J., Maenhout, P. J. and Vilkov, G. (2009). The Price of Correlation Risk: Evidence from Equity Options. *Journal of Finance* 64(3), 1377-1406. [doi:10.1111/j.1540-6261.2009.01467.x](https://doi.org/10.1111/j.1540-6261.2009.01467.x)
59. Buss, A. and Vilkov, G. (2012). Measuring Equity Risk with Option-implied Correlations. *Review of Financial Studies* 25(10), 3113-3140. [doi:10.1093/rfs/hhs087](https://doi.org/10.1093/rfs/hhs087)
60. Marshall, C. M. (2009). Dispersion trading: Empirical evidence from U.S. options markets. *Global Finance Journal* 20(3), 289-301. [doi:10.1016/j.gfj.2009.06.003](https://doi.org/10.1016/j.gfj.2009.06.003)
61. Yang, L., Zhao, S. and Chai, S. (2026). Neural Nonlinear Shrinkage of Covariance Matrices for Minimum Variance Portfolio Optimization. Preprint. [arXiv:2601.15597](https://arxiv.org/abs/2601.15597)
