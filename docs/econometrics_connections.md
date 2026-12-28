# Econometrics connections

This note uses the university study guide covering regression foundations and Lectures 8-16. The guide is not included in the repository. Lecture numbers below are only those named in that guide.

## Matrix algebra and projections

A covariance matrix is positive semidefinite, and the variance of a linear exposure is \(w^\top\Sigma w\). OLS is the projection of an outcome onto the column space of the regressors. Phase II uses the same projection idea in a different form: the exchange option depends on one linear return exposure, the spread. Sample covariance projection and direct sample variance of that spread are the same calculation when the observations and centring match.

## OLS and ridge regression

The study guide defines OLS, the projection matrices, and ridge as a penalised least-squares estimator. It also states that the exact Frisch-Waugh-Lovell theorem applies to OLS, not automatically to ridge.

Phase III selector B regresses each estimator's later loss on features known at the decision time, with a ridge penalty chosen on validation data. That is a predictive use of ridge. It is not a classical OLS coefficient test, and no t-test is claimed for the selected model.

## Bias-variance decomposition

The guide writes mean squared error as variance plus squared bias, and notes that a biased estimator can have lower MSE than an unbiased one. Covariance shrinkage is described there as the same principle: blend a noisy sample matrix with a structured target.

Phase II measured that trade-off in the direction the option uses. In the primary high-correlation simulation comparison, 95.9% of constant-correlation shrinkage's pricing-error MSE was squared bias. Direct sample variance had much smaller bias in that direction. The chart in the README shows the bias share rising as correlation approaches one.

## Lectures 8-9: testing, stability and prediction

Lecture 8 distinguishes statistical significance from economic significance. Lecture 9 covers joint tests, the Chow test of structural stability, and the difference between a confidence interval and a prediction interval. The guide notes that searching for a break date changes the inference problem.

The research used pre-set thresholds, confidence intervals and sealed tests. Phase I's 4.5% pricing gain was statistically detectable and still below the 5% practical threshold. Phase III's 5.7% gain has an interval that supports improvement and does not clear 5%. Regime changes were evaluation groups, not features given to the selector.

## Lectures 10-11: likelihood and constrained estimation

These lectures cover likelihood, scores, Hessians, the information bound, and constrained estimation. A biased estimator can still be preferred on MSE. Shrinkage, GARCH and DCC are likelihood or penalised estimators. Their constraints are part of the estimator family. They are not evidence that the unconstrained sample covariance is the economic optimum.

## Lectures 13-14: consistency and simulation

The law of large numbers and the central limit theorem justify averaging independent simulation paths. They do not make overlapping historical option windows independent. Phase II historical intervals therefore used a block bootstrap. Phase III confirmation resampled independent simulated paths.

## Lecture 15: Taylor expansion and the delta method

Lecture 15 states the delta method and applies the first-order idea to option Greeks. The guide's own application note writes approximate price MSE as \(g'\Omega g+(g'b)^2\).

That is the mathematical basis of Phase I. The derivative-specific loss is the delta-method price loss, not Frobenius loss. Phase II also shows the limit of the first-order formula: near correlation 1, a large shrinkage error is not well described by the linear approximation, so prices were computed exactly.

## Lecture 16: conditional expectation

The conditional expectation is the expected outcome given available information. Under squared loss it is the optimal prediction. Conditioning on more information cannot raise the optimal expected loss.

Phase III uses that result twice. The selector tries to predict each estimator's future loss from current information. The oracle is better only because it conditions on the realised loss, which is not available at the decision time. The same lecture's warning also limits the commercial reading: a physical forecast is not a risk-neutral price.

## What the results demonstrated

The delta method explains why Phase I could beat a Frobenius-oriented benchmark on pricing and still fail to beat DCC-GARCH on hedging. The bias-variance decomposition explains the Phase II failure of constant-correlation shrinkage. Conditional expectation explains why Phase III can improve on a fixed rule only by predicting loss from current information, and why a 5.7% point estimate with a lower interval bound of 4.7% is not a confirmed 5% gain.
