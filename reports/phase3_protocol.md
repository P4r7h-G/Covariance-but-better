# Phase III protocol

Written before any Phase III experiment. Starting commit: `63508d75f2ffb2779daa8ede4d817898d62fdf2cbea74ab95f941054f3510ace` on branch `phase-3`, created from `phase-2`.

Phase I and Phase II results are motivation only. Their test sets are not confirmation data for Phase III.

## Questions

1. Can economically material covariance distortions be detected before outcomes are observed?
2. Can a derivatives book's effective dimension be reduced without a material loss of pricing accuracy?
3. Can an adaptive selector beat the strongest fixed estimator out of sample?

None of these is assumed to be true.

## Primary loss

The primary loss is the root-mean-square relative error of the payoff-relevant variance forecast.

For each contract the payoff-relevant variance is:

- single-stock call: the asset variance
- exchange or spread: the variance of the return difference
- basket: the variance of the weighted return

Relative error is `(forecast - truth) / truth`. Contracts whose true variance is below `1e-10` daily are excluded and counted. The book loss is the mean squared relative error across its contracts. The reported metric is the square root of the mean book loss.

Hedge P&L is secondary. Basket hedge ratios in earlier phases used an approximation, so hedge results are not the primary claim.

## Hypotheses

**H1, diagnostic.** On confirmation data the distortion flag detects at least 80% of material distortions and has a false-positive rate of at most 5%.

A material distortion is a candidate whose payoff-relevant variance differs from the true variance by at least 25% in relative terms. The flag itself may use only the candidate, the sample reference, and the estimation window. The threshold is chosen on development data and frozen before confirmation.

If development validation misses the 80% / 5% target, the diagnostic is retained only as an uncertainty indicator. The threshold is not changed after confirmation.

**H2, dimensionality.** Retaining the sensitivity directions that explain 95% of squared singular-value mass is non-inferior to the full sensitivity calculation within a 1% deterioration margin on absolute pricing error.

Computational success is separate: at least a twofold reduction in incremental runtime, together with that non-inferiority result. Failure of the runtime test does not by itself fail H2.

**H3, selection.** The best selector, chosen on validation data, reduces the primary loss by at least 5% relative to the strongest fixed estimator, and the 95% interval supports an improvement. The report also states whether the interval supports the full 5% threshold.

H3 is not evaluated if Gate 0 fails.

## Gate 0

Before any selector is fitted, every eligible estimator is scored on the same development paths. The hindsight oracle picks the lowest-loss estimator on each path. If the oracle's primary-loss improvement over the strongest fixed estimator is below 5%, the adaptive-selection branch stops. Oracle results are labelled non-deployable.

## Estimator families

At most eight:

1. Sample covariance, and direct sample variance of the payoff exposure
2. EWMA, decay chosen on validation from 0.94, 0.97 and 0.99
3. Linear Ledoit-Wolf, identity or constant-correlation target chosen on validation
4. Nonlinear shrinkage, the existing Ledoit-Wolf 2020 implementation
5. DCC-GARCH, the Phase II order-invariant implementation
6. PCA factor covariance
7. Direct GARCH on the payoff exposure, only when that exposure is a return series
8. RMT eigenvalue-clipped covariance

Derivative-specific shrinkage is a historical comparison only. It is not retuned.

Direct GARCH is ineligible for an indefinite quadratic form. Those cases are marked ineligible. No substitute is invented.

## Selectors

At most three, and only if Gate 0 passes:

- A: transparent rules
- B: ridge regression of each estimator's loss on observable features
- C: nonnegative combination weights summing to one

At most twelve hyperparameter settings per selector. At most two revision cycles. Features use only information available at the decision time. True regime labels are not features.

Benchmarks: strongest fixed estimator, strongest fixed estimator by payoff class, a direct-estimation rule, equal-weight combination, recent completed-loss selection, and the hindsight oracle.

Fallback: if inputs are missing, the predicted gain is below the switching penalty, or feature values lie outside the development range, keep the incumbent estimator. The incumbent is the strongest fixed estimator chosen on validation.

## Data splits and seeds

| Split | Seed stream | Role |
| --- | --- | --- |
| Development | `[20261228, 301]` | thresholds, Gate 0, selector fitting |
| Validation | `[20261228, 302]` | strongest fixed estimator, selector choice, at most two revisions |
| Confirmation | `[20261228, 303]` | one evaluation after the freeze |

Confirmation replicate count is chosen from development timing, before confirmation data exist: the largest of 40, 80 and 120 whose projected CPU time fits the remaining budget.

Regimes: independent, constant correlation, sector block, factor, high-correlation pairs, Student-t, time-varying factor volatility, correlation switch, and shock. Asset counts: 10 and 25 in development; 10, 25 and 50 in confirmation if the budget allows. Books: concentrated relative value, broad market, sector, diversified, and mixed. Long and short positions are both allowed. Book rules are fixed in code and are not revised after results are seen.

## Historical data

Phase I and Phase II already examined 2010-2026. No untouched historical holdout remains. Any historical calculation in Phase III is exploratory and is labelled that way. The optional implied-volatility study is not run: no licensed quote history is available.

## Inference

Simulation intervals resample independent paths. Historical intervals, if shown, use a block bootstrap and are exploratory. Secondary comparisons use a Holm correction. A non-significant difference is not treated as equivalence.

## Budget and stopping

- Development experiments: 8 CPU-hours
- Complete research experiment: 24 CPU-hours
- One confirmation evaluation
- No automatic budget increase
- No seed changes, regime deletions, or new estimator families after disappointing results

If a budget is reached, completed results are saved and that experiment stops.

## Confirmation criteria

The three success criteria in the project brief are locked as stated above. Success on one does not imply success on another. After confirmation, no retuning is allowed. Phase IV is not started.
