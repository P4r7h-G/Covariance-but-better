# Can the covariance estimator be chosen from the book's exposure?

*Phase III summary. Synthetic contracts and variance-forecast errors. Not a trading strategy.*

## Question

Phases I and II found that the useful estimator depends on the payoff. Phase III asks whether that choice can be made from information available before the outcome, and whether a selector can beat the best fixed estimator.

## What was locked

The primary loss is the error in the variance that the contract actually depends on: one asset, a spread, or a basket. Hedge P&L is secondary. The strongest fixed estimator was chosen on validation data, before confirmation.

## What happened

The hindsight oracle, which is not usable in practice, was about 28% better than always using direct GARCH. So selection was worth testing.

The distortion flag did not work. On confirmation data it caught 28% of material distortions, against a target of 80%, with a 5.7% false-positive rate.

A ridge selector, chosen on validation, reduced confirmation loss by 5.7% relative to direct GARCH. The 95% interval is 4.7% to 6.6%. That supports some improvement. It does not show that the improvement is at least 5%.

Dimensionality reduction was not shown to preserve pricing accuracy. The pricing check used for that hypothesis was not valid, so the hypothesis is unresolved.

## Practical reading

For these synthetic books, always using direct GARCH was the strongest fixed rule. A fitted selector did a bit better on variance-forecast error. That is not evidence of better hedging, lower costs, or a deployable trading rule. The diagnostic should not be used as an error alarm.

## Limits

No market option prices were used. No untouched historical sample remains. The selector result is a variance-forecast result only.
