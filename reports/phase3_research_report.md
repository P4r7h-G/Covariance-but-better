# Phase III research report

Confirmation was run once after the validation freeze. Phase I and Phase II results were not reused as confirmation data.

## Answers

1. **How much theoretical improvement was available?** On confirmation paths the non-deployable hindsight oracle had primary loss 0.134, against 0.186 for the strongest fixed estimator, direct GARCH. That is about a 28% oracle gap. Gate 0 therefore allowed the selection branch to continue.

2. **Could harmful distortions be identified reliably?** No. The frozen flag detected 28% of material distortions on confirmation data.

3. **Did the diagnostic separate distortion from noise?** No. The confirmation false-positive rate was 5.7%, and detection was far below 80%. The diagnostic is reported only as an uncertainty indicator.

4. **What was the effective dimension of each book?** On a confirmation subset, mean effective rank was about 1.0 for the broad-market and sector books, 1.2 for the mixed book, 2.4 for the relative-value book, and 5.8 for the diversified book. These ranks describe the sensitivity matrix. They are not a pricing guarantee.

5. **Did reduced-dimensional estimation preserve pricing accuracy?** Not established. The pricing non-inferiority calculation run after confirmation was numerically invalid: when the retained rank equalled the full rank, the reduced price still disagreed with the full price. H2 is therefore unresolved, not failed on the merits.

6. **Did it save meaningful computation?** Direct projection of one spread was several times faster than forming the full sample covariance in a small timing loop. That is not the protocol's cached-engine benchmark, and H2 accuracy was not established, so the efficiency criterion is not claimed.

7. **Did adaptive selection beat the strongest fixed estimator?** On the primary variance-forecast loss, yes, narrowly. Selector B, chosen on validation, reduced confirmation loss from 0.1859 to 0.1754, a 5.7% reduction. The 95% interval is 4.7% to 6.6%. The interval supports an improvement. It does not support the full 5% practical threshold.

8. **Did switching costs eliminate the improvement?** Not evaluated. The primary loss does not include hedge turnover or a switching penalty. No hedge-cost claim is made.

9. **Did results survive correlation changes and shocks?** The confirmation grid included correlation switches and shocks. The headline selector comparison is pooled. A regime-by-regime confirmation table was not part of the frozen summary, so regime robustness is not claimed.

10. **Did uncertainty weighting beat raw sensitivity analysis?** Not tested. No result is claimed.

11. **Which exposure classes benefited?** Not established by payoff class on confirmation data.

12. **When should the system abstain?** The implemented interface stays in shadow mode and keeps the incumbent estimator. The research selector is not authorised to change a hedge.

13. **Did any finding replicate on genuinely independent data?** The simulation confirmation uses fresh seeds. No untouched historical holdout remains, because 2010-2026 was already examined in Phases I and II. Historical replication is not claimed.

14. **What prevents institutional deployment?** Synthetic contracts, a variance-forecast primary loss rather than hedge P&L, a failed distortion detector, an unresolved dimensionality test, no live risk-system integration, and no market option prices.

15. **What is new relative to Phases I and II?** Phase II showed that direct spread-variance estimation matched or beat derivative-specific shrinkage. Phase III asked a different question: whether a selector can beat the best fixed estimator on mixed books. On the locked variance-forecast loss, a ridge selector improved on direct GARCH by 5.7%, with an interval that does not clear the full 5% bar. The distortion detector did not work.

## Confirmation figures

| Item | Result |
| --- | --- |
| Paths | 5,400 |
| Strongest fixed estimator | direct GARCH |
| Fixed primary loss | 0.1859 |
| Selector B primary loss | 0.1754 |
| Relative improvement | 5.7% (95% CI 4.7% to 6.6%) |
| Oracle primary loss | 0.1345, non-deployable |
| Diagnostic detection | 28.3% |
| Diagnostic false positives | 5.7% |

Primary loss is the RMSE of relative payoff-relevant variance error. It is not a trading result.
