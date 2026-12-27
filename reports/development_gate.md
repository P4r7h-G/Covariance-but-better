# Development gate (stage 4 record)

Recorded on development (train-split) simulations **before** RMT, Kalman or ablation results were examined.
Numbers: `results/tables/research/gate_development.csv` and `gate_development_by_cell.csv`
(regenerate with `python scripts/development_gate.py`). These results are exploratory.

**Question.** Does choosing the shrinkage intensity from derivative-specific loss, with everything else held
fixed (same sample covariance, same constant-correlation target, same marginal variances), reduce pricing error
relative to the Ledoit-Wolf intensity?

**Finding: conditionally yes, not universally.**

1. Pooled over nine regimes and N = 10, 25, 50, 100, every derivative-specific variant had lower pricing RMSE than
   Ledoit-Wolf constant-correlation shrinkage.
2. The average hides opposite signs. The gain comes from regimes where the constant-correlation target is
   badly wrong for the contract (near-duplicate pairs, sector blocks). Where the target is right (constant
   correlation, independence) the derivative-specific estimator is worse, because it estimates its intensity from
   far less information than the Frobenius rule.
3. Equal-weight baskets are essentially unaffected: the target preserves the average correlation, so sample and
   target imply almost the same basket variance.
4. The unshrunk sample covariance also beats Ledoit-Wolf on this metric. Beating Ledoit-Wolf is therefore weak
   evidence on its own.
5. The oracle intensity shows that a larger gain exists than the feasible rules capture.

**Consequences for the protocol.** The simple estimator has enough conditional value to justify continuing. The
confirmatory test must also require a win over the strongest conventional estimator, selected on validation data,
and must report results by regime and with each regime left out.
