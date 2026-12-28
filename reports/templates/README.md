# The Economics of Covariance Estimation

**From derivative-specific shrinkage to adaptive model selection in derivatives markets**

Should the optimal statistical estimator depend on the financial instrument being traded, and can that dependence be learned before the outcome is observed?

This research investigates whether conventional covariance estimation objectives are aligned with the economic decisions they support. Drawing on university econometrics, particularly the delta method, bias-variance decomposition and conditional expectation theory, the project develops and evaluates derivative-specific covariance estimation, investigates shrinkage-induced bias in highly correlated assets, and examines whether the appropriate estimator can be selected adaptively.

The work comprises three completed experimental phases, with reproducible Python implementations, mathematical derivations, simulated confirmation and transparent reporting of negative results. It is an independent research investigation, not a trading strategy and not a replacement for an institutional pricing system. The literature review does not support a claim of academic novelty.

## Headline findings

These three numbers measure different things. They must not be added or treated as one performance claim.

| Phase | Question | Result | Qualification |
| --- | --- | --- | --- |
| I. Derivative-specific shrinkage | Does weighting covariance error by one option's sensitivities improve pricing? | Simulated pricing RMSE fell **9.0%** against Ledoit-Wolf and **4.5%** against DCC-GARCH | The DCC-GARCH gain missed the pre-set 5% threshold. Hedging RMSE was **1.5% worse** against DCC-GARCH. Real-market proxies did not confirm the gain. |
| II. Shrinkage bias | Does conventional shrinkage distort prices of highly correlated assets? | About **96%** of constant-correlation shrinkage's high-correlation pricing error was bias | Direct spread-variance estimation matched or beat derivative-specific shrinkage. Nonlinear shrinkage was distorted by much less. |
| III. Adaptive selection | Can the estimator be chosen before the outcome is seen? | A ridge selector's primary loss was **0.1754**, against **0.1859** for direct GARCH, a **5.7%** reduction | 95% interval **4.7% to 6.6%** on 5,400 paths. The interval supports an improvement and does not establish that the gain exceeds 5%. The distortion detector failed. Dimensionality pricing validation is unresolved. |

Phase III's primary loss is the RMSE of relative payoff-relevant variance error. It is not pricing error and not hedging P&L.

![Phase I pricing and hedging](assets/figures/phase1_pricing_hedging.png)

![Phase II error by correlation](assets/figures/phase2_error_by_correlation.png)

![Phase III confidence interval](assets/figures/phase3_confidence_interval.png)

## Research journey

**Phase I changed the estimation objective.** It asked whether covariance estimation should prioritise the sensitivities of a particular derivative.

**Phase II changed the estimation problem.** It asked whether the economically relevant variance can be estimated directly, instead of estimating a full covariance matrix.

**Phase III changed the model-selection decision.** It asked whether information available today can predict which existing estimator will have the lower loss.

The common lesson is that statistical complexity has to justify itself through the financial decision it supports.

## Mathematical motivation

A derivative price \(V(\Sigma)\) depends on the covariance matrix. If \(g\) is the vector of price sensitivities and \(e\) is the covariance estimation error, the delta method gives

\[
V(\widehat\Sigma)-V(\Sigma)\approx g^\top e,
\qquad
L_V\approx E[e^\top gg^\top e].
\]

Frobenius loss instead penalises every covariance entry. Inside a restricted family, such as linear shrinkage, those two losses can choose different estimators. Changing a fixed quadratic weight does not change the unrestricted optimum under squared loss: that optimum remains the conditional mean.

For an exchange option the relevant quantity is the spread variance

\[
v=\sigma_1^2+\sigma_2^2-2\rho\sigma_1\sigma_2.
\]

When the volatilities are equal, \(v=2\sigma^2(1-\rho)\). This is the small eigenvalue of the two-asset covariance. Shrinkage that pulls a high correlation toward a lower target inflates \(v\), and the relative error grows as \(\rho\) approaches 1. For this pricing model, estimating the spread variance directly is enough.

Phase III treats model choice as prediction:

\[
\widehat L_j(X)\approx E[L_j\mid X],
\qquad
M^*(X)=\arg\min_j\widehat L_j(X).
\]

The fitted selector uses only information available at the decision time. The hindsight oracle, which picks the best estimator after seeing the loss, is not deployable.

More detail: [mathematical foundations](docs/mathematical_foundations.md).

## Econometrics and independent study

University material used here includes matrix algebra, OLS and ridge regression, the bias-variance decomposition, hypothesis testing and structural stability, likelihood and constrained optimisation, asymptotic inference, the delta method, and conditional expectation. The connections are set out in [econometrics connections](docs/econometrics_connections.md). The study guide itself is not redistributed.

Techniques studied independently include Margrabe pricing, risk-neutral valuation, Greeks, delta hedging, random matrix theory, Ledoit-Wolf shrinkage, GARCH, DCC-GARCH, Kalman filtering, singular value decomposition and forecast selection. Kalman filtering and the full random-matrix pipeline did not produce a superior Phase I result. See [mathematical foundations](docs/mathematical_foundations.md).

## Commercial implications

The demonstrated results are about model inputs and forecast loss. They are not profit estimates.

Biased spread-variance estimates can create misleading model values for correlation-sensitive contracts. A physical variance forecast can be compared with an implied variance only after allowing for risk premia. Better hedging, lower turnover and trading profit were not established. See [commercial implications](docs/commercial_implications.md).

## Future research

The open question is whether estimator choice can depend jointly on market conditions and the book's exposures, with the objective of reducing actual pricing or hedging loss. That extension was not implemented. See [future research](docs/future_research.md).

## Limitations

- The main contracts are synthetic. No observed market option prices are used.
- Phase III has no independent historical confirmation.
- Superior hedging and trading profitability were not demonstrated.
- The Phase III distortion detector failed.
- Dimensionality-reduction pricing validation remains unresolved.
- Academic novelty is not established.

Full notes: [limitations](docs/limitations.md).

## Read the research

| Document | Contents |
| --- | --- |
| [Consolidated findings](reports/consolidated_findings.md) | All three phases, with confidence intervals and negative results |
| [Phase I report](reports/research_report.md) | Original sealed simulation study |
| [Phase II confirmation](reports/phase2/confirmation.md) | High-correlation confirmation |
| [Phase III report](reports/phase3_research_report.md) | Selector, detector and unresolved tests |
| [Econometrics connections](docs/econometrics_connections.md) | University theory and where it was used |
| [Custom data](docs/custom_data.md) | How to supply your own historical prices |
| [References](docs/references.md) | Academic sources |
| [Research overview](docs/research_overview.md) | Short map of the repository |

## Install and reproduce

Python 3.11 or newer.

```bash
git clone https://github.com/P4r7h-G/Covariance-but-better.git
cd Covariance-but-better
python -m venv .venv
```

Windows: `.\.venv\Scripts\Activate.ps1`  
macOS and Linux: `source .venv/bin/activate`

```bash
python -m pip install -e .
python -m pytest
python -m covariancelab run --config configs/quick.yaml
streamlit run app/streamlit_app.py
```

The quick run checks the software. It is not a research result. Saved confirmation tables and figures are already in the repository, so the published numbers can be inspected without rerunning the experiments.

The dashboard reads those saved files. It is not hosted publicly. Launch it locally with the command above. A browser screenshot could not be captured in the publication environment; the overview page did load in the Streamlit test runner.

| Phase | Saved results | Reproduction |
| --- | --- | --- |
| I | `results/tables/research/` | `python -m covariancelab run --config configs/research.yaml` |
| II | `results/tables/phase2_research/confirmation/` | tag `archive/phase2` |
| III | `results/phase3/phase3_confirmation/` | tag `archive/phase3` |

Archived tags preserve the original phase implementations: `archive/phase1`, `archive/phase2`, `archive/phase3`.

Own historical prices: see [custom data](docs/custom_data.md).

## References

Key sources include Margrabe (1978), Ledoit and Wolf, Engle (2002) on DCC, Marchenko and Pastur (1967), and the decision-focused estimation literature. The full list is in [references](docs/references.md).

Code is under the [MIT licence](LICENSE). Market data are not included.
