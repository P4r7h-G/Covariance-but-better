# Consolidated findings

## Question

Should the optimal statistical estimator depend on the financial instrument being traded, and can that dependence be learned before the outcome is observed?

## Motivation

University econometrics supplies the delta method, the bias-variance decomposition and conditional expectation. Those tools distinguish a pricing loss from Frobenius loss, explain shrinkage bias, and define the best prediction of an estimator's future loss. The literature review finds related work on decision-focused covariance estimation and on judging forecasts by option hedges. It does not establish that this exact comparison is new.

## What kind of evidence each result is

| Result | Kind |
| --- | --- |
| Spread-variance identity and sample-projection identity | Analytical |
| Phase I, Phase II and Phase III confirmation numbers | Simulated, except the Phase II real-pair study |
| Phase I historical study and Phase II real pairs | Historical proxies with synthetic contracts |
| Commercial uses and the joint selector | Proposed extensions, not results |

No historical synthetic valuation in this repository is an observed market option price.

## Phase I

Derivative-specific shrinkage reduced simulated pricing RMSE by 9.0% against Ledoit-Wolf (95% CI 8.8% to 9.2%) and by 4.5% against DCC-GARCH (95% CI 4.1% to 4.9%). The second gain missed the pre-set 5% threshold. Hedging RMSE was 1.9% better than Ledoit-Wolf and 1.5% worse than DCC-GARCH. Historical comparisons were not significant after correction for multiple tests. Details: [research report](research_report.md).

## Phase II

Constant-correlation shrinkage substantially distorted high-correlation spread inputs. In the primary simulation comparison, pricing RMSE was 1,116% higher than direct sample variance, an absolute gap of 227 bp, and 95.9% of the shrinkage MSE was bias. On six sealed high-correlation real pairs the pricing gap was 150%, or 87 bp. Nonlinear shrinkage was 23.7% worse than direct sample variance in the secondary comparison, far smaller than the constant-correlation distortion. Derivative-specific shrinkage did not beat direct GARCH by a meaningful margin. Details: [Phase II confirmation](phase2/confirmation.md).

## Phase III

On 5,400 confirmation paths, direct GARCH had primary loss 0.1859 and the ridge selector had 0.1754, a 5.7% reduction with 95% interval 4.7% to 6.6%. The interval supports an improvement and does not establish a gain above 5%. The oracle loss was 0.1345 and is not deployable. The distortion detector caught 28% of material distortions, with a 5.7% false-positive rate. Dimensionality-reduction pricing validation remains unresolved. The primary loss is relative payoff-relevant variance error. Details: [Phase III report](phase3_research_report.md).

## Commercial reading and next question

The results concern model inputs and forecast loss. They do not establish profit. The open question is in [future research](../docs/future_research.md).
