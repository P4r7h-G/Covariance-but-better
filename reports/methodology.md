# Methodology

This document gives the mathematics, the assumptions, where each piece lives in the code, and why it matters in practice.

**About the lecture references.** The project brief names university econometrics topics by lecture number. The lecture notes
themselves were not supplied, so the pointers below repeat only the brief's lecture-topic pairs. They do not claim that a
particular derivation appears in the notes.

| Lectures | Topic (from the brief) | Where it is used here |
| --- | --- | --- |
| 8-9 | Hypothesis testing, joint tests, structural stability, prediction | Protocol, paired tests, regime-change designs |
| 10-11 | Likelihood, gradients, Hessians, constrained estimation | GARCH, DCC and Kalman quasi-likelihood; intensity constrained to [0, 1] |
| 12 | Wald, LM and LR tests | Background only: inference here uses the bootstrap |
| 13-14 | Consistency, LLN, CLT, asymptotic inference | Sampling error of the covariance; Monte Carlo error |
| 15 | Taylor expansions and the delta method | Covariance sensitivities and first-order price error |
| 16 | Conditional expectations, covariance, optimal prediction | Optimal forecasts and their limits |

## 1. Five different tasks

| Task | Question | Used here |
| --- | --- | --- |
| Physical covariance forecasting | What will returns co-vary like? | Yes, from past returns |
| Risk-neutral calibration | What covariance do traded option prices imply? | No. Interface only (`data/market_adapter.py`) |
| Derivative pricing | What is the option worth given a covariance? | Yes, under a known model |
| Hedge optimisation | What position reduces risk? | Delta hedges computed from each covariance |
| Trading profitability | Does it make money after costs? | **Not studied and not claimed** |

A historical covariance does not give a better arbitrage-free *market* price. Option prices also contain risk premia. Here the
pricing model is specified in advance (multivariate geometric Brownian motion), so an error in the covariance is the only
source of an error in the price.

## 2. Covariance basics

**Sample covariance.** \(S=\frac{1}{T-1}\sum_t (x_t-\bar x)(x_t-\bar x)'\). It is unbiased for i.i.d. returns and consistent as \(T\to\infty\) with
\(N\) fixed. With \(N\) comparable to \(T\), its eigenvalues are too dispersed.

**Positive semidefinite (PSD).** \(a'\Sigma a\) is the variance of portfolio \(a\), so it cannot be negative. Equivalently, all eigenvalues in
\(\Sigma=U\Lambda U'\) are \(\ge 0\). Convex combinations and congruences \(A\Sigma A'\) keep a matrix PSD. Every estimator here is built from those operations,
and the tests check it.

**Frobenius loss and bias-variance.**
\[E\|\hat\Sigma-\Sigma\|_F^2=\|E\hat\Sigma-\Sigma\|_F^2+E\|\hat\Sigma-E\hat\Sigma\|_F^2 .\]
Shrinkage accepts bias to cut variance.

## 3. Pricing (`derivatives/`)

**Risk-neutral valuation.** \(P=e^{-rT}E^Q[\text{payoff}]\), with forwards \(F_i=S_ie^{(r-q_i)T}\). For a European payoff under deterministic,
time-varying covariance, only the average covariance over the option's life matters. The reference covariance is therefore the average of the true
daily covariances over that life. In regimes with random future volatility this conditions on the realised path, so part of the error is unforecastable
for every estimator.

| Contract | Method | Status |
| --- | --- | --- |
| Call | Black-Scholes-Merton | Exact |
| Exchange | Margrabe; depends on \(\sigma_1^2+\sigma_2^2-2\sigma_{12}\) only | Exact |
| Spread, \(K\ge0\) | Condition on one asset, integrate Black prices (160-point Gauss-Legendre) | Exact up to quadrature error |
| Worst-of call, two assets | Stulz | Exact up to quadrature error |
| Basket, pricing errors | Monte Carlo, scrambled Sobol, geometric control variate | Simulation error reported |
| Basket, deltas and sensitivities | Moment-matched lognormal | **Approximate** |

**Common random numbers.** All estimators use the same normal draws. The reference price uses an independent and larger draw. It is a precise estimate,
not exact truth; its error is in `results/metadata/profiling.json`. Standard errors treat Sobol points as i.i.d., which is conservative.

## 4. Covariance sensitivities (`sensitivities/`)

Taylor expansion around \(\Sigma\) gives
\[P(\hat\Sigma)-P(\Sigma)\approx\langle G,\hat\Sigma-\Sigma\rangle=\sum_{ij}G_{ij}(\hat\Sigma_{ij}-\Sigma_{ij}).\]
\(G\) is symmetric, so the derivative with respect to a unique off-diagonal entry is \(2G_{ij}\). With volatilities fixed,
\(\partial P/\partial\rho_{ij}=2G_{ij}\sigma_i\sigma_j\). By the delta method the first-order error variance is \(g'\,\mathrm{Var}(\mathrm{vech}\,S)\,g\), which for Gaussian
returns is \(2\,\mathrm{tr}(G\Sigma G\Sigma)/(T-1)\).

- **Exchange option:** \(G=c\,aa'\), \(a=(1,-1)'\).
- **Finite differences:** \(E_{ij}+E_{ji}\) has spectral norm 1, so steps below the smallest eigenvalue stay PSD. For singular matrices a one-sided
  step towards another PSD matrix is used.
- **Concentration:** the participation ratio \((\sum g_k^2)^2/\sum g_k^4\) counts the covariance entries that matter. It is a description, not a prediction
  that weighting will help; the report tests that separately.

**The price-weighting matrix of one option is rank one.** The loss \((g'(\hat\sigma-\sigma))^2\) has weight matrix \(gg'\). It is blind to every error orthogonal
to \(g\), so one option cannot identify a covariance matrix.

## 5. When can derivative-specific estimation help?

For any fixed positive definite weight \(W\), \(E[(\hat\sigma-\sigma)'W(\hat\sigma-\sigma)\mid\text{data}]\) is minimised over **unrestricted** estimators by
\(E[\sigma\mid\text{data}]\), which does not depend on \(W\). Weighting can matter only through:

1. a restricted family, such as one shrinkage intensity;
2. finite samples and regularisation;
3. nonlinear valuation;
4. misspecified models.

### Optimal intensity

Let \(\hat\Sigma(\lambda)=(1-\lambda)S+\lambda F\) with \(S\) unbiased, \(F\) fixed and \(g\) fixed. The cross term vanishes because \(E[S]=\Sigma\):
\[E[(g'(\hat\sigma-\sigma))^2]=(1-\lambda)^2V+\lambda^2B^2,\qquad \lambda^*=\frac{V}{V+B^2},\quad V=\mathrm{Var}(g's),\;B=g'(f-\sigma).\]
Frobenius shrinkage has the same form with \(V\) and \(B^2\) summed over all entries. The intensities differ when the target's error in the option's own
direction, relative to noise in that direction, differs from the average over the matrix.

With an estimated target, \(\lambda=\mathrm{clip}\big((V-\mathrm{Cov}(g's,g'f))/E[(g'(f-s))^2],0,1\big)\). The feasible rule replaces the numerator by a
delete-block jackknife and the denominator by \((g'(f-s))^2\).

**Why this is hard.** One contract gives a one-dimensional problem. The denominator is one squared noisy number. In one dimension the unshrunk
estimator is admissible under squared loss for a normal mean, so no rule can win everywhere. Pooling with other contracts or with the Frobenius loss
stabilises the intensity.

| Name | Loss used to choose \(\lambda\) |
| --- | --- |
| `lw_cc`, `frob_jack` | Frobenius (Ledoit-Wolf formula; jackknife control) |
| `ds_price`, `ds_price_cv` | One contract's first-order price error (jackknife; block cross-validation) |
| `ds_hedge` | Contract's one-day delta-hedge error variance |
| `ds_combined` | Weighted sum of scaled Frobenius and price losses |
| `ds_book` | Sum of price losses over the book |
| `oracle_lambda_*` | **ORACLE**: uses the true covariance; never a deployable result |

All use the constant-correlation target, which keeps sample variances. Differences are therefore due to correlation alone, and a single call is a negative
control. For an exchange option, price and both deltas depend on \(\Sigma\) only through \(a'\Sigma a\), so price- and hedge-sensitive intensities coincide.

## 6. Conventional estimators (`covariance/`)

| Estimator | Main assumption | Limitation |
| --- | --- | --- |
| Sample | i.i.d. returns | Noisy for large \(N/T\) |
| Diagonal | No correlation | Severe bias for multi-asset options |
| Ledoit-Wolf, identity | Target is a scaled identity | Also shrinks variances |
| Ledoit-Wolf, constant correlation | One average correlation | Wrong for clusters and near-duplicates |
| Nonlinear (Ledoit-Wolf 2020) | Rotation-equivariant | Cannot use economic structure |
| EWMA | Slowly changing covariance | One decay for everything |
| DCC-GARCH | GARCH variances, scalar correlation dynamics | See below |
| PCA factor (Bai-Ng count) | Strong factors, diagonal residual | Loses local correlation |
| Direct GARCH on the payoff projection | One series per contract | No consistent matrix across contracts |

**Verification.** Constant-correlation shrinkage was compared with the authors' own code, and nonlinear shrinkage with an independent package
(`scripts/verify_shrinkage.py`, results in `results/metadata/shrinkage_verification.json`). GARCH estimates are tested against `arch`.

**DCC.** This is standard DCC(1,1), not Aielli's corrected version. It uses variance and correlation targeting, a two-step composite pairwise
likelihood, a coarse-to-fine grid optimiser and the usual approximation for multi-step correlation forecasts. DCC with nonlinear shrinkage, a stronger
large-\(N\) benchmark, is not implemented.

**Direct estimation.** The sample (or EWMA) variance of \(a'x_t\) equals \(a'\hat\Sigma a\) for the sample (or EWMA) matrix *exactly*. A direct estimator adds
something only if its model differs, so GARCH is used. The contract's covariance block is rescaled to match the projected forecast.

## 7. Random matrix theory (`covariance/rmt.py`)

For i.i.d. unit-variance noise with \(N/T\to c\), correlation eigenvalues lie in \([(1-\sqrt c)^2,(1+\sqrt c)^2]\), plus a point mass \(1-1/c\) at zero when \(c>1\).
Uses here: counting factors, factor structure, residual cleaning, and clipping (average the bulk, then restore the unit diagonal). At \(N=10\) the edge is rough;
heavy tails and volatility clustering push noise beyond it. Eigenvalues inside the bulk may still matter economically: near-duplicate stocks produce
small, informative ones.

## 8. Kalman factor volatility (`state_space/`)

A static linear-Gaussian factor model has a constant steady-state predictive covariance, so it cannot capture changing volatility. Here the log variance
of each principal-component factor is the state:
\[h_{b+1}=\mu+\phi(h_b-\mu)+\eta_b,\qquad y_b=\log\Big(\tfrac1m\sum_{t\in b}f_t^2\Big)-\psi(\tfrac m2)+\log\tfrac m2=h_b+\varepsilon_b,\quad \mathrm{Var}(\varepsilon_b)=\psi'(\tfrac m2).\]

- The noise is log chi-square and is treated as Gaussian (quasi-likelihood). Larger blocks reduce the distortion.
- \(\phi\) and the state variance maximise the quasi-likelihood on the estimation window only; \(\mu\) is the sample mean.
- Forecasts use \(E[e^h]=\exp(\text{mean}+\tfrac12\text{var})\), averaged over the horizon.
- The covariance update is \(A\Sigma A'\) with \(A=D(I+Q(\mathrm{diag}(s)-I)Q')D^{-1}\), where \(s\) are the ratios of forecast to sample factor volatility. It is always PSD and
  leaves residual variances positive.

A nonlinear filter was not added, because the brief allows one only if the results justify it.

## 9. Ablation

All eight cells share one formula, \(A[(1-\lambda)S+\lambda F]A'\). **RMT** chooses the factor count for \(F\) by the noise edge rather than Bai-Ng. **Kalman** sets \(A\) as above rather
than \(I\). **Derivative** chooses \(\lambda\) by price loss rather than Frobenius loss. One switch changes at a time.

## 10. Simulation (`simulation/`)

Nine regimes: independent, constant correlation, sector blocks, three-factor, near-duplicate pairs, multivariate Student-t (5 degrees of freedom), time-varying factor
volatility, correlation switching, and a shock that doubles volatility and raises correlation. Train, validation, test and reference draws use separate seed
streams. Estimators receive a returns array and nothing else.

## 11. Hedging (`hedging/`)

The hedger sells one option and receives a premium. Each day it trades to the model delta, pays proportional costs, accrues interest on cash and receives dividends.
At expiry it liquidates the hedge and pays the payoff. All estimators share the path, contract, premium and cost rate. Covariances are re-estimated every 21 days from
past data. Paths have risk-neutral drift, so P&L measures hedging error rather than profit. Basket deltas use the moment-matched model for every estimator.

## 12. Protocol and inference (`evaluation/`, `experiments/pipeline.py`)

1. **Train split:** the stage-4 gate ([development_gate.md](development_gate.md)).
2. **Validation split:** choose tuning options, the derivative-specific candidate and the strongest conventional benchmark.
3. **Freeze** the hypothesis, metric, 5% threshold and tests in `protocol.json`, and record its SHA-256 and time.
4. **Test split:** evaluate once. The code refuses to write a protocol after test results exist.

The effect is the log RMSE ratio averaged with equal weight over design cells and payoffs. Replicates are resampled within cells, keeping estimators paired. The primary
claim needs a win over *both* benchmarks (intersection-union), so it needs no multiplicity correction. Secondary claims use Holm. Equivalence uses two one-sided tests
within \(\pm5\%\). A non-significant difference is never read as equality.

Intervals describe sampling noise **given the chosen mix of regimes**. A different mix would give a different average, which is why results are also shown by regime.
The historical study uses a circular block bootstrap over start dates because option lifetimes overlap.
