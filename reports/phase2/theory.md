# Phase II theory: what shrinkage does to an option on two similar assets

Every closed-form formula and algebraic identity here is verified numerically in `tests/test_phase2_theory.py`.
The implementation is in `src/covariancelab/phase2/theory.py`. This document contains derivations only; empirical and
simulation findings are reported separately.

## 1. The option depends on one scalar projection

An exchange option pays \((S_1 - S_2)^+\) at maturity \(\tau\). Under lognormal dynamics, its Margrabe price depends on
the asset covariance matrix \(\Sigma\) only through the variance of the log price ratio, a rank-one projection along
\(a = (1, -1, 0, \dots, 0)'\):

\[
v = a'\Sigma a = \sigma_1^2 + \sigma_2^2 - 2\rho\sigma_1\sigma_2 = (\sigma_1 - \sigma_2)^2 + 2\sigma_1\sigma_2(1 - \rho).
\]

Differentiating at fixed volatilities gives \(\partial v / \partial \rho = -2\sigma_1\sigma_2\), so the log-variance
semi-elasticity with respect to correlation is

\[
\frac{\partial \log v}{\partial \rho} = -\frac{2\sigma_1\sigma_2}{(\sigma_1 - \sigma_2)^2 + 2\sigma_1\sigma_2(1 - \rho)}.
\]

- **Equal volatilities (\(\sigma_1 = \sigma_2\)):** the semi-elasticity simplifies to \(-1/(1 - \rho)\), which diverges
  as \(\rho \to 1\). At \(\rho = 0.99\), a 0.01 correlation error changes \(v\) by 100%.
- **Unequal volatilities (\(\sigma_1 \ne \sigma_2\)):** \(v \to (\sigma_1 - \sigma_2)^2 > 0\) as \(\rho \to 1\), so
  the semi-elasticity remains bounded at \(-2\sigma_1\sigma_2 / (\sigma_1 - \sigma_2)^2\).

Under squared-error loss on a full covariance matrix, the Bayes-optimal predictor is the conditional expectation
\(\mathbb{E}[\Sigma \mid \mathcal{F}_t]\), and any fixed positive-definite weighting matrix leaves that optimum
unchanged. Because the exchange option puts rank-one weight \(aa'\) on \(\Sigma\), the optimal matrix predictor is no
longer unique: any matrix \(\hat\Sigma\) sharing the same scalar projection \(a'\hat\Sigma a\) achieves the exact same
spread variance and option price. By the conditional-expectation orthogonality property, if \(\hat v\) is a
well-calibrated conditional forecast of \(v\) (or \(\log \hat v\) of \(\log v\)), its forecast error \(u\) must satisfy
\(\mathbb{E}[h(X_t)\,u] = 0\) for every measurable function \(h(X_t)\) of information known at the forecast date
(such as the shrinkage target gap, recent spread variance, or peer-pair variance); predictable errors signal omitted
structure.

## 2. Shrinkage bias and the exact bias-variance decomposition

For any scalar target \(\theta\) (either \(v\) or the option price \(C\)) with finite second moments, the mean squared
error decomposes exactly as

\[
\operatorname{MSE}(\hat\theta) = \operatorname{Var}(\hat\theta) + \bigl(\mathbb{E}[\hat\theta] - \theta\bigr)^2.
\]

Linear covariance shrinkage toward a structured target \(F\) with fixed intensity \(\lambda \in [0, 1]\),
\(\hat\Sigma(\lambda) = (1-\lambda)S + \lambda F\), acts like ridge regularization: as \(\lambda\) increases,
estimation variance falls while bias rises. In practice, however, feasible shrinkage estimators compute \(\hat\lambda\)
from the same sample \(S\), making \(\hat\lambda\) random; fixed-penalty formulas then cease to hold exactly, and the
finite-sample bias-variance split must be measured by simulation.

Shrinking the pair's correlation toward \(\bar\rho\) with fixed intensity \(\lambda\) (holding volatilities fixed) shifts
\(v\) by exactly \(\Delta v = 2\lambda(\rho - \bar\rho)\sigma_1\sigma_2\). In relative terms:

\[
\frac{\Delta v}{v}
= \frac{2\lambda(\rho - \bar\rho)\sigma_1\sigma_2}{(\sigma_1 - \sigma_2)^2 + 2\sigma_1\sigma_2(1 - \rho)}
\;\overset{\sigma_1 = \sigma_2}{=}\; \frac{\lambda(\rho - \bar\rho)}{1 - \rho}.
\]

Four structural consequences follow immediately:

1. **Relative variance error diverges only when volatilities are equal.** When \(\sigma_1 \ne \sigma_2\), it is bounded
   as \(\rho \to 1\) by \(2\lambda(1 - \bar\rho)\sigma_1\sigma_2 / (\sigma_1 - \sigma_2)^2\). That bound is finite
   yet can still be huge: for \(\sigma_1 = 20\%\), \(\sigma_2 = 30\%\), \(\lambda = 0.25\), and \(\bar\rho = 0.35\),
   it reaches \(+195\%\).
2. **Absolute price error stays bounded while relative price error diverges.** At the money with equal volatilities,
   \(C(v) \approx S\sqrt{v\tau / (2\pi)}\), so
   \(\Delta C \approx S\bigl(\sqrt{(v + \Delta v)\tau} - \sqrt{v\tau}\bigr)/\sqrt{2\pi}\). This rises monotonically
   with \(\rho\) toward the finite ceiling \(S\sqrt{\Delta v\,\tau / (2\pi)}\), whereas \(\Delta C / C \to \infty\).
   Reporting percentages alone would overstate economic size at \(\rho = 0.999\); both basis points of spot and
   percentages are therefore always reported together.
3. **Matrix-level shrinkage cannot see the damage.** Constant-correlation Ledoit-Wolf chooses \(\hat\lambda\) to
   minimise Frobenius error summed over all \(N^2\) entries. The focal pair contributes
   \(2(\rho - \bar\rho)^2\sigma_1^2\sigma_2^2\) to that loss, which remains bounded as \(1 - \rho \to 0\). Imposing the
   constant-correlation restriction reduces variance across the matrix at the expense of a false restriction on the
   pair—and the relative cost of that false restriction grows without limit as \(\rho \to 1\).
4. **The failure requires a multi-asset universe.** With \(N = 2\), the constant-correlation target equals the sample
   covariance matrix identically, so constant-correlation shrinkage does nothing.

## 3. Why sampling error is not amplified by \(\rho \to 1\), while shrinkage bias is

It is tempting to conclude from \(\partial\log v / \partial\rho = -1/(1-\rho)\) that any small error in correlation
wrecks spread-variance estimation near \(\rho = 1\). That conclusion is **false for sampling error** and **true only for
errors that do not vanish with \(1 - \rho\)**.

Under i.i.d. bivariate Gaussian returns, the asymptotic standard error of the sample correlation \(\hat\rho\) is
\((1 - \rho^2)/\sqrt{T} \approx 2(1 - \rho)/\sqrt{T}\) as \(\rho \to 1\). Multiplying by the elasticity \(-1/(1-\rho)\)
cancels the factor \((1 - \rho)\) completely. In finite samples the cancellation is exact: because \(r_{1t} - r_{2t}\) is
a univariate Gaussian series with variance \(v\), \((T - 1)\hat v / v \sim \chi^2_{T-1}\), giving

\[
\frac{\operatorname{Var}(\hat v)}{v^2} = \frac{2}{T - 1} \qquad \text{for every } \rho \in (-1, 1).
\]

With \(T = 252\) daily observations, the relative sampling standard error is \(\sqrt{2/251} \approx 8.9\%\) at
\(\rho = 0.50\) and identically \(8.9\%\) at \(\rho = 0.999\). For exponentially weighted moving average (EWMA) weights
with decay \(\delta\), \(\operatorname{Var}(\hat v)/v^2 = 2\sum_{t=1}^T w_t^2 \to 2(1-\delta)/(1+\delta)\) (about
\(25\%\) relative standard error at \(\delta = 0.94\)), again completely independent of \(\rho\).

Under heavy-tailed i.i.d. returns with kurtosis \(\kappa < \infty\), the asymptotic relative variance becomes

\[
\frac{\operatorname{Var}(\hat v)}{v^2} \approx \frac{\kappa - 1}{T},
\]

which reduces to \(2/T\) when \(\kappa = 3\) (Gaussian) and still has no dependence on \(\rho\) within any elliptical or
common-scale-mixture family. Volatility clustering raises the variance further via serial dependence in squared spread
returns, but again not through \(\rho\) when volatility scales the pair jointly.

By contrast, any error in \(\hat\rho\) that does **not** scale with \(1 - \rho\)—such as shrinkage bias
\(\lambda(\rho - \bar\rho)\), an omitted factor in PCA, or asynchronous closing times across exchanges—does not cancel
the elasticity and explodes as \(\rho \to 1\). High correlation is therefore a failure mode of **shrinkage and
misspecified restrictions**, not of **unshrunk spread estimation**.

## 4. Why direct spread estimation is nearly unbeatable on a single pair

Consider estimating \(v\) from \(T\) i.i.d. bivariate Gaussian observations \((r_{1t}, r_{2t})\) of a single pair:

1. **Invariance of maximum likelihood.** By the invariance property of MLE, the induced MLE of \(v = a'\Sigma a\) from
   the bivariate sample covariance matrix \(\hat\Sigma_{\text{MLE}}\) is \(a'\hat\Sigma_{\text{MLE}} a\), which is
   algebraically identical to the univariate MLE of the spread series \(r_{1t} - r_{2t}\).
2. **Independence of sum and difference.** When \(\sigma_1 = \sigma_2\), \(\operatorname{Cov}(r_1 - r_2, r_1 + r_2) =
   \sigma_1^2 - \sigma_2^2 = 0\), so under bivariate normality the sum \(r_1 + r_2\) is independent of \(r_1 - r_2\) and
   carries zero Fisher information about \(v\).
3. **Cramér-Rao bound even with known marginal volatilities.** Suppose an oracle reveals the exact marginal volatilities
   \(\sigma_1 = \sigma_2 = \sigma\), leaving only \(\rho\) unknown. The bivariate normal Fisher information for \(\rho\)
   is \(I(\rho) = (1 + \rho^2)/(1 - \rho^2)^2\) per observation. Since \(v = 2\sigma^2(1 - \rho)\) has
   \(dv/d\rho = -2\sigma^2\), the Cramér-Rao lower bound for the relative variance of any unbiased estimator of \(v\) is

\[
\frac{\operatorname{CRLB}(v)}{v^2} = \frac{(1 + \rho)^2}{(1 + \rho^2)\,T},
\qquad
\frac{\operatorname{CRLB}(v)/v^2}{2/T} = \frac{(1 + \rho)^2}{2(1 + \rho^2)}.
\]

Evaluating this ratio gives \(0.900\) at \(\rho = 0.50\), \(0.9972\) at \(\rho = 0.90\), and \(0.99997\) at
\(\rho = 0.99\), converging to \(1\) as \(\rho \to 1\). Even knowing both individual volatilities with certainty yields
less than \(0.3\%\) variance reduction at \(\rho = 0.90\) and essentially zero at \(\rho = 0.99\).

The Cramér-Rao bound restricts only unbiased estimators; a biased estimator can still attain lower MSE. For one contract
and one linear target \(F\), derivative-specific linear shrinkage collapses identically to scalar shrinkage of \(\hat v\)
toward \(v_F = a'Fa\):

\[
a'\bigl[(1 - \lambda)S + \lambda F\bigr]a = (1 - \lambda)\hat v + \lambda v_F.
\]

With sampling variance \(V = \operatorname{Var}(\hat v)\) and fixed target bias \(B = v_F - v\), the oracle intensity
minimising MSE is

\[
\lambda^* = \frac{V}{V + B^2}, \qquad \frac{\operatorname{MSE}(\lambda^*)}{\operatorname{MSE}(\hat v)} = \frac{B^2}{V + B^2}.
\]

The maximum possible gain \(V / (V + B^2)\) vanishes once \(|B|\) exceeds a few standard errors—and for near-duplicates
under a constant-correlation target, \(|B|/\sqrt{V}\) is in the tens or hundreds. Worse, in practice \(\lambda\) must be
estimated from the same noisy \(\hat v\), where the one-dimensional Stein phenomenon implies no uniform MSE improvement
over \(\hat v\) toward a single fixed target. Consequently, beating direct spread estimation near \(\rho \to 1\) requires
genuine outside information: either **cross-sectional pooling across genuinely similar pairs** or **time-series dynamics**
when spread variance evolves over time. Beating Ledoit-Wolf is therefore a weak test; beating the strongest **direct**
spread estimator is the substantive test.

## 5. Algebraic identities among benchmarks

With \(a = (1, -1, 0, \dots, 0)'\), projecting the full sample covariance matrix onto \(a\) equals the univariate sample
variance of the spread \(r_1 - r_2\) whenever both demean and divide by \(T - 1\) identically. Likewise, projecting the
EWMA covariance matrix onto \(a\) equals the univariate EWMA variance of \(r_1 - r_2\) for the same decay \(\delta\) and
zero-mean convention:

| Matrix estimator | Direct spread estimator | Relationship |
| --- | --- | --- |
| Sample covariance (\(a'Sa\)) | Direct sample spread variance | Algebraically identical |
| EWMA covariance (\(a'\hat\Sigma_{\text{EWMA}}(\delta)a\)) | Direct EWMA spread variance (same \(\delta\)) | Algebraically identical |
| Linear shrinkage \(a'[(1-\lambda)S + \lambda F]a\) | Scalar shrinkage \((1-\lambda)\hat v + \lambda v_F\) | Algebraically identical |
| DCC-GARCH | Direct univariate GARCH on \(r_1 - r_2\) | Genuinely different models |

Identical pairs constitute one piece of evidence, not two, and are explicitly tagged as duplicates in every table and
chart.

## 6. Why first-order Taylor fails near \(\rho \to 1\), and price bias-variance

Let \(C(v)\) be the exact Margrabe price as a function of spread variance \(v\), with total variance \(w = v\tau\).
Differentiating \(C\) twice gives \(C''(v) \propto d_1 d_2 - 1\): the option price is **concave** in \(v\) whenever
\(d_1 d_2 < 1\) (roughly within one standard deviation of the money) and **convex** further out of the money.

For **small** variance errors (\(|\hat v - v|/v \ll 1\)) with bias \(b = \mathbb{E}[\hat v] - v\) and variance
\(V = \operatorname{Var}(\hat v)\), a second-order Taylor / delta-method expansion yields

\[
\mathbb{E}[C(\hat v)] - C(v) \approx C'(v)\,b + \tfrac{1}{2}C''(v)(V + b^2), \qquad
\operatorname{Var}\bigl(C(\hat v)\bigr) \approx C'(v)^2 V.
\]

By Jensen's inequality, an unbiased variance estimator (\(b = 0\)) still produces a downward-biased at-the-money option
price: since \(C(v) \propto \sqrt{v}\) at the money, the relative price bias is \(-V/(8v^2) = -1/(4(T-1)) \approx -0.1\%\)
for \(T = 252\), negligible relative to shrinkage bias. Similarly, when averaging or filtering in log-variance space,
\(\log v \sim \mathcal{N}(\mu, s^2)\) implies \(\mathbb{E}[v] = \exp(\mu + \tfrac{1}{2}s^2)\), requiring the
half-variance retransformation correction (as in the Kalman filter forecast), and under squared-error pricing loss the
Bayes-optimal price is \(\mathbb{E}[C(v)\mid\mathcal{F}_t]\), not \(C(\mathbb{E}[v\mid\mathcal{F}_t])\).

Crucially, however, the standard delta method requires \(\sqrt{T}\)-asymptotic normality, differentiability with
\(C'(v) \ne 0\), and estimation errors that shrink to zero. **For linear shrinkage near \(\rho \to 1\), first-order Taylor
approximations break down severely** because \(\Delta v / v\) is \(O(1/(1-\rho))\), not small. At the money with
\(\sigma_1 = \sigma_2 = 0.25\), \(\tau = 0.25\), \(\lambda = 0.10\), and \(\bar\rho = 0.30\):

| \(\rho\) | Relative variance error \(\Delta v / v\) | Naive first-order price error \(\tfrac{1}{2}\Delta v/v\) | Square-root rule \(\sqrt{1 + \Delta v/v} - 1\) | Exact Margrabe relative error |
| --- | --- | --- | --- | --- |
| 0.90 | +60% | +30% | +26.5% | +26.5% |
| 0.95 | +130% | +65% | +51.7% | +51.6% |
| 0.99 | +690% | +345% | +181.1% | +181.0% |
| 0.999 | +6,990% | +3,495% | +742.0% | +741.8% |

First-order price MSE formulas (\(g'\Omega g + (g'b)^2\)) overstate shrinkage price error by nearly a factor of five at
\(\rho = 0.999\) and must never be extrapolated to large shrinkage biases. Working in log-variance
(\(\Delta\log C \approx \tfrac{1}{2}\Delta\log v\) at the money) and evaluating the **exact Margrabe formula** avoids
this distortion completely. For nonzero-strike spread options \((S_1 - S_2 - K)^+\), the conditional Black integrand
develops an increasingly sharp transition layer of width \(O(\sqrt{1 - \rho^2})\) around the exercise root(s) \(z^*\)
of \(\log F_1(z) = \log(X_2(z) + K)\); fixed-grid quadrature fails near \(\rho \to 1\), so Phase II implements
kink-split composite Gauss–Legendre quadrature (`phase2/pricing.py`) anchored at every root and transition bracket.

## 7. Realised-variance noise, law of total variance, and valid inference

In dynamic regimes and on real return data, the future average variance \(v_{\text{fut}}\) over a 63-day option life is
itself random. By the law of total variance, forecast MSE splits into reducible estimation/forecast error plus
irreducible innovation variance over the option's life. Even an oracle knowing the exact constant true variance \(v\)
faces realised-variance sampling noise of relative standard deviation \(\sqrt{2/63} \approx 17.8\%\) over 63 trading
days—a reminder that a statistically sound variance forecast can still miss a single realised path substantially.

Furthermore, several classical asymptotic approximations fail in this setting:

- **Overlapping horizons, bootstrap consistency, and dispersion.** On real data with contract starts spaced every 21
  sessions, 63-session option lives overlap across 3 starts and 252-session estimation windows overlap across 12 starts.
  Treating contract dates as i.i.d. understates standard errors severely; real-data inference therefore uses moving-block
  bootstrap over start dates with primary block length 12 (covering shared estimation windows) alongside 6 and 15,
  resampling all pairs on a date jointly. Confidence intervals and \(p\)-values always invert the exact same percentile
  bootstrap distribution, and pooled CIs are always accompanied by per-structure, per-regime, per-category, and
  per-pair / leave-one-out dispersion.
- **Estimated intensities, boundary parameters, and model selection.** Classical Wald, likelihood-ratio, and Lagrange
  multiplier tests (ordered \(W \ge \text{LR} \ge \text{LM}\) under regular interior nulls) and standard \(t\)/\(F\)/\(\chi^2\)
  limits fail when shrinkage intensities or GARCH parameters hit boundary constraints (0 or 1) or when an estimator is
  selected from the same sample. Simulation inference therefore freezes selection on validation data and resamples whole
  independent replicates on confirmation data.
- **Non-random-walk spreads on real near-duplicates.** When two securities track the exact same underlying cash flows
  (e.g., two S&P 500 ETFs or dual listings), daily spread changes are dominated by mean-reverting microstructure and
  tracking noise rather than Brownian diffusion: the 21-day variance ratio \(\operatorname{Var}(x_t)/[\operatorname{Var}(\sum_{j=0}^{20}x_{t-j})/21]\)
  lies between 4 and 22 instead of near 1. Scaling daily variance up to 63 days then overprices options for *every*
  estimator—a violation of the diffusion pricing model, not evidence about shrinkage.

## 8. Why better pricing need not mean better hedging

Let \(e = \log(\hat v / v)\) be the log-variance error and suppose an at-the-money exchange option is delta-hedged \(n\)
times over maturity \(\tau\).

- **Price error is first order:** \(\Delta C / C \approx e / 2\).
- **Delta error is first order:** \(\Delta\delta \approx -\tfrac{1}{2}\varphi(d)\,d\,e\), which vanishes at the money
  (\(d = 0\)) and has magnitude at most about \(0.12\,|e|\).
- **Hedging P&L error is second order.** The cumulative P&L error from hedging with the wrong delta is
  \(\int \Delta\delta\,dX\), which has mean zero when the assets earn the financing rate and adds to discrete-hedging
  variance in quadrature.

Integrating squared delta error along an at-the-money path produces the elementary integral
\(\int_0^1 u\sqrt{1-u}\,(1+u)^{-3/2}\,du = \pi - 3\), yielding

\[
\underbrace{\frac{S^2 v \tau}{8n}}_{\text{discrete rebalancing } (n \text{ times})}
\;+\;
\underbrace{\frac{S^2 v \tau\, e^2 (\pi - 3)}{8\pi}}_{\text{wrong variance}}
\quad\Longrightarrow\quad
\boxed{\frac{\operatorname{RMSE}(\hat v)}{\operatorname{RMSE}(v)} \approx \sqrt{1 + \frac{\pi - 3}{\pi}\,n\,e^2}}.
\]

This inflation ratio is free of \(\rho\), \(v\), and \(\tau\). With daily hedging over \(n = 63\) sessions:

| RMS error in \(\log v\) | Approximate ATM price error | Hedging RMSE inflation |
| --- | --- | --- |
| 9% (sample, \(T = 252\)) | 4.5% | 1.1% |
| 25% (EWMA \(\delta = 0.94\)) | 13% | 8.5% |
| 100% | large | 96% |

Reducing variance RMS error from 10% to 9% cuts pricing error by 10% but reduces daily hedging RMSE by only about 0.3%.
Modest variance-estimation improvements therefore vanish into discrete-rebalancing noise when hedging, whereas massive
shrinkage biases near \(\rho \to 1\) damage both pricing and hedging. The formula assumes a common option premium,
constant variance over the contract life, assets earning the financing rate, and small \(e\); for very large \(e\) it
understates mis-hedging damage.
