# Mathematical foundations

## Derivative-specific loss

Let \(\theta\) collect the unique covariance parameters, \(\widehat\theta=\theta+e\), and let \(g=\nabla V(\theta)\) be the derivative's price sensitivity. A first-order expansion gives

\[
V(\widehat\theta)-V(\theta)\approx g^\top e.
\]

If the estimation error has mean \(b\) and covariance \(\Omega\), the delta-method approximation to mean squared price error is

\[
E[(g^\top e)^2]\approx g^\top\Omega g+(g^\top b)^2.
\]

Frobenius loss is \(E\| \widehat\Sigma-\Sigma\|_F^2\). It weights every matrix entry equally. The price loss weights the directions in \(gg^\top\). For one contract that matrix has rank one, so it cannot identify a full covariance matrix by itself.

These losses can disagree inside a restricted family, such as shrinkage toward a fixed target. They do not change the unrestricted squared-loss optimum. With no restriction on the estimator, the best forecast of a random payoff input remains the conditional expectation given the information set.

## Spread variance

For two assets,

\[
v=\sigma_1^2+\sigma_2^2-2\rho\sigma_1\sigma_2.
\]

If \(\sigma_1=\sigma_2=\sigma\), then \(v=2\sigma^2(1-\rho)\). The eigenvalues of the covariance matrix are \(\sigma^2(1+\rho)\) and \(\sigma^2(1-\rho)\). The spread variance is twice the smaller eigenvalue.

Also,

\[
\frac{\partial\log v}{\partial\rho}=-\frac{1}{1-\rho}
\]

when the volatilities are equal. A correlation error that would be harmless at \(\rho=0.5\) becomes a large relative error in \(v\) when \(\rho\) is close to 1. Constant-correlation shrinkage creates exactly that kind of error when the true correlation is far above the target.

Under the Margrabe model, the exchange-option price depends on the covariance only through \(v\). Estimating \(v\) directly is therefore sufficient for that price. It does not recover the rest of the covariance matrix, and it is not a claim about market prices.

## Adaptive selection

Let \(X\) be information available when the forecast is made, and let \(L_j\) be the future loss of estimator \(j\). The conditional expectation \(E[L_j\mid X]\) is the squared-loss optimal prediction of that loss. A selector estimates

\[
\widehat L_j(X)\approx E[L_j\mid X]
\]

and chooses

\[
M^*(X)=\arg\min_j\widehat L_j(X).
\]

Phase III fitted that prediction with ridge regression. The hindsight oracle chooses the estimator with the lowest realised loss on the same path. It uses the outcome, so it is an upper bound, not a strategy.

## What was studied independently

| Topic | Why it was used | What the experiments showed |
| --- | --- | --- |
| Margrabe pricing | Closed-form exchange-option values | Used as the Phase II pricing model. Not a market-price result. |
| Risk-neutral valuation | Separates pricing from physical forecasting | Historical covariance was not treated as a market price. |
| Greeks and delta hedging | Connect covariance error to hedge positions | Phase I pricing gains did not become better hedges against DCC-GARCH. |
| Random matrix theory | Eigenvalue cleaning and factor counts | Useful as a component in places; the full pipeline did not beat its best part. |
| Ledoit-Wolf shrinkage | Standard covariance benchmark | Constant-correlation shrinkage was the weak benchmark in Phase II. Nonlinear shrinkage was much less distorted. |
| GARCH and DCC-GARCH | Dynamic variance and correlation | Direct GARCH was the strongest fixed Phase III estimator. |
| Kalman filtering | Latent volatility | Did not justify a central role after Phase I. |
| Singular value decomposition | Economic dimension of a book | Ranks were measured. Pricing non-inferiority was not established. |
| Forecast selection | Phase III decision rule | A small variance-forecast gain, below a confirmed 5% threshold. |
