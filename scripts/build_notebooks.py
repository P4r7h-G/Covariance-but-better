"""Build and execute the six teaching notebooks. Usage: python scripts/build_notebooks.py [--no-execute]"""
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SETUP = """import numpy as np, pandas as pd, matplotlib.pyplot as plt
from covariancelab.config import Paths
plt.rcParams.update({"figure.figsize": (7, 3.6), "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(0)"""

NB = {}
NB["01_covariance_foundations"] = [
    ("md", """# 1. Covariance foundations

**You will see:** why a covariance matrix must be positive semidefinite, why the sample version is noisy, and why pulling it
towards a simple target can help.

*Econometrics links: Lecture 16 (conditional expectations, covariance, optimal prediction), Lectures 13-14 (consistency, LLN, CLT).
The lecture notes were not available, so these are topic pointers only.*"""),
    ("code", SETUP + "\nfrom covariancelab.covariance import static\nfrom covariancelab.simulation import simulate"),
    ("md", r"""## Sample covariance and positive semidefiniteness

With demeaned returns $x_t$, $S = \frac{1}{T-1}\sum_t x_t x_t'$. For any portfolio $a$, $a'Sa$ is that portfolio's sample variance, so
$a'Sa \ge 0$. That is exactly the definition of positive semidefinite, and it is equivalent to all eigenvalues being $\ge 0$."""),
    ("code", """sim = simulate("sector_block", 50, 126, 63, rng)
X, Sigma = sim.returns[:126], sim.true_cov(0)
S = static.sample_cov(X)
ev, ev0 = np.linalg.eigvalsh(S), np.linalg.eigvalsh(Sigma)
print("smallest eigenvalue: sample %.2e, true %.2e" % (ev[0], ev0[0]))
plt.semilogy(ev0[::-1], label="true"); plt.semilogy(ev[::-1], label="sample"); plt.legend()
plt.title("Sample eigenvalues are too spread out"); plt.xlabel("rank"); plt.show()"""),
    ("md", r"""## Bias-variance decomposition

$E\|\hat\Sigma-\Sigma\|_F^2 = \|E\hat\Sigma-\Sigma\|_F^2 + E\|\hat\Sigma-E\hat\Sigma\|_F^2$. The sample covariance has no bias and high
variance. A structured target has bias and low variance. A convex combination $(1-\lambda)S+\lambda F$ trades one for the other, and it stays
positive semidefinite when both ends are."""),
    ("code", """lams = np.linspace(0, 1, 21); reps = 200
bias, var = [], []
draws = [static.sample_cov(rng.standard_normal((126, 50)) @ np.linalg.cholesky(Sigma).T) for _ in range(reps)]
F = static.constant_corr_target(Sigma)      # population target, held fixed for a clean decomposition
for l in lams:
    E = np.array([(1-l)*s + l*F for s in draws]); m = E.mean(0)
    bias.append(((m-Sigma)**2).sum()); var.append(((E-m)**2).sum((1,2)).mean())
bias, var = np.array(bias), np.array(var)
plt.plot(lams, bias, label="squared bias"); plt.plot(lams, var, label="variance"); plt.plot(lams, bias+var, "k", label="total")
plt.xlabel("shrinkage intensity"); plt.title("Shrinkage trades variance for bias"); plt.legend(); plt.show()
print("best intensity on this grid:", lams[np.argmin(bias+var)])"""),
    ("md", r"""## An important limit

Under quadratic loss with **no restriction** on the estimator, the best predictor is the conditional mean $E[\Sigma\mid \text{data}]$,
whatever positive weights the loss uses. Derivative-specific weighting can only help because we use a restricted family (one $\lambda$),
finite samples, nonlinear pricing, or a misspecified model.

**Exercise.** Change the regime to `constant_corr`. Why does the best intensity move to 1?"""),
]
NB["02_derivatives_pricing"] = [
    ("md", """# 2. Derivatives pricing and covariance sensitivity

**You will see:** closed-form prices, a Monte Carlo check, and which covariance entries each option depends on.

*Econometrics link: Lecture 15 (Taylor expansions and the delta method).*"""),
    ("code", SETUP + """
from covariancelab.derivatives import Contract, Market, price, mc_price, sobol_normals
from covariancelab.sensitivities import price_sensitivity, fd_sensitivity, matrix_rank_directions
vol = np.array([.30, .25, .35]); R = np.array([[1,.6,.3],[.6,1,.3],[.3,.3,1]]); cov = R*np.outer(vol, vol)
mkt = Market(np.full(3, 100.), 0.03); T = 0.25"""),
    ("md", r"""## Risk-neutral valuation

An option's model value is a discounted expected payoff under a measure in which assets grow at $r-q$. The covariance used there is a
**risk-neutral input**. A covariance estimated from history is a **physical forecast**. This project assumes a known model so that the two can
be compared cleanly; it never claims that history gives a better *market* price.

Margrabe's exchange option depends on covariance only through $\sigma_1^2+\sigma_2^2-2\sigma_{12}$, the variance of the log-price ratio."""),
    ("code", """book = {"call": Contract("call", (0,), T, 100.), "exchange": Contract("exchange", (0,1), T),
        "spread, K=5": Contract("spread", (0,1), T, 5.), "worst-of, K=90": Contract("worst_of", (0,1), T, 90.),
        "basket": Contract("basket", (0,1,2), T, 100., (1/3,)*3)}
Z = sobol_normals(2**15, 3, 1)
rows = []
for k, c in book.items():
    mc = mc_price(c, mkt, cov, Z); f = price(c, mkt, cov)
    rows.append([k, f, mc.price, mc.stderr, (mc.price-f)/mc.stderr])
pd.DataFrame(rows, columns=["contract", "formula", "Monte Carlo", "std. error (iid)", "z"]).round(4)"""),
    ("md", """The basket formula is a moment-matched **approximation**, so a large z-score there is approximation error rather than noise. The research
runs price baskets by Monte Carlo with common random numbers."""),
    ("md", r"""## Covariance sensitivities

To first order $P(\hat\Sigma)-P(\Sigma)\approx \sum_{ij}G_{ij}(\hat\Sigma_{ij}-\Sigma_{ij})$. For an exchange option $G = c\,aa'$ with $a=(1,-1)$: **rank one**.
One option therefore constrains one number, never a whole matrix."""),
    ("code", """c = book["exchange"]; G = price_sensitivity(c, mkt, cov).G
num = fd_sensitivity(lambda A: price(Contract("exchange",(0,1),T), Market(np.full(2,100.),.03), A), cov[:2,:2])
print("analytical\\n", G.round(4), "\\nfinite differences that stay positive semidefinite\\n", num.round(4))
print("rank:", np.linalg.matrix_rank(G), " basket effective rank:", round(matrix_rank_directions(price_sensitivity(book["basket"], mkt, cov).G), 3))"""),
    ("md", "## How good is the first-order approximation?"),
    ("code", """err, app = [], []
for _ in range(400):
    A = np.cov(rng.multivariate_normal(np.zeros(3), cov, 60), rowvar=False)
    err.append(price(c, mkt, A)-price(c, mkt, cov)); app.append(np.sum(G*(A-cov)[:2,:2]))
plt.scatter(app, err, s=8); l = [min(app), max(app)]; plt.plot(l, l, "k", lw=.8)
plt.xlabel("first-order error"); plt.ylabel("actual price error"); plt.title("Delta method, 60-day window"); plt.show()"""),
    ("md", "**Exercise.** Repeat with a 20-day window. In which direction does the curvature push the actual error?"),
]
NB["03_derivative_specific_shrinkage"] = [
    ("md", """# 3. Derivative-specific shrinkage

**You will see:** the optimal intensity for one option, how it differs from the Frobenius one, and why it is hard to estimate.

*Econometrics links: Lectures 10-11 (constrained estimation), Lectures 8-9 (hypothesis testing).*"""),
    ("code", SETUP + """
from covariancelab.covariance import static
from covariancelab.covariance.registry import Workspace, estimate
from covariancelab.derivatives import Contract, Market
from covariancelab.optimisation import price_oracle_intensity, frobenius_oracle_intensity
from covariancelab.simulation import simulate"""),
    ("md", r"""## Derivation

Let $g$ be the fixed sensitivity vector, $S$ unbiased, $F$ fixed, $\Sigma(\lambda)=(1-\lambda)S+\lambda F$. Then

$$L(\lambda)=(1-\lambda)^2V+\lambda^2B^2,\quad V=\mathrm{Var}(g's),\ B=g'(f-\sigma)\quad\Rightarrow\quad \lambda^*=\frac{V}{V+B^2}.$$

Frobenius shrinkage uses the same formula with $V$ and $B^2$ summed over **all** entries. The two differ when the target is unusually wrong,
or unusually right, for the pair of assets that the option depends on."""),
    ("code", """n, T = 20, 252; Sigma = simulate("high_corr_pairs", n, 5, 1, rng).true_cov(0); F = static.constant_corr_target(Sigma)
def star(i, j):
    a = np.zeros(n); a[i], a[j] = 1, -1
    return price_oracle_intensity(np.outer(a, a), Sigma, F, T)
print("ORACLE Frobenius intensity          %.3f" % frobenius_oracle_intensity(Sigma, F, T))
print("ORACLE intensity, near-duplicate pair %.3f" % star(0, 1))
print("ORACLE intensity, ordinary pair       %.3f" % star(0, 2))"""),
    ("md", r"""## Why the feasible version is noisy

We never see $B$. The plug-in replaces $B^2$ with $(g'(f-s))^2$: one squared noisy number. Frobenius shrinkage averages thousands of such terms.
Shrinking a *single* quantity is the one-dimensional case in which no estimator can beat the unshrunk one everywhere."""),
    ("code", """rows = []
for r in range(150):
    s = simulate("constant_corr", n, T, 1, np.random.default_rng(r))
    w = Workspace(s.returns[:T], [Contract("exchange", (0, 1), .25)], Market(np.full(n, 100.)), 63)
    rows.append([w.lw_lambda, estimate("ds_price", w).info["lambda"][0]])
rows = np.array(rows)
plt.hist(rows, bins=20, range=(0, 1), label=["Ledoit-Wolf", "price-specific plug-in"]); plt.legend()
plt.title("Intensities when the target is exactly right (ideal = 1)"); plt.show()"""),
    ("md", """## Recorded research result

The next cell reads generated results from the sealed test."""),
    ("code", """name = next(n for n in ("research", "quick") if (Paths(n).tables/"sensitivity.csv").exists()); print("run:", name)
s = pd.read_csv(Paths(name).tables/"sensitivity.csv")
(100*s[s.cut=="regime"].pivot(index="level", columns="b", values="pct")).round(1).rename_axis(columns="% change in pricing RMSE vs")"""),
    ("md", "**Exercise.** Which regimes favour the derivative-specific rule? Relate each to the size of $B$."),
]
NB["04_random_matrix_theory"] = [
    ("md", """# 4. Random matrix theory

**You will see:** what pure noise does to eigenvalues, how clipping works, and where the theory is only a rough guide."""),
    ("code", SETUP + """
from covariancelab.covariance import rmt, static
from covariancelab.simulation import simulate"""),
    ("md", r"""## Marchenko-Pastur law

For i.i.d. unit-variance data with $N/T\to c$, sample eigenvalues fill $[(1-\sqrt c)^2,(1+\sqrt c)^2]$ even though every true eigenvalue is 1.
If $N>T$, a share $1-T/N$ of them is exactly zero."""),
    ("code", """fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for a, (n, T) in zip(ax, ((100, 400), (100, 50))):
    e = np.linalg.eigvalsh(np.corrcoef(rng.standard_normal((T, n)), rowvar=False)); lo, hi = rmt.mp_edges(n, T)
    x = np.linspace(max(lo, .02), hi, 300); a.hist(e, 40, density=True, alpha=.6); a.plot(x, rmt.mp_density(x, n, T), "r")
    a.set_title(f"N={n}, T={T}; zero eigenvalues: {(e<1e-10).sum()}")
plt.show()"""),
    ("md", """## Cleaning a correlation matrix

Keep eigenvalues above the edge, replace the rest by their average so the trace is unchanged, then rescale to a unit diagonal."""),
    ("code", """sim = simulate("factor", 50, 126, 1, rng); S = static.sample_cov(sim.returns[:126]); R, d = static.corr_from_cov(S)
R0 = static.corr_from_cov(sim.true_cov(0))[0]; C = rmt.clip_correlation(R, 126); e = np.linalg.eigvalsh(R)
print("factors in the simulator: 3 | above MP edge:", rmt.mp_factor_count(e, 126), "| Bai-Ng:", rmt.bai_ng_factor_count(e, 126))
print("Frobenius error: sample %.2f, cleaned %.2f" % (np.linalg.norm(R-R0), np.linalg.norm(C-R0)))
print("unit diagonal:", np.allclose(np.diag(C), 1), "| smallest eigenvalue:", np.linalg.eigvalsh(C)[0].round(4))"""),
    ("md", """## Where it can fail

Pairs of near-duplicate stocks create **small** eigenvalues that carry real information about exchange options. Clipping averages them away."""),
    ("code", """sim = simulate("high_corr_pairs", 50, 252, 1, np.random.default_rng(5)); R0 = static.corr_from_cov(sim.true_cov(0))[0]
R, _ = static.corr_from_cov(static.sample_cov(sim.returns[:252])); C = rmt.clip_correlation(R, 252)
i = np.arange(0, 50, 2)
pd.DataFrame({"mean pair correlation": [R0[i, i+1].mean(), R[i, i+1].mean(), C[i, i+1].mean()]}, index=["true", "sample", "clipped"]).round(3)"""),
    ("md", """A small error in a correlation near 0.9 is a large error in $1-\\rho$, which is what an exchange option depends on.

**Exercise.** Repeat with `sector_block`. Is the damage smaller, and why?"""),
]
NB["05_kalman_filtering"] = [
    ("md", """# 5. Kalman filtering of latent volatility

**You will see:** the filter equations, why a log transform is used, and how it compares with EWMA.

*Econometrics links: Lectures 10-11 (likelihood, gradients, constrained estimation), Lecture 16 (optimal prediction).*"""),
    ("code", SETUP + "\nfrom covariancelab.state_space import *"),
    ("md", r"""## Why not a static factor model?

A linear-Gaussian factor model with constant noise has a predictive covariance that converges to a constant. It cannot produce time-varying
volatility. We instead make the **log variance** itself the hidden state:

$$h_{b+1}=\mu+\phi(h_b-\mu)+\eta_b,\qquad y_b=\log\Big(\tfrac1m\sum_{t\in b}f_t^2\Big)-\big[\psi(\tfrac m2)-\log\tfrac m2\big]=h_b+\varepsilon_b .$$

$\varepsilon_b$ has mean 0 and known variance $\psi'(m/2)$. It is log chi-square, not normal, so this is a **quasi**-likelihood."""),
    ("code", """from scipy.stats import skew
for m in (1, 5, 10):
    y, r = block_log_variance(rng.standard_normal(200_000), m)
    print(f"m={m:2d}: noise variance theory {r:.3f}, simulated {y.var():.3f}, skewness {skew(y):.2f}")"""),
    ("md", r"""## Predict and update

Predict: $x^-=\phi x,\ P^-=\phi^2P+q$. Update: $K=P^-/(P^-+r)$, $x=x^-+K(y-x^-)$, $P=(1-K)P^-$. The gain $K$ is the weight on new data."""),
    ("code", """B, phi, sd = 300, .9, .7; h = np.zeros(B)
for t in range(1, B): h[t] = phi*h[t-1] + rng.normal(0, sd*np.sqrt(1-phi**2))
f = (rng.standard_normal((B, 5))*np.exp(h/2)[:, None]).ravel()
y, r = block_log_variance(f, 5); p = fit_logvar_model(y, r); o = logvar_filter(y, p)
s, ew = 1., []
for x in f: s = .94*s + .06*x*x; ew.append(s)
ew = np.log(np.array(ew)[4::5])
plt.plot(y, ".", c="0.75", label="observations"); plt.plot(h, "k", label="true"); plt.plot(o["h"], label="Kalman"); plt.plot(ew, lw=.8, label="EWMA")
plt.legend(ncol=4, fontsize=8); plt.title("Latent log variance"); plt.show()
rm = lambda a: np.sqrt(np.mean((a-h)**2)).round(3)
print("RMSE: observations", rm(y), "| EWMA", rm(ew), "| Kalman", rm(o["h"])); print({k: round(v, 3) for k, v in p.items()})"""),
    ("md", r"""## Back from logs

$E[e^{h}]=\exp(\text{mean}+\tfrac12\text{variance})$. Dropping the variance term biases variance forecasts downwards.

## The catch: short windows

A 252-day window has only 50 five-day observations. The next cell shows how uncertain the estimated persistence is."""),
    ("code", """est = []
for i in range(300):
    g = np.random.default_rng(i); h = np.zeros(50)
    for t in range(1, 50): h[t] = .9*h[t-1] + g.normal(0, .7*np.sqrt(1-.81))
    y, r = block_log_variance((g.standard_normal((50, 5))*np.exp(h/2)[:, None]).ravel(), 5); est.append(fit_logvar_model(y, r)["phi"])
plt.hist(est, 25); plt.axvline(.9, c="r"); plt.title("Estimated persistence from 50 observations (true 0.9)"); plt.show()"""),
    ("md", "**Exercise.** Increase the 50 observations to 500. How much does the spread shrink?"),
]
NB["06_research_results"] = [
    ("md", """# 6. Research results

Every number here is read from generated files in `results/`. Nothing is typed in by hand."""),
    ("code", SETUP + """
from IPython.display import Image, display
import json
name = next(n for n in ("research", "quick") if (Paths(n).tables/"primary.csv").exists()); P = Paths(name)
t = lambda n: pd.read_csv(P.tables/f"{n}.csv"); a = json.loads((P.meta/"analysis.json").read_text()); prot = json.loads((P.meta/"protocol.json").read_text())
fmt = lambda d: d.assign(**{c: (100*d[c]).round(1) for c in ("pct", "pct_lo", "pct_hi")})
print("run:", name, "| protocol sealed:", prot["frozen_utc"], "| sha256", a["protocol_sha256"][:16])
print(prot["primary_hypothesis"]); print("Verdict:", a["primary_verdict"])"""),
    ("md", "## Primary comparisons (percent change in pricing RMSE, negative is better)"),
    ("code", """fmt(t("primary"))[["a", "b", "pct", "pct_lo", "pct_hi", "p_improve", "p_practical"]].round(4)"""),
    ("code", """display(Image(str(P.figures/"primary_by_regime.png"), width=900))"""),
    ("md", "## Secondary hypotheses, Holm-adjusted"),
    ("code", """fmt(t("secondary"))[["id", "claim", "pct", "pct_lo", "pct_hi", "p_holm", "outcome"]].round(4)"""),
    ("md", "## All estimators, and the ablation"),
    ("code", """display(Image(str(P.figures/"all_estimators.png"), width=720)); display(Image(str(P.figures/"ablation.png"), width=900))"""),
    ("md", "## Do pricing gains become hedging gains?"),
    ("code", """display(Image(str(P.figures/"pricing_vs_hedging.png"), width=560)); display(Image(str(P.figures/"hedging_comparison.png"), width=680))
print("rank correlation across estimators:", round(a["pricing_hedging_rank_correlation"], 2))"""),
    ("md", "## Exploratory: what explains the gain?"),
    ("code", """display(t("explanation_regressions").round(3)); display(Image(str(P.figures/"explanation.png"), width=820))"""),
    ("md", """See `reports/research_report.md` for interpretation and `reports/limitations.md` for what these results do not show.

**Exercise.** Using `sensitivity.csv`, find the regime whose removal changes the pooled result most."""),
]


def main():
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in NB.items():
        nb = nbf.v4.new_notebook(metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
        nb.cells = [(nbf.v4.new_markdown_cell if k == "md" else nbf.v4.new_code_cell)(s) for k, s in cells]
        for i, c in enumerate(nb.cells):
            c["id"] = f"{name[:2]}-{i:02d}"
        if "--no-execute" not in sys.argv:
            NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
        nbf.write(nb, out / f"{name}.ipynb")
        print("built", name, flush=True)


if __name__ == "__main__":
    main()
