<!-- Generated from reports/templates/two_page_summary.md. -->
# Should you estimate covariance differently for each option?

*A two-page summary for quantitative traders. All prices are model prices for synthetic contracts. This is not a trading strategy.*

## The question

Multi-asset options depend on a covariance matrix that must be estimated from noisy data. Standard methods try to get the *whole matrix* roughly right. But an option to exchange stock A for stock B depends on one number: the variance of the A/B price ratio. Would it be better to tune the estimate to the option?

## The idea

Shrinkage blends the noisy sample covariance with a simple target. The blend weight \(\lambda\) is normally chosen to minimise error across the whole matrix. Here it is chosen to minimise error in the direction the option cares about:

\[\lambda^* = \frac{\text{noise}}{\text{noise} + (\text{target error})^2}\quad\text{measured along the option's covariance sensitivity.}\]

If the target is badly wrong for A and B, shrink less. If it is about right, shrink more.

## The test

- Nine simulated markets, 10 to 100 stocks, a 252-day window and 200 simulations per setting. The true covariance is known.
- Exchange, spread and basket options, daily delta hedging and transaction costs.
- The hypothesis, benchmark and 5% threshold were fixed before the test data were generated.
- To pass, the method had to beat both Ledoit-Wolf shrinkage and the strongest conventional method on separate validation data, DCC-GARCH.

## What happened

| Change in error (negative is better) | vs Ledoit-Wolf | vs DCC-GARCH |
| --- | --- | --- |
| Pricing | -9.0% (95% CI -9.2% to -8.8%) | -4.5% (95% CI -4.9% to -4.1%) |
| Hedging, no costs | -1.9% (95% CI -2.2% to -1.6%) | +1.5% (95% CI +1.0% to +1.9%) |

**Verdict: "small".** The pricing gain is statistically clear, but against DCC-GARCH it falls short of the 5% threshold.

![By regime](../results/figures/research/primary_by_regime.png)

**1. The average hides opposite results.** With near-duplicate stocks, pricing error fell by 51% against Ledoit-Wolf, because an average-correlation target is badly wrong for two almost identical stocks. When that target was right, the method was 2.1% worse. Without the near-duplicate regime, the pooled gain is only 1.8%.

**2. It adds little to a better target.** With a factor-model target, option-specific weighting improved average pricing by just 0.4%: a large gain with near-duplicates was cancelled by a large loss with independent stocks. Choosing the number of factors with random matrix theory did more (3.2%), again mostly because of near-duplicates.

**3. Stacking methods did not pay.** Combining random matrix theory, a Kalman volatility filter and option weighting was 2.9% *worse* than random matrix theory alone.

**4. Better pricing did not give better hedging.** Against DCC-GARCH the method priced better and hedged worse. It lost most in the shock regime (+12.5% hedging error), where the method has no way to react to new volatility.

**5. Costs removed the hedging gain.** The advantage over Ledoit-Wolf went from -1.9% with no costs to -0.5% at 5 basis points and +0.5% at 10, with daily rebalancing.

**6. Real returns did not confirm it.** On 49 large US stocks from 2020 to 2026, no comparison survived correction for multiple tests. Five start dates produced 44% of the squared pricing error, so the sample is less informative than its length suggests.

## Practical reading

| Situation | Sensible default from these tests |
| --- | --- |
| Pairs in the same sector or near-duplicates | Do **not** use constant-correlation shrinkage. Option-specific weighting works; so does the plain sample estimate |
| Broad, equal-weight baskets | The shrinkage weight hardly matters |
| Volatility or correlation is moving | Use a dynamic model such as DCC-GARCH, or model the option's own variance directly |
| One option, no need for a full matrix | Direct GARCH on the price ratio: within a few percent of DCC-GARCH and simpler |
| Many options that must share one matrix | Shrinkage toward a factor target, with the factor count from random matrix theory |

## Main caveats

The averages depend on the mix of simulated markets. The pricing model is assumed to be correct. Contracts are synthetic, and the historical stocks were chosen with hindsight. Details are in [limitations.md](limitations.md) and [research_report.md](research_report.md).
