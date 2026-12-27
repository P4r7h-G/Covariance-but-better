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

- Nine simulated markets, 10 to 100 stocks, a 252-day window and {{ RUN['replications'] }} simulations per setting. The true covariance is known.
- Exchange, spread and basket options, daily delta hedging and transaction costs.
- The hypothesis, benchmark and 5% threshold were fixed before the test data were generated.
- To pass, the method had to beat both Ledoit-Wolf shrinkage and the strongest conventional method on separate validation data, DCC-GARCH.

## What happened

| Change in error (negative is better) | vs Ledoit-Wolf | vs DCC-GARCH |
| --- | --- | --- |
| Pricing | {{ ci(prim('P1')) }} | {{ ci(prim('P2')) }} |
| Hedging, no costs | {{ ci(sec('S10')) }} | {{ ci(sec('S11')) }} |

**Verdict: "{{ A['primary_verdict'] }}".** The pricing gain is statistically clear, but against DCC-GARCH it falls short of the 5% threshold.

![By regime](../results/figures/research/primary_by_regime.png)

**1. The average hides opposite results.** With near-duplicate stocks, pricing error fell by {{ pct(-sens('regime','high_corr_pairs','lw_cc')['pct'], 0)[1:] }} against Ledoit-Wolf, because an average-correlation target is badly wrong for two almost identical stocks. When that target was right, the method was {{ pct(sens('regime','constant_corr','lw_cc')['pct'])[1:] }} worse. Without the near-duplicate regime, the pooled gain is only {{ pct(-sens('without_regime','high_corr_pairs','lw_cc')['pct'])[1:] }}.

**2. It adds little to a better target.** With a factor-model target, option-specific weighting improved average pricing by just {{ pct(-sec('S3')['pct'])[1:] }}: a large gain with near-duplicates was cancelled by a large loss with independent stocks. Choosing the number of factors with random matrix theory did more ({{ pct(-sec('S1')['pct'])[1:] }}), again mostly because of near-duplicates.

**3. Stacking methods did not pay.** Combining random matrix theory, a Kalman volatility filter and option weighting was {{ pct(sec('S4')['pct'])[1:] }} *worse* than random matrix theory alone.

**4. Better pricing did not give better hedging.** Against DCC-GARCH the method priced better and hedged worse. It lost most in the shock regime ({{ pct(hedge('ds_combined','dcc','shock')['pct']) }} hedging error), where the method has no way to react to new volatility.

**5. Costs removed the hedging gain.** The advantage over Ledoit-Wolf went from {{ pct(hedge('ds_combined')['pct']) }} with no costs to {{ pct(hedge('ds_combined', bps=5.0)['pct']) }} at 5 basis points and {{ pct(hedge('ds_combined', bps=10.0)['pct']) }} at 10, with daily rebalancing.

**6. Real returns did not confirm it.** On {{ HR['returns']['assets'] }} large US stocks from 2020 to 2026, no comparison survived correction for multiple tests. Five start dates produced {{ round(100 * INF['price']['top_5_dates_share_of_squared_error']) }}% of the squared pricing error, so the sample is less informative than its length suggests.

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
