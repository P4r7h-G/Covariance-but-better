# Phase III limitations

- The primary loss is payoff-relevant variance forecast error, not hedge P&L. Hedge conclusions from Phases I and II are not replaced by this result.
- The 5.7% selector improvement has a confidence interval that starts below 5%. The practical threshold is not cleared by the interval.
- The distortion diagnostic failed its detection target and is not a validated error detector.
- The dimensionality non-inferiority test was not validly completed. Effective ranks are descriptive only.
- Confirmation books are synthetic and small. Contracts are model prices, not market prices.
- No untouched historical period remains after Phases I and II. Historical confirmation is not claimed.
- The optional implied-volatility study was not run, because no licensed quote history was available.
- Development and validation used EWMA decay 0.94 and the constant-correlation Ledoit-Wolf target. Those within-family choices were not re-selected on validation.
- Selector C was scored by weighted average loss, not by the loss of a combined variance forecast.
- Timing numbers are laptop microbenchmarks. They are not evidence of institutional latency.
- The public interface is a research API. It is not connected to any firm's trading systems.
