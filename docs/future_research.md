# Future research

The unanswered question is:

> Can statistical estimator selection be conditioned jointly on observable market conditions and the economic exposures of a derivatives book, with the objective of minimising actual pricing or hedging losses?

A later study could replace the Phase III variance-forecast loss with an economic loss:

\[
M^*=\arg\min_j E[L_{\mathrm{economic},j}\mid X,G].
\]

\(X\) is information available at the decision time. \(G\) is the book's price or hedge sensitivity. The Phase III selector predicted variance-forecast loss from \(X\) only.

This extension was not implemented. Testing it would need market-observed derivative prices, a risk-neutral calibration, implied volatility and correlation, a hedging objective, stated transaction costs, and confirmation on data that were not used to choose the rule. It is a question for discussion, not a request for confidential trading information.
