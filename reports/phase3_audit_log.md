# Phase III audit log

Append-only. Failed experiments stay in this log.

## 2026-12-27

- Recorded starting commit `63508d75f2ffb2779daa8ede4d817898d62fdf2cbea74ab95f941054f3510ace`.
- Created branch `phase-3` from that commit. Phase I and Phase II files were not modified.
- Checked the motivating claims against `reports/research_report.md`, `reports/two_page_summary.md` and `reports/phase2/confirmation.md`.
  - Version 1: derivative-specific shrinkage reduced pricing RMSE by 9.0% against Ledoit-Wolf and 4.5% against DCC-GARCH, and hedged 1.5% worse than DCC-GARCH. Without the near-duplicate regime the Ledoit-Wolf pricing gain fell to 1.8%. The full pipeline was 2.9% worse than RMT alone. No historical comparison survived multiple-testing correction.
  - Phase II confirmation: constant-correlation shrinkage raised high-correlation pricing RMSE by 1,116% in simulation and 150% on the sealed real pairs, relative to direct sample spread variance. Nonlinear shrinkage was 23.7% worse than direct sample variance. Version 1 derivative-specific shrinkage was not established as different from direct GARCH.
  - Qualification: nonlinear shrinkage was better than constant-correlation shrinkage, and still worse than direct estimation of the spread.
- Wrote `reports/phase3_protocol.md` before any Phase III experiment.
- Quick demonstration, development and validation runs completed. Development diagnostic target failed: detection 25.1% at a 5.0% false-positive rate. Gate 0 passed: oracle improvement 28.3%.
- Validation selected direct GARCH as the strongest fixed estimator and selector B. Selector B validation loss 0.1755 against 0.1862 for direct GARCH.
- Confirmation run once on seed stream `[20261228, 303]`, 5,400 paths. Selector improvement 5.7%, interval 4.7% to 6.6%. Diagnostic detection 28.3%, false positives 5.7%.
- After confirmation, a dimensionality pricing check was run and found invalid: truncated and full ranks did not reproduce the same price. H2 is recorded as unresolved. No confirmation forecast was regenerated and no selector was retuned.
- Within-family EWMA and Ledoit-Wolf choices were left at the development defaults. This is recorded as a protocol gap, not repaired after confirmation.

