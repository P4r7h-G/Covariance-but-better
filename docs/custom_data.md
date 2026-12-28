# Using your own historical prices

The main simulation studies need no user-supplied data. Their saved results are already in the repository.

The historical Phase I study can read a price file you are allowed to use:

```bash
python -m covariancelab historical --prices my_prices.csv
```

## Required format

- A CSV with dates in the first column.
- One column of split- and dividend-adjusted prices per ticker.
- Ticker names matching `configs/historical.yaml`.
- At least 10 matching tickers.
- Enough history for the configured 252-day window, 63-day horizon and the development, validation and test dates.

A format example is [example_prices.csv](example_prices.csv). Its tickers are synthetic names from the bundled sample. They do not match the historical universe, so that example file is not a runnable substitute for the configured tickers.

Missing prices are not forward-filled. A ticker missing more than 1% of days is dropped. Remaining dates with any gap are removed.

## What this command does not do

- It prices synthetic derivative contracts on the supplied returns. It does not read market option prices.
- It does not accept an arbitrary ticker list unless `configs/historical.yaml` is edited. Editing that universe changes the historical study; it is not the published confirmation design.
- The Phase II pair study used a prepared price export, not this command.
- Phase III confirmation was simulated.

An offline demonstration that needs no market data is:

```bash
python -m covariancelab historical --sample
```
