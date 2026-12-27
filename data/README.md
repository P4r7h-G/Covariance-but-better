# Data

The main experiment is synthetic and needs nothing from this folder.

| Folder | Contents | In Git and the ZIP? |
| --- | --- | --- |
| `sample/` | Fully **synthetic** prices from a seeded generator, for running the historical pipeline offline | Yes |
| `raw/` | Prices you supply or download | **No** (ignored) |
| `cache/` | Temporary files, such as a local certificate bundle | **No** (ignored) |
| `external/` | Anything else you are licensed to hold | **No** (ignored) |

## Running the historical study

```
python -m covariancelab historical --sample                 # offline, synthetic
python -m covariancelab historical --prices my_prices.csv   # your own licensed data
python -m covariancelab historical --accept-yahoo-terms     # opt-in download through yfinance
```

- **Format:** a CSV with a date index in the first column and one column of split- and dividend-adjusted prices per ticker. The
  tickers must match `configs/historical.yaml`, with at least 10 of them present.
- **Cache:** once `raw/adjusted_close.parquet` exists, plain `python -m covariancelab historical` reuses it.
- **Yahoo:** yfinance describes the Yahoo API as intended for personal use, and Yahoo's terms restrict automated collection. The download
  therefore never runs by default. Check the terms before you use it or publish anything based on it.
- **Missing prices:** nothing is forward-filled. Tickers missing more than 1% of days are dropped, then dates with any remaining gap are
  removed. Counts are written to `results/metadata/historical/data_quality.json`.

## Option data

No observed option prices are included or used in any result. `src/covariancelab/data/market_adapter.py` defines the interface for
real, timestamped quotes, and `nse_option_chain.py` is an example reader for NSE's CSV layout. NSE's terms restrict redistribution, so keep
such files outside the repository. See [reports/data_sources.md](../reports/data_sources.md) for what one snapshot can and cannot support.
