# relfin — reproducible results for *Modern Physics of Finance*

Code that regenerates the results of the companion papers (bridge between maturities, forward volatilities, contraction of equity correlations, survey-based term premium, time-reversal tests on equity returns). The complete battery of the book is distributed separately.

```
pip install numpy scipy sympy openpyxl
python scripts/fetch_data.py   # downloads the public series into data/raw/ (see data/README.md)
cp -r data/pack/br data/pack/uk data/pack/ca data/pack/cl data/raw/   # redistributable series shipped with the repository
# obtain the remaining files under their publishers' terms (listed by fetch_data.py), then
RELFIN_SKIP_CHECKSUMS=1 python run_all.py          # runs experiments/e*.py, writes results/results.json and results/tables.md
```

## Layout

- `relfin/` — library: `clock` (telegraph clock A(T), ζ), `policy` (τ_c), `bridge` (sech^Δ kernel), `hjm`, `premium`, `stringmodel`, `equity` (French Data Library industry portfolios; contraction of correlation distances), `data`, `results`.
- `experiments/` — one script per result (E01–E04, E09–E23); each writes its block of `results/results.json`.
- `results/tables.md` — all tables, generated.
- `data/pack/` — series whose licences allow redistribution (BCB under ODbL, Bank of England under OGL, Bank of Canada and Banco Central de Chile with attribution, SPY five-minute prices from IEX under CC BY 4.0), with sources and attribution.
- `scripts/fetch_data.py` — downloads the other public series from their publishers and writes the canonical files.
- `papers/paperN/figures.py` — rebuild each paper's figures from `results/results.json`.
- `papers/paper5/` — self-contained scripts for Paper 5 (`run.py` runs them in order and rewrites the JSON files in that folder; `pip install pandas matplotlib` as well).

## Conventions

- Rates: weekly (Wednesday) changes for every market unless stated; bp; tenors in years.
- Equities (E20–E22): daily value-weighted industry returns, correlations within calendar quarters, market return = Mkt-RF + RF.
- Paper 5: daily log returns, market = Mkt-RF + RF; 36 industries of the 49-industry file with complete history; VIX close from Cboe. Each script fixes its own random seed, so the JSON files are reproduced exactly with the frozen vintage.
- τ_c is measured from the policy rate alone: in-window for full-sample diagnostics, the 12 previous years for out-of-sample tests.
- Out-of-sample tests are year by year: the model never sees the year it predicts.

## Licence

Copyright © 2026 Marcelo Lorande. All rights reserved. No reuse or adaptation without permission.
The code is published so that the results of the papers can be checked and reproduced.

## Disclaimer

Personal academic work by an independent researcher. It may have commercial use; nothing here is investment advice.
Parts of the code and analysis were developed with AI assistance.

## Papers

- Lorande, M. (2026). A Parameter-Free Correlation Kernel for Interest-Rate Changes Across Maturities. (`papers/paper1/figures.py`; E01-E04, E09, E12, E13)
- Lorande, M. (2026). Level, Slope, Curvature and Forward-Rate Volatilities from a Parameter-Free Correlation Kernel. (`papers/paper2/figures.py`; E14, E15)
- Lorande, M. (2026). Market Volatility and the Common Contraction of Correlation Distances: A Century of US Industry Returns. (`papers/paper3/figures.py`; E20-E23)
- Lorande, M. (2026). Survey-Based Term Premia Across Markets: Level, Co-movement and the Policy Share of Yield Variance. (`papers/paper4/figures.py`; E10, E11, E16-E19)
- Lorande, M. (2026). Irreversibility, Onsager Reciprocity and the Regression of Fluctuations in a Century of Daily Equity Returns. (`papers/paper5/run.py`)

Repository: https://github.com/lorande/MP-Finance
