# Data

Only the series whose publishers allow redistribution are distributed, in `data/pack/` (see its README). Everything else must be downloaded from the sources:
`python scripts/fetch_data.py` fetches the public series and writes them in the canonical format, and lists the files you must obtain yourself.

No other data are distributed with this repository. Every experiment reads canonical files from `data/raw/<market>/`
and checks them against `data/checksums.json` (the frozen vintage used for the book and papers, built on 12 Dec 2026).
With a different vintage the checksums will not match; set `RELFIN_SKIP_CHECKSUMS=1` and results will differ slightly.

## Canonical format

- Cboe VIX: `VIX_History.csv` exactly as downloaded (columns DATE, OPEN, HIGH, LOW, CLOSE).
- French Data Library files: the original zip files, unchanged (value-weighted daily returns are the first table).
- Curves: CSV, first column `date` (ISO), one column per tenor in years; percent (BR, US, UK) or basis points (CA, CL, CO), as in the table.
- Policy rates: CSV `date,rate` with one row per change (percent).
- Surveys: as described per file.

## Sources and licences (checked 12 Dec 2026; check again before use)

| File | Source | Licence / redistribution |
|---|---|---|
| `br/di_zero_daily.csv` (percent; 1m–10y) | B3: PRE curve (2003–2017) and DI1 futures settlement prices (2018–2026), interpolated to fixed tenors by the user | B3 market data: redistribution requires a B3 distribution licence. Obtain it yourself under B3's terms. |
| `br/selic_target_changes.csv` | Banco Central do Brasil (Copom decisions / SGS) | BCB open-data portal, ODbL; included in `data/pack/` |
| `br/focus_selic_medians_2018_2026.json` | BCB Focus survey (Olinda API): Selic medians by Copom meeting and year-end | as above |
| `br/focus_expected_avg_cdi_2003_2017.csv` | Derived from BCB Focus year-end Selic medians: expected average CDI by tenor (bp) | derived; as above |
| `br/copom_meetings.csv` | BCB | ODbL; included in `data/pack/` (identical to the frozen vintage) |
| `us/ust_cmt_daily.csv` (percent; 3m–30y) | Federal Reserve H.15 / U.S. Treasury constant-maturity yields | U.S. government data. If downloaded through FRED, FRED's terms forbid passing on stored copies: download from the source. |
| `us/fed_target_changes.csv` | Federal Reserve (target / target-range midpoint) | as above |
| `us/spf_tbill3_median.csv` | Federal Reserve Bank of Philadelphia, Survey of Professional Forecasters (TBILL median) | "All rights reserved" on the site; download it yourself. |
| `uk/boe_glc_nominal_spot_daily.csv` (percent) | Bank of England nominal government liability curve | Open Government Licence (attribution); included in `data/pack/` |
| `uk/bank_rate_changes.csv` | Bank of England | OGL; included in `data/pack/` |
| `uk/boe_market_participants_survey.txt` | Bank of England Market Participants Survey (median Bank Rate path) | website content; non-commercial reuse generally permitted; download it yourself |
| `ca/boc_zero_weekly.csv` (bp) | Bank of Canada zero-coupon yield curves | free use with attribution; a paid product must tell buyers the data are free from the Bank; included in `data/pack/` |
| `ca/boc_policy_rate.csv` | Bank of Canada (Valet): prime rate minus 2.25 pp before 21 Apr 2009, target after | as above; included in `data/pack/` |
| `ca/boc_market_participants_survey.txt` | Bank of Canada Market Participants Survey | as above |
| `cl/bcch_spc_weekly.csv` (bp) | Banco Central de Chile BDE: swap promedio cámara | free reproduction and adaptation citing the Banco Central de Chile; included in `data/pack/` |
| `cl/bcch_tpm.csv`, `cl/bcch_eee_tpm_monthly.csv` | BCCh: TPM and Encuesta de Expectativas Económicas | as above; the TPM is included in `data/pack/` |
| `co/banrep_weekly.csv` (bp), `co/banrep_policy_rate.csv` | Banco de la República: IBR and TES zero-coupon | free reproduction with source and date; commercial use needs authorization |
| `french/*.zip` (as downloaded: `F-F_Research_Data_Factors_daily_CSV.zip`, `5_`, `12_`, `17_`, `30_`, `49_Industry_Portfolios_daily_CSV.zip`) | Kenneth R. French Data Library (built from CRSP; vintage "202610 CRSP database", daily data 1926-07-01 to 2026-10-30) | no explicit licence on the site; the returns are derived from CRSP. Not redistributed here: download the zip files yourself from the Data Library. |
| `cboe/VIX_History.csv` (as downloaded; daily 1990-01-02 to 2026-12-04) | Cboe Global Markets, VIX historical data | Cboe data are subject to Cboe's terms of use. Not redistributed here: download the file yourself from Cboe. Used only by Paper 5. |

## Rebuilding the files

The research vintage was collected through each institution's website. `scripts/fetch_data.py` downloads the public
series (BCB, Federal Reserve and FRED, Philadelphia Fed, Bank of England, Bank of Canada policy rate, French Data
Library, Cboe) and writes them in the canonical format; run it on your own machine, for your own use. It also builds
`br/di_zero_daily.csv` from B3 files that you obtain under B3's terms (`--b3 PRE.csv DI1.parquet`). Expected columns
are in `relfin/data.py` (`MARKETS`). The download endpoints are those published by each institution on 22 Dec 2026;
if one changes, the script reports it and the file must be downloaded by hand.
