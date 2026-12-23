# Data pack

The series below may be redistributed under their publishers' terms and are included here, so that the
experiments that use them run without a download. Everything else is fetched from the source by
`scripts/fetch_data.py` or obtained by you under the publisher's terms (see `data/README.md`).
To use the pack, copy its folders into `data/raw/`:

    cp -r data/pack/br data/pack/uk data/pack/ca data/pack/cl data/raw/        # Linux / macOS
    xcopy /E /I data\pack\br data\raw\br & xcopy /E /I data\pack\uk data\raw\uk & xcopy /E /I data\pack\ca data\raw\ca & xcopy /E /I data\pack\cl data\raw\cl   # Windows

`checksums.json` in this folder lists the SHA-256 of each file in the pack. Only `br/copom_meetings.csv` is
identical to the frozen research vintage of 12 Dec 2026 (`data/checksums.json`); the others were rebuilt from the
sources on 22 Dec 2026 and differ in format or in the latest observations, so run with `RELFIN_SKIP_CHECKSUMS=1`.

| File | Content | Source | Licence and attribution |
|---|---|---|---|
| `br/selic_target_changes.csv` | Selic target, one row per change (percent), 2000–2026 | Banco Central do Brasil, SGS series 432 | Open Data Commons Open Database License (ODbL), as published on the BCB open-data portal. Source: Banco Central do Brasil. |
| `br/copom_meetings.csv` | Copom meeting dates and numbers, 2003–2026 | Banco Central do Brasil, history of the Selic target | ODbL. Source: Banco Central do Brasil. |
| `br/focus_selic_annual_medians.csv` | Focus survey, weekly median of the year-end Selic by reference year, 2000–2026 | Banco Central do Brasil, Focus (market expectations) | ODbL. Source: Banco Central do Brasil, Focus – Relatório de Mercado. |
| `uk/boe_glc_nominal_spot_daily.csv` | UK nominal government spot curve, daily, 0.5–40 years (percent), 1998–Nov 2026 | Bank of England, nominal government liability curve (`glcnominalddata.zip`) | Contains public sector information licensed under the Open Government Licence v3.0. Source: Bank of England. |
| `uk/bank_rate_changes.csv` | Bank Rate, one row per change (percent), 1982–2026 | Bank of England, Official Bank Rate history | Open Government Licence v3.0. Source: Bank of England. |
| `ca/boc_zero_weekly.csv` | Canadian zero-coupon curve on Wednesdays, 0.25–30 years (bp), 2004–2026 | Bank of Canada, yield curves for zero-coupon bonds | Free of charge, with attribution: Source: Bank of Canada. These data are available free of charge from the Bank of Canada. |
| `ca/boc_policy_rate.csv` | Policy rate, one row per change (percent): prime rate minus 2.25 points before 21 Apr 2009, target for the overnight rate after | Bank of Canada (Valet series V80691311 and V39079) | As above. |
| `cl/bcch_spc_weekly.csv` | Chilean camara swap rates in pesos (SPC), Wednesdays, 90 days to 10 years (bp), 2005–2026 | Banco Central de Chile, Base de Datos Estadísticos (series F022.SPC.TIN.*) | Free reproduction and adaptation, citing the source: property of the Banco Central de Chile. Adaptation (Wednesday sampling, conversion to bp) by the author. |
| `cl/bcch_tpm.csv` | Monetary policy rate (TPM), one row per change (percent), 1997–2026 | Banco Central de Chile, BDE (F022.TPM.TIN.D001.NO.Z.D) | As above. Before August 2001 the TPM was set in real terms. |
| `us_equity/SPY_5min_IEX.csv` | SPY, last trade price in each five-minute interval of the regular session, New York time, Mar 2022–Nov 2026 | Trades on IEX, from the HF Data Library (Ahmed Elkassabgi), dataset `DDZI43/tradelab-data` on Hugging Face | CC BY 4.0. Attribution: Ahmed Elkassabgi, HF Data Library. Not adjusted for dividends. |

The databases in `br/` are distributed under the ODbL; anyone who redistributes an adapted version must keep it
under the same licence and credit the Banco Central do Brasil. The pack is for research; it is not investment advice.
