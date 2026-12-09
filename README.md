# Dengue Epidemic Early Warning System (4-Week Forecast & GIS Dashboard)

An end-to-end spatiotemporal **Epidemic Early Warning System (EWS)** for dengue surveillance. The pipeline engineers leak-free historical and spatial features from weekly case reports, forecasts expected case counts **1 to 4 weeks ahead** with 90% prediction intervals, fuses statistical and spatial outbreak detectors into tiered warnings (**Normal → Watch → Alert → Confirmed**), and serves interactive replay maps via a Django + PostGIS + Leaflet web dashboard.

---

## Key Features

- **1-to-4-Week Case Forecasting:** Direct multi-horizon `HistGradientBoostingRegressor` models trained on $\log(1 + \text{cases})$ using 8 weekly lags, 4- and 8-week rolling statistics, spatial neighbour lags, cyclical week-of-year seasonality, and unit volume levels, with empirical 90% prediction bands.
- **Multi-Signal Outbreak Fusion:** Combines ML forecasts with **CDC EARS C3** (short-term spike detection), **CUSUM** (sustained upward drift), and **Local Moran's I** (`esda` / `libpysal` with Benjamini–Hochberg FDR correction) to classify unit-weeks into **Normal**, **Watch**, **Alert**, and **Confirmed** tiers.
- **Leak-Free Replay Dashboard:** Interactive Leaflet map backed by PostgreSQL/PostGIS and Django REST Framework allowing health officers to step week-by-week through validation timelines without future data leakage, compare 4-week forecasts against actuals, and audit JSON evidence records.
- **Role-Based Access Control:** Separates **Viewers** (map and forecast views), **Health Officers** (JSON audit evidence inspection), and **Administrators** (pipeline and user management).

---

## Evaluated Datasets

- **Brazil (OpenDengue V1.3):** Weekly probable dengue cases across municipalities in São Paulo, Goiás, and Rio de Janeiro (257 units evaluated with $\le 10\%$ missingness; validated on 2019–2020, 104 weeks).
- **Sri Lanka (Ministry of Health / `denguedatahub`):** Weekly dengue surveillance across 25 districts (validated on 2020–2021, 104 weeks).

---
## Authors

- **Aung Ko Min** ([@AungKoMin200](https://github.com/AungKoMin200))
- **Lin Phone Myat** ([@LinPhoneMyat](https://github.com/Ricardo-bin)) 

*Developed as a Capstone Project at Lovely Professional University (LPU).*

## Project Structure

```text
ews_step1/
├── config/                 # Country pipeline YAML configs (brazil.yaml, sri_lanka.yaml)
├── data/
│   ├── raw/                # Raw surveillance & boundary files (ignored in Git)
│   └── processed/          # Processed parquet outputs & validation metric CSVs
├── src/
│   ├── prep/               # Standardization & missingness filtering
│   ├── features/           # Leak-free lag, rolling, seasonal & spatial feature engineering
│   ├── models/             # Multi-horizon HistGradientBoostingRegressor (gbm.py)
│   ├── detect/             # EARS C3 and CUSUM outbreak detectors
│   ├── spatial/            # Spatial weights (W) & Local Moran's I clustering
│   ├── fusion/             # Tiered decision fusion (run_fusion.py)
│   └── eval/               # Validation metrics & forecast error evaluation
├── tests/                  # Automated pytest suite (27 unit & integration tests)
└── webapp/                 # Django + PostGIS backend, REST API & Leaflet frontend
