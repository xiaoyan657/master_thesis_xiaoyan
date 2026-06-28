# Inflation Risk under Global Energy Price Shocks

MSc Thesis — Data Science for Decision Making, Barcelona School of Economics (2026)

## Overview

This repository contains all code, data, and output for the thesis, which studies whether global energy price shocks (proxied by Brent crude oil) can be used to predict high-inflation events across a panel of countries. The main approach is a logistic regression framework with expanding-window out-of-sample validation.

## Repository Structure

```
code/        Python scripts for data processing, modelling, and visualisation
data/        Raw input data (IMF, World Bank, CEPII)
results/     Model output: predictions, metrics, and coefficients
figures/     All figures used in the thesis
```

## Data Sources

| File | Source | Contents |
|------|--------|----------|
| `imf_cpi_monthly_*.csv` | IMF IFS | Monthly CPI for 9 countries, 2005–2025 |
| `imf_exchange_rate_*.csv` | IMF IFS | USD exchange rates for 5 countries |
| `imf_industrial_production_*.csv` | IMF IFS | Industrial production index |
| `wb_energy_*.csv / .xlsx` | World Bank | Energy price indices and series |
| `cepii_geodist_*.csv` | CEPII GeoDist | Geographic distance matrix (for spatial weights) |

## Code

| Script | Purpose |
|--------|---------|
| `make_spatial_features.py` | Constructs spatial weight matrix and spatially lagged features |
| `make_basic_figures.py` | Generates Figures 1–3 (inflation trends, Brent correlation, event distribution) |
| `make_additional_figures.py` | Generates Figures 4–7 (event rates, threshold scan, Brent group comparisons) |
| `run_logit_baseline.py` | Static logistic regression, 80/20 time split |
| `run_logit_date_split.py` | Logit with explicit date-based train/test split |
| `run_logit_no_inflation.py` | Logit excluding contemporaneous inflation (forecasting exercise) |
| `run_logit_spatial_working.py` | Logit with spatially weighted neighbour features |
| `run_logit_spatial_regularized.py` | Regularised spatial logit (L1/L2) |
| `run_ar1_expanding.py` | AR(1) benchmark with expanding window |
| `run_full_expanding.py` | Full logit model with expanding window |
| `run_full_expanding_lag1.py` | Full logit with one-period lag (true forecasting) |
| `plot_logit_coefficients.py` | Coefficient plot for the baseline logit |
| `plot_logit_coefficients_no_inflation_yoy.py` | Coefficient plot excluding inflation_yoy |
| `plot_confusion_matrix.py` | Confusion matrix visualisation |

## Reproducing the Main Results

1. Place the raw data files from `data/` in your working directory (or adjust paths in the scripts).
2. Run `make_spatial_features.py` to generate `spatial_weight_matrix_5countries.csv` and `final_modeling_table_v1_with_spatial.csv`.
3. Run any `run_*.py` script to reproduce the corresponding model output in `results/`.
4. Run `make_basic_figures.py` and `make_additional_figures.py` to regenerate all figures.

All scripts use standard Python libraries: `pandas`, `numpy`, `statsmodels`, `scikit-learn`, `matplotlib`.
