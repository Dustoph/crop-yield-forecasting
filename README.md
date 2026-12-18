# Climate and Soil-Based Agricultural Crop Yield Forecasting System

Forecast crop yield (tonnes per hectare) from climate inputs
(rainfall, temperature, humidity), soil pH, and farm inputs
(fertilizer, irrigation, pesticide), using Ridge Regression.
Built on a public dataset of 300 farm records across 5 crops
and 5 regions.

## Results

Held out test set of 60 records. RidgeCV selects alpha by
5-fold cross-validation on the training split.

| Model | R2 | RMSE (t/ha) | MAE (t/ha) |
|---|---|---|---|
| Linear Regression (baseline) | 0.7436 | 0.6160 | 0.5075 |
| **RidgeCV (alpha = 1.0)** | **0.7439** | **0.6157** | 0.5089 |

Ridge essentially ties the unregularized baseline on this small
dataset, which is itself informative: with 240 training rows the
features are not badly collinear, so light regularization (alpha 1.0)
mainly buys coefficient stability. Cross-validated RMSE is 0.70 t/ha.

## Project structure

```
crop-yield-forecasting/
├── data/
│   └── crop_yield.csv     # 300 records, 5 crops, 5 regions
├── src/
│   ├── preprocess.py      # scaling, imputation, one-hot for Crop/Region
│   ├── train.py           # RidgeCV + linear baseline, saves Ridge pipeline
│   └── predict.py         # single-record yield forecast CLI
├── examples/
│   ├── rice.json
│   ├── wheat.json
│   └── cotton.json
├── notebooks/
│   └── crop_yield_notebook.ipynb  # Kaggle-ready pipeline
└── models/                # created by train.py (model.pkl)
```

## Quickstart

```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py examples/rice.json
```

## How it works

1. Rainfall, temperature, humidity, soil pH, fertilizer, irrigation
   and pesticide are median imputed and standardized. Standardization
   matters for Ridge because the penalty treats every coefficient on
   the same scale.
2. Crop and Region are one-hot encoded so each crop gets its own
   intercept level.
3. RidgeCV searches alpha over a grid with 5-fold cross-validation,
   fits on 240 records, and is evaluated on 60 held-out records.
4. `predict.py` prints a yield forecast in tonnes per hectare for one
   farm record stored as JSON.

Example forecasts against actuals: Rice predicted 6.13 vs actual 6.05,
Wheat 5.60 vs 6.13, Cotton 4.15 vs 3.49.

## Kaggle notebook

`notebooks/crop_yield_notebook.ipynb` is self-contained (downloads the
public CSV itself, needs no API keys). Upload it via Kaggle, New
Notebook, Upload, then Run All.

## Dataset credit

Crop yield data (300 records) mirrored from the public
crop-yield-data-analysis repository (sainivas96): Crop, Region,
Rainfall_mm, Temperature_C, Humidity_pct, Soil_pH, Fertilizer_kg_ha,
Irrigation_pct, Pesticide_kg_ha, Yield_t_ha.
