"""Preprocessing for climate and soil based crop yield forecasting.

Numeric climate and soil inputs are median imputed and standardized
(Ridge Regression needs comparable feature scales). Crop and Region
are one-hot encoded.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = [
    "Rainfall_mm",
    "Temperature_C",
    "Humidity_pct",
    "Soil_pH",
    "Fertilizer_kg_ha",
    "Irrigation_pct",
    "Pesticide_kg_ha",
]

CATEGORICAL_COLS = ["Crop", "Region"]

TARGET = "Yield_t_ha"


def build_preprocessor():
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )
