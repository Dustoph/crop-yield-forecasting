"""Forecast crop yield with Ridge Regression.

RidgeCV picks the regularization strength alpha by cross-validation.
Plain Linear Regression is reported as an unregularized baseline for
reference. The Ridge pipeline is saved to models/model.pkl.

Metrics reported on the held-out test set: R2, RMSE and MAE.
"""

import sys
import time

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from preprocess import TARGET, build_preprocessor

ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def evaluate(name, pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    print(f"{name:20s} R2 = {r2:.4f}  RMSE = {rmse:.4f}  MAE = {mae:.4f} t/ha")
    return r2


def main():
    df = pd.read_csv("data/crop_yield.csv")
    print(f"Rows: {len(df)} | crops: {df['Crop'].nunique()} | "
          f"regions: {df['Region'].nunique()}")
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop(columns=[TARGET]),
        df[TARGET],
        test_size=0.2,
        random_state=42,
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    baseline = Pipeline(
        [("prep", build_preprocessor()), ("clf", LinearRegression())]
    )
    t0 = time.time()
    baseline.fit(X_train, y_train)
    print()
    evaluate("linear (baseline)", baseline, X_test, y_test)

    ridge = Pipeline(
        [("prep", build_preprocessor()), ("clf", RidgeCV(alphas=ALPHAS))]
    )
    cv_scores = cross_val_score(ridge, X_train, y_train, cv=5,
                                scoring="neg_root_mean_squared_error")
    ridge.fit(X_train, y_train)
    evaluate("ridge_cv", ridge, X_test, y_test)
    best_alpha = ridge.named_steps["clf"].alpha_
    print(f"\nBest alpha (CV): {best_alpha}  "
          f"CV RMSE = {-cv_scores.mean():.4f} t/ha  "
          f"({time.time() - t0:.1f}s)")

    joblib.dump({"pipeline": ridge, "best_alpha": best_alpha},
                "models/model.pkl")
    print("Saved to models/model.pkl")


if __name__ == "__main__":
    sys.exit(main())
