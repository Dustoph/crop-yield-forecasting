"""Forecast yield for one farm record from a JSON feature file.

Usage:
    python src/predict.py ../examples/rice.json
"""

import json
import sys

import joblib
import pandas as pd

from preprocess import TARGET


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    bundle = joblib.load("models/model.pkl")
    pipe = bundle["pipeline"]
    with open(sys.argv[1]) as fh:
        features = json.load(fh)
    features.pop(TARGET, None)
    record = pd.DataFrame([features])
    predicted = float(pipe.predict(record)[0])
    print(f"Crop              : {features.get('Crop', '?')}")
    print(f"Predicted yield   : {predicted:.2f} t/ha")


if __name__ == "__main__":
    main()
