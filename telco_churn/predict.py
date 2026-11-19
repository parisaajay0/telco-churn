"""Inference only: load the saved pipeline and predict. No fit, no training labels."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from telco_churn.data import parse_inputs

MODEL_PATH = Path("models/pipeline.joblib")
REFERENCE_PATH = Path("models/reference_batch.csv")
TOLERANCE = 1e-9


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else REFERENCE_PATH
    pipeline = joblib.load(MODEL_PATH)  # trusted artifact only
    batch = pd.read_csv(path)
    X = parse_inputs(batch)  # same stateless parsing rules as training
    proba = pipeline.predict_proba(X)[:, list(pipeline.classes_).index(1)]
    pred = (proba >= 0.5).astype(int)
    print(pd.DataFrame({"customerID": batch["customerID"], "proba": proba.round(4), "pred": pred}))

    if "ref_proba" in batch.columns:
        ok = np.allclose(proba, batch["ref_proba"], atol=TOLERANCE)
        print(f"Agreement with original predictions (tolerance {TOLERANCE}): {ok}")


if __name__ == "__main__":
    main()