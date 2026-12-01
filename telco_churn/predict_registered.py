"""Inference only: load models:/telco-churn@candidate and predict. No fit, no training."""

import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from telco_churn.data import parse_inputs

TRACKING_URI = "http://127.0.0.1:5000"
MODEL_NAME = "telco-churn"
ALIAS = "candidate"
REFERENCE_PATH = Path("models/reference_batch.csv")
TOLERANCE = 1e-6


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else REFERENCE_PATH
    mlflow.set_tracking_uri(TRACKING_URI)

    info = MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
    print(f"Alias '{ALIAS}' -> {MODEL_NAME} version {info.version} (source run {info.run_id})")

    pipeline = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{ALIAS}")  # trusted artifact
    batch = pd.read_csv(path)
    X = parse_inputs(batch)  # same stateless parsing rules as training
    proba = pipeline.predict_proba(X)[:, list(pipeline.classes_).index(1)]
    pred = (proba >= 0.5).astype(int)
    print(pd.DataFrame({"customerID": batch["customerID"], "proba": proba.round(4), "pred": pred}))

    if "ref_proba" in batch.columns:
        ok = np.allclose(proba, batch["ref_proba"], atol=TOLERANCE)
        print(f"Agreement with original probabilities (tolerance {TOLERANCE}): {ok}")


if __name__ == "__main__":
    main()