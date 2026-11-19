"""Loading, parsing and validating the Telco churn data."""

import hashlib
from pathlib import Path

import pandas as pd

TARGET = "Churn"
ID_COLUMN = "customerID"
POSITIVE_LABEL = "Yes"
CLASS_MAPPING = {"No": 0, "Yes": 1}  # Churn = Yes is class 1

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = ["Contract", "InternetService", "PaymentMethod"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def file_sha256(path) -> str:
    """SHA-256 of the original file bytes (identifies the CSV, does not store it)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless parsing of the six feature columns (same rules at training and inference).

    - Whitespace-only TotalCharges becomes missing (NaN).
    - Any other non-numeric text raises an error (never silently turned into NaN).
    - A missing required column raises an error.
    """
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    out = df[FEATURES].copy()
    for col in NUMERIC_FEATURES:
        values = out[col]
        if values.dtype == object or str(values.dtype).startswith("str"):
            values = values.str.strip()
            values = values.mask(values == "")  # blank -> NaN
        out[col] = pd.to_numeric(values, errors="raise")
    return out


def load_data(path) -> pd.DataFrame:
    """Read the CSV (unchanged on disk), validate it, return the full DataFrame."""
    path = Path(path)
    df = pd.read_csv(path)

    required = [ID_COLUMN, TARGET] + FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("customerID values are not unique")
    if not set(df[TARGET].unique()) <= set(CLASS_MAPPING):
        raise ValueError(f"Unexpected values in {TARGET}: {df[TARGET].unique()}")

    df[FEATURES] = parse_inputs(df)
    return df


def encode_target(df: pd.DataFrame) -> pd.Series:
    return df[TARGET].map(CLASS_MAPPING).astype(int)