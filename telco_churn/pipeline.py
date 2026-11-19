"""Builds the unfitted preprocessing + classifier pipeline."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telco_churn.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_pipeline(classifier) -> Pipeline:
    """Return a NEW, unfitted pipeline. It does not read data or train anything.

    Numeric: median imputation (learned on training only), then standard scaling.
    Categorical: most-frequent imputation, then one-hot encoding.
    Unknown categories at inference are ignored (all-zero one-hot row).
    """
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])