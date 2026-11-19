"""Focused reliability checks required by TP02 section 5."""

import joblib
import numpy as np

from telco_churn.data import FEATURES, NUMERIC_FEATURES, load_data, parse_inputs
from telco_churn.split import check_disjoint, make_split

df = load_data("data/raw/telco.csv")
train_df, valid_df, test_df = make_split(df)

check_disjoint(train_df, valid_df, test_df)
print("1. No customer ID overlap between train/valid/test: OK")

pipe = joblib.load("models/pipeline.joblib")
imputer = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
train_med = train_df[NUMERIC_FEATURES].median().to_numpy()
full_med = df[NUMERIC_FEATURES].median().to_numpy()
print("2. Imputer statistics:", imputer.statistics_)
print("   equal to training-only medians:", np.allclose(imputer.statistics_, train_med))
print("   (full-data medians would be:", full_med, ")")

before = imputer.statistics_.copy()
pipe.predict(valid_df[FEATURES])
print("3. Statistics unchanged after predict:", np.array_equal(before, imputer.statistics_))

batch = valid_df[FEATURES].head(3).copy()
batch.loc[batch.index[0], "TotalCharges"] = np.nan  # permitted missing numeric
batch.loc[batch.index[1], "Contract"] = "Weekly"  # category never seen in training
print("4. Missing numeric + unseen category still predict:",
      pipe.predict_proba(batch)[:, 1].round(3))

try:
    parse_inputs(valid_df[FEATURES].drop(columns=["Contract"]))
except ValueError as error:
    print("5. Missing required feature fails visibly:", error)