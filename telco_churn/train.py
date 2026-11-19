"""Terminal entry point: train candidates, compare on validation, save the best pipeline."""

import json
import platform
import time
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from telco_churn.data import (
    CLASS_MAPPING,
    FEATURES,
    ID_COLUMN,
    encode_target,
    file_sha256,
    load_data,
)
from telco_churn.evaluate import PRIMARY_METRIC, THRESHOLD, evaluate_model
from telco_churn.pipeline import build_pipeline
from telco_churn.split import SEED, check_disjoint, make_split, save_allocation

DATA_PATH = Path("data/raw/telco.csv")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
ALLOCATION_PATH = Path("data/processed/split_seed42.json")


def candidates() -> dict:
    """Fresh, unfitted classifiers. Baseline first; the others are the real candidates."""
    return {
        "baseline-majority": DummyClassifier(strategy="most_frequent"),
        "logistic-C1": LogisticRegression(C=1.0, max_iter=1000),
        "tree-depth5": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "forest-depth8": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=SEED, n_jobs=-1
        ),
    }


def main() -> None:
    df = load_data(DATA_PATH)
    train_df, valid_df, test_df = make_split(df)  # the test set is NOT used below
    check_disjoint(train_df, valid_df, test_df)
    save_allocation(train_df, valid_df, test_df, ALLOCATION_PATH)

    X_train, y_train = train_df[FEATURES], encode_target(train_df)
    X_valid, y_valid = valid_df[FEATURES], encode_target(valid_df)

    rows, fitted = [], {}
    for name, classifier in candidates().items():
        pipeline = build_pipeline(classifier)  # fresh state each time
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        metrics = evaluate_model(pipeline, X_valid, y_valid)
        rows.append({
            "model": name,
            "params": json.dumps(classifier.get_params(), default=str),
            "fit_seconds": round(fit_seconds, 3),
            **{f"val_{k}": v for k, v in metrics.items()},
        })
        fitted[name] = pipeline

    table = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(REPORTS_DIR / "comparison.csv", index=False)
    cols = ["model", "val_average_precision", "val_precision", "val_recall", "val_f1"]
    print(table[cols].round(3).to_string(index=False))

    # Selection rule chosen in advance: highest validation average precision, baseline excluded.
    learned = table[table["model"] != "baseline-majority"]
    best_name = learned.sort_values(f"val_{PRIMARY_METRIC}", ascending=False).iloc[0]["model"]
    best_row = table[table["model"] == best_name].iloc[0].to_dict()
    print(f"\nSelected (validation {PRIMARY_METRIC}): {best_name}")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(fitted[best_name], MODELS_DIR / "pipeline.joblib")

    # Small reference batch: original probabilities, to compare with the reloaded model.
    reference = valid_df[[ID_COLUMN] + FEATURES].head(5).copy()
    reference["ref_proba"] = fitted[best_name].predict_proba(reference[FEATURES])[:, 1]
    reference.to_csv(MODELS_DIR / "reference_batch.csv", index=False)

    metadata = {
        "selected_model": best_name,
        "selection_rule": f"highest validation {PRIMARY_METRIC}, baseline excluded",
        "data_sha256": file_sha256(DATA_PATH),
        "split_seed": SEED,
        "allocation_file": str(ALLOCATION_PATH),
        "features": FEATURES,
        "positive_class": "Churn = Yes -> 1",
        "class_mapping": CLASS_MAPPING,
        "threshold": THRESHOLD,
        "validation_metrics": {k: v for k, v in best_row.items() if k.startswith("val_")},
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Saved models/pipeline.joblib, models/metadata.json, models/reference_batch.csv")


if __name__ == "__main__":
    main()