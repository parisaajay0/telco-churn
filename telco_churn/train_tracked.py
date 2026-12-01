"""TP03: the TP02 candidates, tracked in MLflow (one run per candidate)."""

import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd

from telco_churn.data import (
    CLASS_MAPPING,
    FEATURES,
    ID_COLUMN,
    TARGET,
    encode_target,
    file_sha256,
    load_data,
)
from telco_churn.evaluate import PRIMARY_METRIC, THRESHOLD, evaluate_model
from telco_churn.pipeline import build_pipeline
from telco_churn.split import SEED, check_disjoint, make_split
from telco_churn.train import ALLOCATION_PATH, DATA_PATH, REPORTS_DIR, candidates

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT = "telco-churn-tp03"


def git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def confusion_matrix_png(metrics: dict, path: Path) -> None:
    """Validation confusion matrix. Order labels=[0, 1]: rows = true, columns = predicted."""
    matrix = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["0 = No", "1 = Yes"])
    ax.set_yticks([0, 1], ["0 = No", "1 = Yes"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (churn = 1 is the positive class)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, matrix[i][j], ha="center", va="center", fontsize=14)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def simple_params(classifier) -> dict:
    """Only the real hyperparameters of this candidate, as plain values."""
    return {
        f"clf_{k}": v
        for k, v in classifier.get_params().items()
        if isinstance(v, (int, float, str, bool)) or v is None
    }


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    df = load_data(DATA_PATH)
    train_df, valid_df, test_df = make_split(df)  # test set is NOT used
    check_disjoint(train_df, valid_df, test_df)
    X_train, y_train = train_df[FEATURES], encode_target(train_df)
    X_valid, y_valid = valid_df[FEATURES], encode_target(valid_df)

    data_sha = file_sha256(DATA_PATH)
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    if dirty:
        print("WARNING: uncommitted changes exist; this is recorded in the runs.")

    train_dataset = mlflow.data.from_pandas(train_df, name="telco_train", targets=TARGET)
    valid_dataset = mlflow.data.from_pandas(valid_df, name="telco_valid", targets=TARGET)

    results = []
    for name, classifier in candidates().items():
        if name.startswith("baseline"):
            continue  # the 3 learned candidates are the TP03 runs
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({
                "model_type": type(classifier).__name__,
                "split_seed": SEED,
                "threshold": THRESHOLD,
                "primary_metric": PRIMARY_METRIC,
                **simple_params(classifier),
            })
            mlflow.set_tags({
                "git_commit": commit,
                "git_dirty": str(dirty),
                "data_sha256": data_sha,
            })
            mlflow.log_input(train_dataset, context="training")
            mlflow.log_input(valid_dataset, context="validation")

            pipeline = build_pipeline(classifier)
            start = time.perf_counter()
            pipeline.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - start
            metrics = evaluate_model(pipeline, X_valid, y_valid)

            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})
            mlflow.log_metric("fit_seconds", fit_seconds)

            with tempfile.TemporaryDirectory() as tmp:
                png = Path(tmp) / "val_confusion_matrix.png"
                confusion_matrix_png(metrics, png)
                mlflow.log_artifact(str(png))

            mlflow.log_dict({
                "features": FEATURES,
                "id_column_excluded": ID_COLUMN,
                "target": TARGET,
                "class_mapping": CLASS_MAPPING,
                "positive_class": "Churn = Yes -> 1",
                "split": {"seed": SEED, "ratios": "60/20/20, stratified on Churn",
                          "allocation_file": str(ALLOCATION_PATH)},
                "evaluation": {"primary_metric": PRIMARY_METRIC, "threshold": THRESHOLD,
                               "confusion_matrix_labels": [0, 1]},
                "data_sha256": data_sha,
                "git_commit": commit,
                "git_dirty": dirty,
            }, "provenance.json")

            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="churn_pipeline",
                input_example=X_train.head(3),
                serialization_format="cloudpickle",
            )
            results.append({
                "run_name": name,
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri,
                "val_average_precision": metrics["average_precision"],
                "val_recall": metrics["recall"],
                "val_f1": metrics["f1"],
            })
            print(f"{name}: run {run.info.run_id}  AP={metrics['average_precision']:.3f}")

    table = pd.DataFrame(results).sort_values("val_average_precision", ascending=False)
    best = table.iloc[0]
    mlflow.MlflowClient().set_tag(best["run_id"], "selected", "true")
    REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(REPORTS_DIR / "tp03_runs.csv", index=False)
    print("\n", table.round(3).to_string(index=False))
    print(f"\nSelected: {best['run_name']}")
    print("Run ID:   ", best["run_id"])
    print("Model URI:", best["model_uri"])


if __name__ == "__main__":
    main()