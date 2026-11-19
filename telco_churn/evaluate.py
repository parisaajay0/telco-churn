"""Evaluation: same metric definitions for every candidate."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

THRESHOLD = 0.5
PRIMARY_METRIC = "average_precision"


def positive_scores(model, X) -> np.ndarray:
    """Continuous score for class 1, found through classes_ (never a fixed column)."""
    classes = list(model.classes_)
    idx = classes.index(1)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, idx]
    return model.decision_function(X)


def evaluate_model(model, X, y, threshold: float = THRESHOLD) -> dict:
    """Metrics on one dataset.

    Average precision uses the continuous scores.
    Precision, recall, F1 and the confusion matrix use the fixed threshold.
    The confusion matrix order is labels=[0, 1]: rows = true, columns = predicted,
    as [[TN, FP], [FN, TP]] with churn = 1 as the positive class.
    """
    scores = positive_scores(model, X)
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float((pred == np.asarray(y)).mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }