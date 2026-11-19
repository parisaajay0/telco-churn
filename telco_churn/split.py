"""Reproducible stratified 60/20/20 train/validation/test split."""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from telco_churn.data import ID_COLUMN, TARGET

SEED = 42


def make_split(df: pd.DataFrame, seed: int = SEED):
    """Return train_df, valid_df, test_df (about 60/20/20), stratified on Churn."""
    train_df, remaining_df = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    valid_df, test_df = train_test_split(
        remaining_df, test_size=0.5, stratify=remaining_df[TARGET], random_state=seed
    )
    return train_df, valid_df, test_df


def check_disjoint(train_df, valid_df, test_df) -> None:
    """Raise an error if any customer appears in more than one split."""
    sets = {
        "train": set(train_df[ID_COLUMN]),
        "valid": set(valid_df[ID_COLUMN]),
        "test": set(test_df[ID_COLUMN]),
    }
    pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
    for a, b in pairs:
        overlap = sets[a] & sets[b]
        if overlap:
            raise ValueError(f"{len(overlap)} customers overlap between {a} and {b}")


def save_allocation(train_df, valid_df, test_df, path, seed: int = SEED) -> None:
    """Save the exact customer IDs of each split (the customer-allocation record)."""
    record = {
        "seed": seed,
        "train": sorted(train_df[ID_COLUMN]),
        "valid": sorted(valid_df[ID_COLUMN]),
        "test": sorted(test_df[ID_COLUMN]),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")