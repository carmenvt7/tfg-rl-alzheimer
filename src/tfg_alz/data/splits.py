from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SplitAssignment:
    """RID-to-split assignment + the actual visit DataFrames per split."""

    rid_to_split: dict[int, str]
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> dict[str, dict]:
        """Return per-split sizes and class distributions for logging / memoria tables."""
        out = {}
        for name, df in (("train", self.train), ("val", self.val), ("test", self.test)):
            out[name] = {
                "n_visits": int(len(df)),
                "n_subjects": int(df["RID"].nunique()),
                "class_balance": df["DX3"].value_counts().to_dict(),
                "baseline_balance": df["DX_bl3"].value_counts().to_dict(),
            }
        return out


def make_subject_splits(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    stratify_by: str = "DX_bl3",
    group_column: str = "RID",
    seed: int = 42,
) -> SplitAssignment:
    total = train_frac + val_frac + test_frac
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"train+val+test must sum to 1.0, got {total}")

    # Build the per-subject table: one row per RID with that subject's stratification label.
    # If a subject has visits with different `DX_bl3` (shouldn't happen, but defensive), we
    # take the first observed value.
    subj_table = (
        df.groupby(group_column)[stratify_by]
        .first()
        .reset_index()
        .rename(columns={stratify_by: "_strat"})
    )

    rids = subj_table[group_column].to_numpy()
    strat = subj_table["_strat"].to_numpy()

    # First split off the test set
    rids_trainval, rids_test, strat_trainval, _ = train_test_split(
        rids,
        strat,
        test_size=test_frac,
        random_state=seed,
        stratify=strat,
    )

    # Then split train vs val
    val_relative = val_frac / (train_frac + val_frac)
    rids_train, rids_val = train_test_split(
        rids_trainval,
        test_size=val_relative,
        random_state=seed,
        stratify=strat_trainval,
    )

    rid_to_split: dict[int, str] = {}
    for r in rids_train:
        rid_to_split[int(r)] = "train"
    for r in rids_val:
        rid_to_split[int(r)] = "val"
    for r in rids_test:
        rid_to_split[int(r)] = "test"

    # Sanity check: every subject is assigned exactly one split
    assert len(rid_to_split) == len(rids), "subject assignment lost some RIDs"

    df = df.copy()
    df["_split"] = df[group_column].map(rid_to_split)

    train_df = df[df["_split"] == "train"].drop(columns="_split").reset_index(drop=True)
    val_df = df[df["_split"] == "val"].drop(columns="_split").reset_index(drop=True)
    test_df = df[df["_split"] == "test"].drop(columns="_split").reset_index(drop=True)

    # Sanity: no RID appears in more than one split
    train_rids = set(train_df[group_column])
    val_rids = set(val_df[group_column])
    test_rids = set(test_df[group_column])
    assert train_rids.isdisjoint(val_rids), "RID leakage between train and val"
    assert train_rids.isdisjoint(test_rids), "RID leakage between train and test"
    assert val_rids.isdisjoint(test_rids), "RID leakage between val and test"

    logger.info(
        "Splits — train: %d visits / %d subj | val: %d / %d | test: %d / %d",
        len(train_df), train_df[group_column].nunique(),
        len(val_df), val_df[group_column].nunique(),
        len(test_df), test_df[group_column].nunique(),
    )

    return SplitAssignment(rid_to_split=rid_to_split, train=train_df, val=val_df, test=test_df)
