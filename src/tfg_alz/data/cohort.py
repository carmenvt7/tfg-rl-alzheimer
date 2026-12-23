from __future__ import annotations

import logging
from typing import Final

import numpy as np
import pandas as pd

from tfg_alz.data.features import CohortConfig, LABEL_TO_INT

logger = logging.getLogger(__name__)

# Columns we always keep alongside the feature set.
ID_COLUMNS: Final[tuple[str, ...]] = ("RID", "PTID", "VISCODE", "EXAMDATE", "DX_bl", "DX")


def _map_dx_to_three_classes(dx_value: object, mapping: dict[str, list[str]]) -> str | None:
    """Map a raw `DX` value (e.g. 'NL', 'MCI to Dementia') to one of NC / MCI / AD."""
    if pd.isna(dx_value):
        return None
    s = str(dx_value).strip()
    if not s:
        return None
    for class_label, raw_values in mapping.items():
        if s in raw_values:
            return class_label
    return None


def _map_dx_bl_to_three_classes(dx_bl_value: object) -> str | None:
    if pd.isna(dx_bl_value):
        return None
    s = str(dx_bl_value).strip()
    if s in ("CN", "SMC"):
        return "NC"
    if s in ("EMCI", "LMCI"):
        return "MCI"
    if s == "AD":
        return "AD"
    return None


def _coerce_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for col in columns:
        if col not in df.columns:
            raise KeyError(f"Expected column '{col}' not found in raw DataFrame.")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _encode_categorical_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the only non-numeric demographic feature: PTGENDER (Male/Female → 0/1)."""
    if "PTGENDER" in df.columns:
        df["PTGENDER"] = (
            df["PTGENDER"]
            .astype(str)
            .str.strip()
            .map({"Male": 0, "Female": 1})
        )
    return df


def build_cohort_a(raw_df: pd.DataFrame, cfg: CohortConfig) -> pd.DataFrame:
    df = raw_df.copy()
    n0 = len(df)
    logger.info("Starting cohort filter from %d raw visits", n0)

    # 1) Per-visit label: map and drop unlabeled visits
    df["DX3"] = df["DX"].map(lambda v: _map_dx_to_three_classes(v, cfg.label_mapping))
    df = df[df["DX3"].notna()].copy()
    logger.info("After requiring non-null DX3: %d visits (dropped %d)", len(df), n0 - len(df))

    # 2) Baseline label for stratification
    df["DX_bl3"] = df["DX_bl"].map(_map_dx_bl_to_three_classes)
    if df["DX_bl3"].isna().any():
        n_bad = int(df["DX_bl3"].isna().sum())
        logger.warning("%d rows with unmappable DX_bl → dropping them", n_bad)
        df = df[df["DX_bl3"].notna()].copy()

    # 3) Coerce features to numeric
    feature_cols = list(cfg.all_acquirable_features())
    # Demographics: AGE and PTEDUCAT are numeric; PTGENDER is categorical (handled separately)
    numeric_demos = [c for c in cfg.demographics if c != "PTGENDER"]
    df = _coerce_numeric(df, feature_cols + numeric_demos)

    # 4) Encode PTGENDER
    df = _encode_categorical_demographics(df)

    # 5) Drop rows with any NaN in demographics or acquirable features
    required_cols = list(cfg.demographics) + feature_cols
    n_before = len(df)
    df = df.dropna(subset=required_cols).copy()
    n_dropped = n_before - len(df)
    logger.info(
        "After requiring all %d features non-NaN: %d visits (dropped %d)",
        len(required_cols),
        len(df),
        n_dropped,
    )

    # 6) Encode the integer label and finalise column order
    df["DX3_int"] = df["DX3"].map(LABEL_TO_INT).astype(np.int64)

    keep_cols: list[str] = []
    keep_cols.extend([c for c in ID_COLUMNS if c in df.columns])
    keep_cols.extend(["DX3", "DX3_int", "DX_bl3"])
    keep_cols.extend(list(cfg.demographics))
    keep_cols.extend(feature_cols)
    df = df[keep_cols].reset_index(drop=True)

    # Sanity: report class balance and subject count
    logger.info("Cohort A final: %d visits, %d unique subjects", len(df), df["RID"].nunique())
    logger.info("Class balance (DX3): %s", df["DX3"].value_counts().to_dict())
    logger.info("Class balance (DX_bl3 for stratification): %s",
                df["DX_bl3"].value_counts().to_dict())

    return df
