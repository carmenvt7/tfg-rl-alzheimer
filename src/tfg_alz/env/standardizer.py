"""Per-feature z-score standardisation, fitted strictly on the training split.

We use a custom class instead of `sklearn.preprocessing.StandardScaler` for two
reasons:

1. Explicit, transparent control over the fit→transform contract so the memoria
   can document exactly how train→test leakage is prevented.
2. A `transform_row` method that accepts a single 1-D row (the per-episode
   patient) without forcing a 2-D pandas round-trip every step.

The standardiser is intentionally immutable (`frozen=True`) — once fitted on
train, it is a read-only object that can be safely shared across train/val/test
splits and across the entire RL pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Standardizer:
    columns: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(
        cls,
        train_df: pd.DataFrame,
        columns: list[str] | tuple[str, ...],
    ) -> "Standardizer":
        cols = tuple(columns)
        missing = [c for c in cols if c not in train_df.columns]
        if missing:
            raise KeyError(
                f"Train DataFrame is missing required columns: {missing}"
            )
        arr = train_df[list(cols)].to_numpy(dtype=np.float64, copy=False)
        mean = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0, ddof=0)
        # Constant columns (std=0) or all-NaN columns get std=1 to avoid /0.
        std = np.where(std < 1e-8, 1.0, std)
        return cls(
            columns=cols,
            mean=mean.astype(np.float64),
            std=std.astype(np.float64),
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Standardise every row of `df[self.columns]` and return a (n, d) array."""
        missing = [c for c in self.columns if c not in df.columns]
        if missing:
            raise KeyError(
                f"DataFrame is missing required columns: {missing}"
            )
        arr = df[list(self.columns)].to_numpy(dtype=np.float64, copy=False)
        return (arr - self.mean) / self.std

    def transform_row(self, values: np.ndarray) -> np.ndarray:
        """Standardise a single 1-D row aligned with `self.columns`."""
        values = np.asarray(values, dtype=np.float64)
        if values.shape != self.mean.shape:
            raise ValueError(
                f"Expected row of shape {self.mean.shape}, got {values.shape}"
            )
        return (values - self.mean) / self.std

    @property
    def n_features(self) -> int:
        return len(self.columns)
