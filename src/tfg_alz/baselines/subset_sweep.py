from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from tfg_alz.baselines.classifiers import (
    BaselineSpec,
    compute_sample_weights,
    make_xgboost_classifier,
)
from tfg_alz.data.features import CohortConfig
from tfg_alz.eval.bootstrap import cluster_bootstrap_metrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubsetSweepEntry:
    """One point on the static Pareto frontier."""

    subset: tuple[str, ...]
    n_modalities: int
    cost: float
    n_features: int
    metrics: dict  # output of BootstrapResults.to_dict()


def _all_subsets(modality_names: tuple[str, ...]) -> list[tuple[str, ...]]:
    """All 2^K subsets of the modality names, sorted from smallest to largest."""
    out: list[tuple[str, ...]] = []
    for k in range(len(modality_names) + 1):
        for combo in combinations(modality_names, k):
            out.append(tuple(combo))
    return out


def _features_for_subset(
    cfg: CohortConfig, subset: tuple[str, ...], exclude_leaky: bool = False
) -> list[str]:
    """Feature columns visible to a static classifier that orders modalities `subset`.

    If `exclude_leaky` is True, drop features flagged as leaky in any of the
    modalities (e.g. CDRSB and FAQ from `cognitive`).
    """
    cols: list[str] = list(cfg.demographics)
    for m in subset:
        if exclude_leaky:
            cols.extend(cfg.features_of_clean(m))
        else:
            cols.extend(cfg.features_of(m))
    return cols


def _cost_for_subset(cfg: CohortConfig, subset: tuple[str, ...]) -> float:
    return sum(cfg.cost_vector[m] for m in subset)


def run_subset_sweep(
    cfg: CohortConfig,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_bootstrap: int = 1000,
    seed: int = 42,
    exclude_leaky: bool = False,
) -> list[SubsetSweepEntry]:
    subsets = _all_subsets(cfg.modality_names)
    entries: list[SubsetSweepEntry] = []
    y_train = train_df["DX3_int"].to_numpy()
    y_test = test_df["DX3_int"].to_numpy()
    test_subjects = test_df["RID"].to_numpy()

    for i, subset in enumerate(subsets):
        cols = _features_for_subset(cfg, subset, exclude_leaky=exclude_leaky)
        X_train = train_df[cols].to_numpy(dtype=float)
        X_test = test_df[cols].to_numpy(dtype=float)

        if len(subset) == 0:
            # No modalities → demographics-only classifier
            # (Logistic Regression actually a more honest fit for very few features
            # but we use XGBoost throughout for consistency on the curve.)
            pass

        model = make_xgboost_classifier(seed=seed)
        sw = compute_sample_weights(y_train)
        model.fit(X_train, y_train, sample_weight=sw)
        proba = model.predict_proba(X_test)

        boot = cluster_bootstrap_metrics(
            y_test, proba, test_subjects, n_bootstrap=n_bootstrap, seed=seed
        )

        entry = SubsetSweepEntry(
            subset=subset,
            n_modalities=len(subset),
            cost=_cost_for_subset(cfg, subset),
            n_features=len(cols),
            metrics=boot.to_dict(),
        )
        entries.append(entry)

        if (i + 1) % 8 == 0 or i == len(subsets) - 1:
            logger.info(
                "  [%2d/%d] subset=%s  cost=%.1f  AUC=%.3f [%.3f, %.3f]",
                i + 1, len(subsets), subset, entry.cost,
                entry.metrics["auc_macro"]["point"],
                entry.metrics["auc_macro"]["ci_low"],
                entry.metrics["auc_macro"]["ci_high"],
            )

    return entries


def pareto_frontier(entries: list[SubsetSweepEntry], metric: str = "auc_macro") -> list[SubsetSweepEntry]:
    pts = sorted(entries, key=lambda e: e.cost)
    frontier: list[SubsetSweepEntry] = []
    best_metric = -np.inf
    for e in pts:
        v = e.metrics[metric]["point"]
        if v > best_metric:
            frontier.append(e)
            best_metric = v
    return frontier


def to_dataframe(entries: list[SubsetSweepEntry]) -> pd.DataFrame:
    """Flatten a list of entries into a tidy DataFrame for plotting and tables."""
    rows = []
    for e in entries:
        row = {
            "subset": "+".join(e.subset) if e.subset else "(demographics_only)",
            "n_modalities": e.n_modalities,
            "cost": e.cost,
            "n_features": e.n_features,
        }
        # Flatten metric CIs
        for metric_name, val in e.metrics.items():
            if isinstance(val, dict):
                for k, v in val.items():
                    row[f"{metric_name}_{k}"] = v
            else:
                row[metric_name] = val
        rows.append(row)
    return pd.DataFrame(rows)
