from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from tfg_alz.data.features import CohortConfig

N_CLASSES = 3


class _Classifier(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "_Classifier": ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    feature_columns: list[str]
    modalities_used: list[str]
    cost: float


def majority_class_proba(y_train: np.ndarray, n: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(float)
    freqs = counts / counts.sum()
    return np.tile(freqs, (n, 1))


def make_logistic_regression_pipeline(seed: int = 42) -> Pipeline:
    """Standardised features → multinomial logistic regression."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    solver="lbfgs",
                    max_iter=2000,
                    C=1.0,
                    random_state=seed,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def make_xgboost_classifier(seed: int = 42) -> XGBClassifier:
    """XGBoost with reasonable defaults for tabular biomedical data.

    No scaling needed (tree-based). Class imbalance handled via `sample_weight`
    at fit time (see `compute_sample_weights`).
    """
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="multi:softprob",
        num_class=N_CLASSES,
        eval_metric="mlogloss",
        random_state=seed,
        tree_method="hist",
        verbosity=0,
    )


def compute_sample_weights(y: np.ndarray) -> np.ndarray:
    """Inverse-frequency sample weights to handle class imbalance."""
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    inv = 1.0 / np.maximum(counts, 1.0)
    inv = inv / inv.sum() * N_CLASSES  # normalise so mean weight ≈ 1
    return inv[y]


def build_baseline_specs(cfg: CohortConfig, exclude_leaky: bool = False) -> list[BaselineSpec]:
    """Return the canonical set of baseline specifications.

    Parameters
    ----------
    cfg : cohort configuration
    exclude_leaky : if True, drop features flagged as `leaky_features` in the
        YAML (typically CDRSB and FAQ — clinical ratings used in DX assignment).
        This is the recommended setting for the MAIN supervised analysis.
    """
    demos = list(cfg.demographics)

    def feats(modality: str) -> list[str]:
        return list(cfg.features_of_clean(modality) if exclude_leaky
                    else cfg.features_of(modality))

    cog = feats("cognitive")
    apoe = feats("apoe")
    mri = feats("mri")
    fdg = feats("fdg_pet")
    av45 = feats("amyloid_pet")
    csf = feats("csf")

    cost = cfg.cost_vector

    specs = [
        BaselineSpec(
            name="MajorityClass",
            feature_columns=[],
            modalities_used=[],
            cost=0.0,
        ),
        BaselineSpec(
            name="LR_Demographics",
            feature_columns=demos,
            modalities_used=[],
            cost=0.0,
        ),
        BaselineSpec(
            name="LR_Demo+Cognitive",
            feature_columns=demos + cog,
            modalities_used=["cognitive"],
            cost=cost["cognitive"],
        ),
        BaselineSpec(
            name="XGB_Demo+Cognitive+APOE",
            feature_columns=demos + cog + apoe,
            modalities_used=["cognitive", "apoe"],
            cost=cost["cognitive"] + cost["apoe"],
        ),
        BaselineSpec(
            name="XGB_Demo+Cognitive+APOE+MRI",
            feature_columns=demos + cog + apoe + mri,
            modalities_used=["cognitive", "apoe", "mri"],
            cost=cost["cognitive"] + cost["apoe"] + cost["mri"],
        ),
        BaselineSpec(
            name="XGB_FullInfo",
            feature_columns=demos + cog + apoe + mri + fdg + av45 + csf,
            modalities_used=["cognitive", "apoe", "mri", "fdg_pet", "amyloid_pet", "csf"],
            cost=sum(cost.values()),
        ),
    ]
    return specs


def fit_predict_baseline(
    spec: BaselineSpec,
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a baseline on `train_df` and produce `(y_true, y_proba)` on `eval_df`.

    Routing rule:
    - MajorityClass:                          empirical class frequencies, no fit
    - LR_*:                                   Logistic Regression with StandardScaler
    - XGB_* (more than just demos+cognitive): XGBoost with class weights
    """
    y_train = train_df["DX3_int"].to_numpy()
    y_eval = eval_df["DX3_int"].to_numpy()

    if spec.name == "MajorityClass":
        proba = majority_class_proba(y_train, n=len(eval_df))
        return y_eval, proba

    X_train = train_df[spec.feature_columns].to_numpy(dtype=float)
    X_eval = eval_df[spec.feature_columns].to_numpy(dtype=float)

    if spec.name.startswith("LR_"):
        model = make_logistic_regression_pipeline(seed=seed)
        model.fit(X_train, y_train)
    else:  # XGB_*
        model = make_xgboost_classifier(seed=seed)
        sw = compute_sample_weights(y_train)
        model.fit(X_train, y_train, sample_weight=sw)

    proba = model.predict_proba(X_eval)
    return y_eval, proba
