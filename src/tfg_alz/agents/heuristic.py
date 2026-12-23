from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


# Map modality name → action index. Order must match configs/cohort.yaml.
MODALITY_ACTION: dict[str, int] = {
    "cognitive": 0,
    "apoe": 1,
    "mri": 2,
    "fdg_pet": 3,
    "amyloid_pet": 4,
    "csf": 5,
}

# Diagnosis actions: 6 = NC, 7 = MCI, 8 = AD. Class indices must match the
# label encoding used by the env (NC=0, MCI=1, AD=2).
DIAGNOSE_BASE = 6


@dataclass
class HeuristicPolicy:

    name: str
    modality_sequence: Sequence[str]
    classifier: BaseEstimator
    feature_indices: Sequence[int]

    def act(self, obs: np.ndarray, info: dict) -> int:
        """Choose the next action for the given observation."""
        mask = np.asarray(info["action_mask"])

        # Phase 1 — acquire the next modality in the sequence that we
        # haven't acquired yet. The env masks already-acquired modalities,
        # so an action's mask bit being True means "still allowed".
        for modality in self.modality_sequence:
            action = MODALITY_ACTION[modality]
            if bool(mask[action]):
                return action

        # Phase 2 — all required modalities are now acquired. Diagnose.
        n_features = len(obs) - 6
        features = obs[:n_features][list(self.feature_indices)]
        pred = int(self.classifier.predict(features.reshape(1, -1))[0])
        return DIAGNOSE_BASE + pred



def build_heuristic(
    name: str,
    modality_sequence: Sequence[str],
    train_df: pd.DataFrame,
    feature_columns: Sequence[str],
    column_to_modality: dict[str, str],
    label_column: str = "DX_3class",
    classifier_kind: str = "xgboost",
    seed: int = 42,
) -> HeuristicPolicy:
    # 1. Determine which columns the classifier will see: demographics
    # (always available) + features from each requested modality.
    visible_modalities = {"demographics", *modality_sequence}
    visible_columns = [
        col for col in feature_columns
        if column_to_modality.get(col) in visible_modalities
    ]
    visible_indices = [feature_columns.index(c) for c in visible_columns]

    # 2. Train the classifier on the visible columns.
    X_train = train_df[visible_columns].to_numpy()
    y_train = train_df[label_column].to_numpy()

    if classifier_kind == "xgboost":
        clf: BaseEstimator = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            objective="multi:softprob",
            num_class=3,
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )
    elif classifier_kind == "logreg":
        clf = LogisticRegression(
            max_iter=2000, multi_class="multinomial",
            random_state=seed, n_jobs=1,
        )
    else:
        raise ValueError(f"unknown classifier_kind: {classifier_kind}")

    clf.fit(X_train, y_train)

    return HeuristicPolicy(
        name=name,
        modality_sequence=modality_sequence,
        classifier=clf,
        feature_indices=visible_indices,
    )



SUGGESTED_HEURISTICS: list[tuple[str, list[str]]] = [
    ("demographics_only",             []),
    ("cognitive_only",                ["cognitive"]),
    ("cognitive_apoe",                ["cognitive", "apoe"]),
    ("cognitive_mri",                 ["cognitive", "mri"]),
    ("cognitive_mri_amyloid_pet",     ["cognitive", "mri", "amyloid_pet"]),
    ("full_panel",                    ["cognitive", "apoe", "mri",
                                       "fdg_pet", "amyloid_pet", "csf"]),
]