from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
import yaml
from gymnasium import spaces

from tfg_alz.data.features import CLASS_LABELS, LABEL_TO_INT, CohortConfig
from tfg_alz.env.standardizer import Standardizer

logger = logging.getLogger(__name__)

#: Number of diagnostic classes. Hard-coded because the ternary task is a
#: design decision (D-01), not a tunable hyperparameter.
N_CLASSES: int = len(CLASS_LABELS)  # 3



@dataclass(frozen=True)
class EnvConfig:
    # ---- D-10: reward shape ----
    lambda_cost: float = 1.0       #: multiplier on acquisition costs
    r_correct: float = 10.0        #: reward for correct terminal diagnosis
    r_wrong: float = 10.0          #: |reward| for incorrect terminal diagnosis

    # ---- D-12: defensive penalty for an action the mask forbids ----
    r_invalid: float = -1.0

    # ---- D-13: cohort mode ----
    exclude_leaky: bool = True     #: drop CDRSB / FAQ from the observation

    # ---- D-16: hard cap on episode steps ----
    max_episode_steps: int = 7

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "EnvConfig":
        """Load env hyperparameters from `configs/env.yaml`."""
        with Path(yaml_path).open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls(**data["env"])


class DiagnosticEnv(gym.Env):
    metadata = {"render_modes": []}
    def __init__(
        self,
        cohort_df: pd.DataFrame,
        cfg: CohortConfig,
        standardizer: Standardizer,
        env_cfg: EnvConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.env_cfg = env_cfg or EnvConfig()

        # ---- 1. Resolve the columns visible to the agent ----
        self.feature_columns: tuple[str, ...] = self._resolve_feature_columns()
        self.n_features: int = len(self.feature_columns)
        self.n_modalities: int = len(cfg.modalities)
        self.n_actions: int = self.n_modalities + N_CLASSES  # 9

        # Costs aligned with acquisition actions 0 .. n_modalities-1
        self.costs: np.ndarray = np.array(
            [m.cost for m in cfg.modalities], dtype=np.float64,
        )

        # Per-modality slice in `feature_columns` for fast reveal on acquisition
        self._modality_slices: dict[str, slice] = self._compute_modality_slices()

        # ---- 2. Validate standardiser alignment ----
        if standardizer.columns != self.feature_columns:
            raise ValueError(
                "Standardizer columns do not match env feature columns.\n"
                f"  Env expects ({len(self.feature_columns)} cols): "
                f"{self.feature_columns[:3]}...\n"
                f"  Standardizer has ({len(standardizer.columns)} cols): "
                f"{standardizer.columns[:3]}..."
            )
        self.standardizer = standardizer

        # ---- 3. Pre-standardise the whole cohort once, in canonical column order ----
        self._patient_matrix: np.ndarray = standardizer.transform(cohort_df).astype(np.float32)
        self._labels: np.ndarray = self._extract_labels(cohort_df)
        self.n_patients: int = len(self._patient_matrix)
        if self.n_patients == 0:
            raise ValueError("cohort_df is empty.")

        # ---- 4. Gym spaces ----
        # obs = [observed_features (n_features) | acquisition_mask (n_modalities)]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.n_features + self.n_modalities,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.n_actions)

        # ---- 5. Episode-local state (populated by reset()) ----
        self._patient_idx: int = -1
        self._true_label: int = -1
        self._patient_features_full: np.ndarray = np.zeros(self.n_features, dtype=np.float32)
        self._observed: np.ndarray = np.zeros(self.n_features, dtype=np.float32)
        self._mask: np.ndarray = np.zeros(self.n_modalities, dtype=np.bool_)
        self._step_count: int = 0

    # ------------------------------------------------------------------ setup helpers

    def _resolve_feature_columns(self) -> tuple[str, ...]:
        cols: list[str] = list(self.cfg.demographics)
        for m in self.cfg.modalities:
            if self.env_cfg.exclude_leaky:
                cols.extend(f for f in m.features if f not in m.leaky_features)
            else:
                cols.extend(m.features)
        return tuple(cols)

    def _compute_modality_slices(self) -> dict[str, slice]:
        """Per-modality slice into `feature_columns` (used to reveal features on acquisition)."""
        slices: dict[str, slice] = {}
        cursor = len(self.cfg.demographics)
        for m in self.cfg.modalities:
            n = len(m.clean_features()) if self.env_cfg.exclude_leaky else len(m.features)
            slices[m.name] = slice(cursor, cursor + n)
            cursor += n
        assert cursor == self.n_features, (
            f"Slice cursor {cursor} != n_features {self.n_features}"
        )
        return slices

    def _extract_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Return integer labels from `DX3_int` if present, otherwise map `DX3`."""
        if "DX3_int" in df.columns:
            return df["DX3_int"].to_numpy(dtype=np.int64)
        if "DX3" in df.columns:
            mapped = df["DX3"].map(LABEL_TO_INT)
            if mapped.isna().any():
                unknown = df["DX3"][mapped.isna()].unique().tolist()
                raise ValueError(
                    f"DX3 contains values outside of CLASS_LABELS: {unknown}"
                )
            return mapped.to_numpy(dtype=np.int64)
        raise KeyError(
            "cohort_df must contain a 'DX3_int' or 'DX3' label column."
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        # D-15: episode = one visit, sampled uniformly with replacement.
        # `options["patient_idx"]` allows deterministic replay for tests/eval.
        if options is not None and "patient_idx" in options:
            self._patient_idx = int(options["patient_idx"])
            if not 0 <= self._patient_idx < self.n_patients:
                raise IndexError(
                    f"patient_idx {self._patient_idx} out of range "
                    f"[0, {self.n_patients})"
                )
        else:
            self._patient_idx = int(self.np_random.integers(0, self.n_patients))

        self._patient_features_full = self._patient_matrix[self._patient_idx]
        self._true_label = int(self._labels[self._patient_idx])

        # Demographics are always observed at episode start (free, no action).
        self._observed = np.zeros(self.n_features, dtype=np.float32)
        demo_end = len(self.cfg.demographics)
        self._observed[:demo_end] = self._patient_features_full[:demo_end]

        # Nothing acquired yet.
        self._mask = np.zeros(self.n_modalities, dtype=np.bool_)
        self._step_count = 0

        return self._build_obs(), self._build_info()
 
    def action_masks(self) -> np.ndarray:
        """Return the current action mask. Required by sb3-contrib MaskablePPO."""
        return self._compute_action_mask()
        
    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(
                f"Action {action} out of range [0, {self.n_actions})"
            )

        action_mask = self._compute_action_mask()

        # D-12: invalid action — defensive penalty, state unchanged.
        if not action_mask[action]:
            info = self._build_info()
            info["invalid_action"] = True
            return (
                self._build_obs(),
                float(self.env_cfg.r_invalid),
                False,
                False,
                info,
            )

        self._step_count += 1
        terminated = False
        predicted: int | None = None

        if action < self.n_modalities:
            # Acquire modality k
            mod = self.cfg.modalities[action]
            sl = self._modality_slices[mod.name]
            self._observed[sl] = self._patient_features_full[sl]
            self._mask[action] = True
            reward = -float(self.env_cfg.lambda_cost) * float(self.costs[action])
        else:
            # Diagnose
            predicted = action - self.n_modalities  # 0=NC, 1=MCI, 2=AD
            if predicted == self._true_label:
                reward = float(self.env_cfg.r_correct)
            else:
                reward = -float(self.env_cfg.r_wrong)
            terminated = True

        # D-16: safety net. In practice this never triggers because after 6
        # acquisitions the mask forces a diagnosis. Kept as a defensive
        # invariant to surface bugs in policies that ignore the mask.
        truncated = (
            self._step_count >= self.env_cfg.max_episode_steps
            and not terminated
        )

        info = self._build_info()
        if terminated:
            info["true_label"] = self._true_label
            info["predicted_label"] = predicted
            info["correct"] = (predicted == self._true_label)

        return self._build_obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------ internals

    def _compute_action_mask(self) -> np.ndarray:
        mask = np.ones(self.n_actions, dtype=np.bool_)
        mask[: self.n_modalities] = ~self._mask
        return mask

    def _build_obs(self) -> np.ndarray:
        """Concatenate observed features and the modality acquisition mask."""
        mask_f32 = self._mask.astype(np.float32)
        return np.concatenate([self._observed, mask_f32], axis=0)

    def _build_info(self) -> dict[str, Any]:
        return {
            "action_mask": self._compute_action_mask().copy(),
            "step": self._step_count,
            "modalities_acquired": self._mask.copy(),
            "patient_idx": self._patient_idx,
        }


    @property
    def action_names(self) -> list[str]:
        """Human-readable name for each action slot. Useful in logs and tests."""
        names = [f"acquire:{m.name}" for m in self.cfg.modalities]
        names.extend(f"diagnose:{lbl}" for lbl in CLASS_LABELS)
        return names

    def render(self) -> None:
        # No rendering mode supported — this is a tabular MDP.
        return None
