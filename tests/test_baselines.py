"""Tests for the supervised baselines module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfg_alz.baselines import build_baseline_specs, fit_predict_baseline
from tfg_alz.data import load_feature_config
from tfg_alz.eval import compute_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
COHORT_CFG = REPO_ROOT / "configs" / "cohort.yaml"
TRAIN_CSV = REPO_ROOT / "data" / "splits" / "cohort_a_train.csv"
TEST_CSV = REPO_ROOT / "data" / "splits" / "cohort_a_test.csv"

requires_splits = pytest.mark.skipif(
    not (TRAIN_CSV.exists() and TEST_CSV.exists()),
    reason="Splits not yet generated. Run scripts/01 and 02 first.",
)


@pytest.fixture(scope="module")
def cfg():
    return load_feature_config(COHORT_CFG)


def test_leaky_features_declared(cfg):
    """The cognitive modality must declare CDRSB and FAQ as leaky."""
    cognitive = next(m for m in cfg.modalities if m.name == "cognitive")
    assert set(cognitive.leaky_features) == {"CDRSB", "FAQ"}
    assert set(cognitive.clean_features()) == set(cognitive.features) - {"CDRSB", "FAQ"}


def test_build_baseline_specs_two_modes(cfg):
    """`exclude_leaky=True` should produce smaller feature sets for cognitive-using baselines."""
    full = build_baseline_specs(cfg, exclude_leaky=False)
    clean = build_baseline_specs(cfg, exclude_leaky=True)

    assert len(full) == len(clean)
    for f_spec, c_spec in zip(full, clean, strict=True):
        assert f_spec.name == c_spec.name
        assert f_spec.cost == c_spec.cost
        # The clean version has fewer features whenever the cognitive modality
        # is used (because CDRSB and FAQ are removed)
        if "cognitive" in f_spec.modalities_used:
            assert len(c_spec.feature_columns) < len(f_spec.feature_columns)
            assert "CDRSB" not in c_spec.feature_columns
            assert "FAQ" not in c_spec.feature_columns
            # But CDRSB and FAQ SHOULD be in the full version
            assert "CDRSB" in f_spec.feature_columns
            assert "FAQ" in f_spec.feature_columns
        else:
            # Baselines that don't use cognitive are unchanged
            assert c_spec.feature_columns == f_spec.feature_columns


@requires_splits
def test_baselines_end_to_end(cfg):
    """Sanity: clean baselines beat majority class and demographics-only."""
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    specs = build_baseline_specs(cfg, exclude_leaky=True)

    aucs: dict[str, float] = {}
    for spec in specs:
        y_eval, proba = fit_predict_baseline(spec, train_df, test_df, seed=42)
        m = compute_metrics(y_eval, proba)
        aucs[spec.name] = m.auc_macro

    # Majority class must produce AUC = 0.5 (or close)
    assert abs(aucs["MajorityClass"] - 0.5) < 0.02

    # Adding cognitive should bring at least +0.2 AUC over demographics-only
    assert aucs["LR_Demo+Cognitive"] > aucs["LR_Demographics"] + 0.2

    # Full info should not be drastically worse than cognitive-only (clean setup)
    assert aucs["XGB_FullInfo"] >= aucs["LR_Demo+Cognitive"] - 0.03
