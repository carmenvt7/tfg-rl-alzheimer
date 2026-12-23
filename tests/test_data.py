"""Tests for the data pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from tfg_alz.data import (
    LABEL_TO_INT,
    build_cohort_a,
    load_feature_config,
    load_raw_tadpole,
    make_subject_splits,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = REPO_ROOT / "data" / "raw" / "TADPOLE_D1_D2.csv"
COHORT_CFG = REPO_ROOT / "configs" / "cohort.yaml"

requires_raw = pytest.mark.skipif(
    not RAW_CSV.exists(),
    reason=f"Raw TADPOLE CSV not present at {RAW_CSV} (Data Use Agreement protected).",
)


@pytest.fixture(scope="module")
def cfg():
    return load_feature_config(COHORT_CFG)


def test_config_loads(cfg):
    """Config has the expected modalities and demographics."""
    assert cfg.name == "cohort_a"
    assert set(cfg.modality_names) == {"cognitive", "apoe", "mri", "fdg_pet", "amyloid_pet", "csf"}
    assert "AGE" in cfg.demographics
    assert "PTGENDER" in cfg.demographics
    assert "PTEDUCAT" in cfg.demographics
    # Costs are strictly positive and the cognitive modality is the cheapest reference
    costs = cfg.cost_vector
    assert costs["cognitive"] == 1.0
    for c in costs.values():
        assert c > 0


def test_label_space():
    """The label space is fixed at NC < MCI < AD with 0/1/2 encoding."""
    assert LABEL_TO_INT == {"NC": 0, "MCI": 1, "AD": 2}


@requires_raw
def test_build_cohort_a(cfg):
    """Cohort A construction runs and produces sensible output."""
    raw = load_raw_tadpole(RAW_CSV)
    cohort = build_cohort_a(raw, cfg)

    # Expected from Phase 1 actual run (loose bounds — fail loudly if drift is large)
    assert 700 <= len(cohort) <= 1100, (
        f"Cohort A size {len(cohort)} outside expected range — investigate."
    )
    assert cohort["RID"].nunique() >= 600

    # All three classes present
    assert set(cohort["DX3"].unique()) == {"NC", "MCI", "AD"}

    # No NaN in any acquirable feature
    feature_cols = list(cfg.demographics) + list(cfg.all_acquirable_features())
    assert cohort[feature_cols].isna().sum().sum() == 0

    # Integer label is consistent with string label
    for label, idx in LABEL_TO_INT.items():
        sub = cohort[cohort["DX3"] == label]
        assert (sub["DX3_int"] == idx).all()


@requires_raw
def test_subject_splits_no_leakage(cfg):
    """Splits respect subject-level integrity and stratification."""
    raw = load_raw_tadpole(RAW_CSV)
    cohort = build_cohort_a(raw, cfg)

    assignment = make_subject_splits(
        cohort,
        train_frac=0.7,
        val_frac=0.15,
        test_frac=0.15,
        stratify_by="DX_bl3",
        group_column="RID",
        seed=42,
    )

    train_rids = set(assignment.train["RID"])
    val_rids = set(assignment.val["RID"])
    test_rids = set(assignment.test["RID"])

    # No leakage at all
    assert train_rids.isdisjoint(val_rids)
    assert train_rids.isdisjoint(test_rids)
    assert val_rids.isdisjoint(test_rids)

    # All subjects accounted for
    assert (train_rids | val_rids | test_rids) == set(cohort["RID"])

    # Each split contains all three classes (stratification worked)
    for split_df in (assignment.train, assignment.val, assignment.test):
        assert set(split_df["DX3"].unique()) == {"NC", "MCI", "AD"}
