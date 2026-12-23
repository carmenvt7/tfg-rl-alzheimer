"""Unit tests for the diagnostic environment and its helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfg_alz.agents import RandomMaskAwarePolicy
from tfg_alz.data import (
    CLASS_LABELS,
    feature_columns_in_order,
    load_feature_config,
)
from tfg_alz.env import DiagnosticEnv, EnvConfig, Standardizer

COHORT_CFG_PATH = Path("configs/cohort.yaml")


@pytest.fixture(scope="module")
def cfg():
    return load_feature_config(COHORT_CFG_PATH)


@pytest.fixture(scope="module")
def train_df(cfg):
    path = Path("data/splits") / f"{cfg.name}_train.csv"
    if not path.exists():
        pytest.skip(
            f"{path} not found — run scripts/01_build_dataset.py and "
            f"02_make_splits.py first."
        )
    return pd.read_csv(path)


def _feature_cols(cfg, exclude_leaky: bool) -> list[str]:
    cols = feature_columns_in_order(cfg)
    if exclude_leaky:
        leaky = set(cfg.all_leaky_features())
        cols = [c for c in cols if c not in leaky]
    return cols


@pytest.fixture(scope="module")
def feature_cols_clean(cfg):
    return _feature_cols(cfg, exclude_leaky=True)


@pytest.fixture(scope="module")
def feature_cols_full(cfg):
    return _feature_cols(cfg, exclude_leaky=False)


@pytest.fixture(scope="module")
def scaler_clean(train_df, feature_cols_clean):
    return Standardizer.fit(train_df, feature_cols_clean)


@pytest.fixture
def env_clean(train_df, cfg, scaler_clean):
    return DiagnosticEnv(
        cohort_df=train_df, cfg=cfg,
        standardizer=scaler_clean, env_cfg=EnvConfig(exclude_leaky=True),
    )


def _synthetic_cohort(cfg, n_per_class: int = 5, seed: int = 0) -> pd.DataFrame:
    """Build a tiny in-memory DataFrame with known labels for masking/reward tests."""
    rng = np.random.default_rng(seed)
    all_cols = list(cfg.demographics) + list(cfg.all_acquirable_features())
    n = n_per_class * len(CLASS_LABELS)
    data = {col: rng.normal(size=n).astype(np.float64) for col in all_cols}
    labels = np.repeat(np.arange(len(CLASS_LABELS)), n_per_class)
    df = pd.DataFrame(data)
    df["DX3_int"] = labels
    df["DX3"] = [CLASS_LABELS[i] for i in labels]
    df["RID"] = np.arange(n)
    return df


def test_standardizer_train_mean_zero(scaler_clean, train_df, feature_cols_clean):
    """After fit on train, transform(train) has per-column mean ≈ 0, std ≈ 1."""
    transformed = scaler_clean.transform(train_df)
    assert transformed.shape == (len(train_df), len(feature_cols_clean))
    assert np.allclose(transformed.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(transformed.std(axis=0), 1.0, atol=1e-6)


def test_standardizer_rejects_missing_columns(train_df):
    with pytest.raises(KeyError):
        Standardizer.fit(train_df, ["NOT_A_REAL_COLUMN"])


def test_standardizer_transform_row_matches_batch(scaler_clean, train_df, feature_cols_clean):
    """transform_row(values) == transform(df)[i] for the same row."""
    batch = scaler_clean.transform(train_df.iloc[:3])
    row0 = train_df.iloc[0][feature_cols_clean].to_numpy(dtype=np.float64)
    single = scaler_clean.transform_row(row0)
    assert np.allclose(single, batch[0], atol=1e-12)


def test_observation_shape_clean(env_clean):
    """In clean mode: 3 demo + 21 acquirable + 6 mask = 30."""
    expected = env_clean.n_features + env_clean.n_modalities
    assert env_clean.observation_space.shape == (expected,)
    assert env_clean.n_features == 3 + 21  # 3 demo + 8 cog + 1 apoe + 7 mri + 1 fdg + 1 amyloid + 3 csf
    assert env_clean.observation_space.shape == (30,)
    obs, _info = env_clean.reset(seed=0)
    assert obs.shape == (30,)
    assert obs.dtype == np.float32


def test_observation_shape_full(train_df, cfg, feature_cols_full):
    """In full mode (CDRSB + FAQ included): 3 + 23 + 6 = 32."""
    scaler = Standardizer.fit(train_df, feature_cols_full)
    env = DiagnosticEnv(
        cohort_df=train_df, cfg=cfg,
        standardizer=scaler, env_cfg=EnvConfig(exclude_leaky=False),
    )
    assert env.observation_space.shape == (32,)


def test_standardizer_mismatch_raises(train_df, cfg, feature_cols_clean):
    """Env construction must reject a standardiser fitted on the wrong columns."""
    scaler_full = Standardizer.fit(
        train_df, _feature_cols(cfg, exclude_leaky=False),
    )
    with pytest.raises(ValueError, match="Standardizer columns"):
        DiagnosticEnv(
            cohort_df=train_df, cfg=cfg,
            standardizer=scaler_full,
            env_cfg=EnvConfig(exclude_leaky=True),  # mode mismatch
        )


def test_action_space_size(env_clean):
    """6 acquire + 3 diagnose = 9 actions."""
    assert env_clean.action_space.n == 9
    assert env_clean.n_actions == 9
    assert len(env_clean.action_names) == 9


def test_reset_reveals_only_demographics(env_clean, cfg):
    """After reset, only the demographic prefix is observed; mask is all-False."""
    obs, info = env_clean.reset(seed=0)
    n_demo = len(cfg.demographics)
    n_feat = env_clean.n_features
    n_mod = env_clean.n_modalities

    # Demographics (first n_demo entries) are real values; acquirable region is 0.
    assert not np.allclose(obs[:n_demo], 0.0)  # demographic values are revealed
    assert np.allclose(obs[n_demo:n_feat], 0.0)  # acquirable features hidden
    # Mask portion is all zeros.
    assert np.allclose(obs[n_feat:n_feat + n_mod], 0.0)
    # info exposes the mask as boolean.
    assert info["action_mask"].dtype == np.bool_
    assert info["action_mask"].all()  # nothing acquired yet → all 9 actions valid
    assert info["step"] == 0


def test_reset_with_patient_idx(env_clean):
    """Deterministic replay via options=dict(patient_idx=...)."""
    obs1, info1 = env_clean.reset(seed=0, options={"patient_idx": 5})
    obs2, info2 = env_clean.reset(seed=999, options={"patient_idx": 5})
    assert info1["patient_idx"] == 5
    assert info2["patient_idx"] == 5
    np.testing.assert_array_equal(obs1, obs2)


def test_acquire_reveals_features_and_sets_mask(env_clean):
    """Pedir modalidad k revela sus features y marca el bit k de la máscara."""
    obs, info = env_clean.reset(seed=0)
    n_feat = env_clean.n_features
    n_mod = env_clean.n_modalities

    # Acquire modality 0 (cognitive, smallest cost)
    obs2, reward, terminated, truncated, info2 = env_clean.step(0)
    assert not terminated
    assert not truncated
    assert reward == -env_clean.env_cfg.lambda_cost * env_clean.costs[0]
    # The mask bit for slot 0 is now True
    assert info2["modalities_acquired"][0]
    assert not info2["modalities_acquired"][1:].any()
    # The mask portion of the observation reflects this
    assert obs2[n_feat] == 1.0  # mask slot 0
    assert obs2[n_feat + 1:].sum() == 0.0  # other mask slots still 0
    # The cognitive feature slice in obs2 must equal the patient's true
    # standardised feature values for that modality.
    sl = env_clean._modality_slices["cognitive"]
    expected = env_clean._patient_features_full[sl]
    np.testing.assert_array_equal(obs2[sl], expected)


def test_acquire_twice_is_invalid(env_clean):
    """Pedir la misma modalidad dos veces: la máscara la rechaza → penalización -1.0."""
    env_clean.reset(seed=0)
    env_clean.step(0)  # cognitive
    obs, reward, terminated, truncated, info = env_clean.step(0)  # again
    assert reward == env_clean.env_cfg.r_invalid
    assert not terminated
    assert info.get("invalid_action") is True


def test_step_counter_does_not_advance_on_invalid(env_clean):
    """Una acción inválida no incrementa step ni cambia el patient_idx."""
    env_clean.reset(seed=0)
    _, _, _, _, info_a = env_clean.step(0)  # valid
    step_before = info_a["step"]
    _, _, _, _, info_b = env_clean.step(0)  # invalid (already acquired)
    assert info_b["step"] == step_before
    assert info_b.get("invalid_action") is True


def test_diagnosis_terminates_episode(cfg):
    """Cualquier acción de diagnóstico cierra el episodio."""
    df = _synthetic_cohort(cfg)
    cols = _feature_cols(cfg, exclude_leaky=True)
    scaler = Standardizer.fit(df, cols)
    env = DiagnosticEnv(df, cfg, scaler, EnvConfig(exclude_leaky=True))
    env.reset(seed=0, options={"patient_idx": 0})  # synthetic patient 0 has label NC
    _, _, terminated, _, info = env.step(6)  # diagnose NC
    assert terminated
    assert info["predicted_label"] == 0
    assert info["true_label"] == 0
    assert info["correct"] is True


def test_correct_diagnosis_reward(cfg):
    """Diagnóstico correcto → +R_correct."""
    df = _synthetic_cohort(cfg)
    cols = _feature_cols(cfg, exclude_leaky=True)
    scaler = Standardizer.fit(df, cols)
    env_cfg = EnvConfig(exclude_leaky=True, r_correct=10.0, r_wrong=10.0)
    env = DiagnosticEnv(df, cfg, scaler, env_cfg)
    env.reset(seed=0, options={"patient_idx": 0})  # NC patient
    _, reward, _, _, info = env.step(6)  # diagnose NC
    assert reward == 10.0
    assert info["correct"]


def test_wrong_diagnosis_reward(cfg):
    """Diagnóstico incorrecto → -R_wrong."""
    df = _synthetic_cohort(cfg)
    cols = _feature_cols(cfg, exclude_leaky=True)
    scaler = Standardizer.fit(df, cols)
    env_cfg = EnvConfig(exclude_leaky=True, r_correct=10.0, r_wrong=10.0)
    env = DiagnosticEnv(df, cfg, scaler, env_cfg)
    env.reset(seed=0, options={"patient_idx": 0})  # NC patient
    _, reward, _, _, info = env.step(8)  # diagnose AD (wrong)
    assert reward == -10.0
    assert not info["correct"]


def test_mask_forces_diagnosis_after_six_acquisitions(env_clean):
    """Tras pedir las 6 modalidades, la máscara solo permite acciones 6, 7, 8."""
    env_clean.reset(seed=0)
    for k in range(6):
        _, _, _, _, info = env_clean.step(k)
    # Now all 6 modalities acquired; mask should be False on [0..5], True on [6..8]
    expected = np.array([False] * 6 + [True] * 3)
    np.testing.assert_array_equal(info["action_mask"], expected)


def test_diagnosis_allowed_from_step_zero(env_clean):
    """D-11: el agente puede diagnosticar antes de adquirir ninguna modalidad."""
    _, info = env_clean.reset(seed=0)
    assert info["action_mask"][6]
    assert info["action_mask"][7]
    assert info["action_mask"][8]
    _, _, terminated, _, _ = env_clean.step(7)  # diagnose MCI immediately
    assert terminated


def test_random_policy_never_invalid(env_clean):
    """En N=200 episodios, una política mask-aware nunca produce acción inválida."""
    policy = RandomMaskAwarePolicy(env_clean.action_space.n, seed=42)
    invalid_count = 0
    seed_rng = np.random.default_rng(0)
    for _ in range(200):
        obs, info = env_clean.reset(seed=int(seed_rng.integers(0, 2**31 - 1)))
        terminated = truncated = False
        while not (terminated or truncated):
            a = policy.act(obs, info["action_mask"])
            obs, _r, terminated, truncated, info = env_clean.step(a)
            if info.get("invalid_action"):
                invalid_count += 1
    assert invalid_count == 0


def test_episode_lengths_within_cap(env_clean):
    """Todas las trayectorias respetan max_episode_steps."""
    policy = RandomMaskAwarePolicy(env_clean.action_space.n, seed=42)
    seed_rng = np.random.default_rng(0)
    for _ in range(100):
        obs, info = env_clean.reset(seed=int(seed_rng.integers(0, 2**31 - 1)))
        ep_len = 0
        terminated = truncated = False
        while not (terminated or truncated):
            a = policy.act(obs, info["action_mask"])
            obs, _r, terminated, truncated, info = env_clean.step(a)
            ep_len += 1
        assert 1 <= ep_len <= env_clean.env_cfg.max_episode_steps


def test_standardizer_is_fitted_only_on_train(cfg, train_df):
    """Smoke test: fitting on a different DataFrame yields different stats — confirming
    the standardiser is parameterised by its training data and not, say, secretly
    pulling stats from a global cache."""
    cols = _feature_cols(cfg, exclude_leaky=True)
    scaler_a = Standardizer.fit(train_df, cols)
    # Fit on the first half only — stats should differ
    half = train_df.iloc[: len(train_df) // 2]
    scaler_b = Standardizer.fit(half, cols)
    assert not np.allclose(scaler_a.mean, scaler_b.mean)
