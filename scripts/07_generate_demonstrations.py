from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from tfg_alz.agents.heuristic import SUGGESTED_HEURISTICS, build_heuristic
from tfg_alz.data import load_feature_config
from tfg_alz.env import DiagnosticEnv, EnvConfig, Standardizer
from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.demonstrations")


def build_column_to_modality(cohort_cfg) -> dict[str, str]:
    """Map every feature column to its modality group ('demographics' or
    one of the six acquisition modalities)."""
    mapping: dict[str, str] = {}
    for col in cohort_cfg.demographics:
        mapping[col] = "demographics"
    for modality in cohort_cfg.modalities:
        for feat in modality.features:
            mapping[feat] = modality.name
    return mapping


def reset_to_visit(env, patient_idx: int):
    """Reset env to a specific visit by its row index in the cohort DataFrame.

    The env supports options["patient_idx"] for deterministic replay, which
    is exactly what we need: every heuristic visits every patient in the
    same order, so trajectories are directly comparable across heuristics.
    """
    return env.reset(options={"patient_idx": int(patient_idx)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-config", type=Path, default=Path("configs/cohort.yaml"))
    parser.add_argument("--env-config",    type=Path, default=Path("configs/env.yaml"))
    parser.add_argument("--root",          type=Path, default=Path("."))
    parser.add_argument("--output-dir",    type=Path, default=Path("runs/demonstrations"))
    parser.add_argument("--exclude-leaky", action="store_true", default=True,
                        help="Exclude CDRSB and FAQ from predictors (main analysis).")
    parser.add_argument("--label-column",  type=str, default="DX3_int")
    parser.add_argument("--seed",          type=int, default=42)
    args = parser.parse_args()

    setup_logging()

    cohort_cfg = load_feature_config(args.cohort_config)
    env_cfg    = EnvConfig.from_yaml(args.env_config)

    # ---- Load train split -------------------------------------------------
    splits_dir = args.root / cohort_cfg.paths["splits_dir"]
    train_df = pd.read_csv(splits_dir / f"{cohort_cfg.name}_train.csv")
    logger.info("Loaded train: %d visits, %d subjects",
                len(train_df), train_df["RID"].nunique())

    # ---- Build the feature column list in env-observation order -----------
    # Order: demographics first, then each modality block.
    leaky = set(cohort_cfg.all_leaky_features()) if args.exclude_leaky else set()
    feature_columns: list[str] = list(cohort_cfg.demographics)
    for modality in cohort_cfg.modalities:
        for feat in modality.features:
            if feat not in leaky:
                feature_columns.append(feat)

    column_to_modality = build_column_to_modality(cohort_cfg)

    # ---- Fit standardizer on train ---------------------------------------
    standardizer = Standardizer.fit(train_df, feature_columns)

    # Train DataFrame in z-score space, for fitting heuristic classifiers
    # consistent with what the env will emit at inference time.
    train_z = standardizer.transform(train_df)
    train_df_z = train_df.copy()
    train_df_z[feature_columns] = train_z

    # ---- Build the env ---------------------------------------------------
    env = DiagnosticEnv(
        cohort_df=train_df,
        cfg=cohort_cfg,
        standardizer=standardizer,
        env_cfg=env_cfg,
    )

    # ---- Build the heuristic policies ------------------------------------
    logger.info("Building %d heuristic policies", len(SUGGESTED_HEURISTICS))
    policies = []
    for name, modality_sequence in SUGGESTED_HEURISTICS:
        policy = build_heuristic(
            name=name,
            modality_sequence=modality_sequence,
            train_df=train_df_z,
            feature_columns=feature_columns,
            column_to_modality=column_to_modality,
            label_column=args.label_column,
            classifier_kind="xgboost",
            seed=args.seed,
        )
        policies.append(policy)
        logger.info("  '%s' acquires %d modalities, classifier sees %d features",
                    policy.name, len(policy.modality_sequence),
                    len(policy.feature_indices))

    # ---- Generate trajectories -------------------------------------------
    # The env was constructed with train_df; its internal patient_matrix
    # preserves the order of train_df, so patient_idx == train_df row index.
    rids = train_df["RID"].to_list()

    all_transitions: list[dict] = []
    per_policy: dict[str, dict] = defaultdict(lambda: {
        "n_trajectories": 0,
        "total_return": 0.0,
        "total_length": 0,
        "correct_diagnoses": 0,
        "action_counts": [0] * 9,
    })

    for policy in policies:
        logger.info("Generating trajectories with '%s'...", policy.name)
        for patient_idx, rid in enumerate(rids):
            obs, info = reset_to_visit(env, patient_idx)
            transitions = []
            done = False
            while not done:
                action = policy.act(obs, info)
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                transitions.append({
                    "obs":        obs.astype(np.float32, copy=True),
                    "action":     int(action),
                    "reward":     float(reward),
                    "terminated": bool(terminated),
                    "mask":       np.asarray(info["action_mask"]).astype(np.bool_, copy=True),
                    "policy":     policy.name,
                    "rid":        int(rid),
                })
                obs, info = next_obs, next_info
                done = terminated or truncated

            all_transitions.extend(transitions)

            # Stats
            stats = per_policy[policy.name]
            stats["n_trajectories"] += 1
            stats["total_return"]   += sum(t["reward"] for t in transitions)
            stats["total_length"]   += len(transitions)
            last = transitions[-1]
            if last["action"] >= 6 and last["reward"] > 0:
                stats["correct_diagnoses"] += 1
            for t in transitions:
                stats["action_counts"][t["action"]] += 1

    # ---- Persist transitions ---------------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)

    obs_arr    = np.stack([t["obs"]    for t in all_transitions])
    action_arr = np.array([t["action"] for t in all_transitions], dtype=np.int64)
    reward_arr = np.array([t["reward"] for t in all_transitions], dtype=np.float32)
    term_arr   = np.array([t["terminated"] for t in all_transitions], dtype=np.bool_)
    mask_arr   = np.stack([t["mask"]   for t in all_transitions])
    policy_arr = np.array([t["policy"] for t in all_transitions], dtype=object)
    rid_arr    = np.array([t["rid"]    for t in all_transitions], dtype=np.int64)

    out_npz = args.output_dir / "transitions.npz"
    np.savez_compressed(
        out_npz,
        obs=obs_arr, action=action_arr, reward=reward_arr,
        terminated=term_arr, mask=mask_arr,
        policy=policy_arr, rid=rid_arr,
        feature_columns=np.array(feature_columns, dtype=object),
    )
    logger.info("Wrote %s (%d transitions across %d (policy, visit) pairs)",
                out_npz, len(all_transitions), sum(s["n_trajectories"] for s in per_policy.values()))

    # ---- Persist summary -------------------------------------------------
    summary = {}
    for policy_name, stats in per_policy.items():
        n = max(stats["n_trajectories"], 1)
        summary[policy_name] = {
            "n_trajectories":  stats["n_trajectories"],
            "mean_return":     stats["total_return"] / n,
            "mean_length":     stats["total_length"] / n,
            "accuracy":        stats["correct_diagnoses"] / n,
            "action_counts":   stats["action_counts"],
        }

    out_json = args.output_dir / "summary.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Wrote %s", out_json)

    # ---- Console table ---------------------------------------------------
    print("\n=== DEMONSTRATION SET SUMMARY ===")
    print(f"{'Policy':<32} {'#Traj':>7} {'MeanLen':>8} {'MeanRet':>10} {'Acc':>7}")
    print("-" * 72)
    for name, s in summary.items():
        print(f"{name:<32} {s['n_trajectories']:>7} {s['mean_length']:>8.2f} "
              f"{s['mean_return']:>10.2f} {s['accuracy']:>7.3f}")


if __name__ == "__main__":
    main()