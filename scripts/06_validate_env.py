from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from tfg_alz.agents import RandomMaskAwarePolicy
from tfg_alz.data import (
    CLASS_LABELS,
    feature_columns_in_order,
    load_feature_config,
)
from tfg_alz.env import DiagnosticEnv, EnvConfig, Standardizer
from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.validate_env")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-config", type=Path, default=Path("configs/cohort.yaml"))
    parser.add_argument("--env-config", type=Path, default=Path("configs/env.yaml"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--n-episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/env_validation"))
    parser.add_argument(
        "--split", type=str, default="train",
        choices=["train", "val", "test"],
        help="Which split the environment samples patients from. The "
             "standardiser is always fitted on the train split regardless.",
    )
    args = parser.parse_args()

    setup_logging()

    cfg = load_feature_config(args.cohort_config)
    env_cfg = EnvConfig.from_yaml(args.env_config)
    logger.info(
        "Cohort: %s | mode: %s | reward: R+=%.1f R-=%.1f λ=%.2f",
        cfg.name,
        "clean" if env_cfg.exclude_leaky else "full",
        env_cfg.r_correct, env_cfg.r_wrong, env_cfg.lambda_cost,
    )

    # Load splits
    splits_dir = args.root / cfg.paths["splits_dir"]
    train_df = pd.read_csv(splits_dir / f"{cfg.name}_train.csv")
    target_df = pd.read_csv(splits_dir / f"{cfg.name}_{args.split}.csv")
    logger.info(
        "Train split: %d visits | %s split: %d visits",
        len(train_df), args.split, len(target_df),
    )

    # Fit standardiser ON TRAIN ONLY (D-03 leak protection)
    feature_cols = feature_columns_in_order(cfg)
    if env_cfg.exclude_leaky:
        leaky = set(cfg.all_leaky_features())
        feature_cols = [c for c in feature_cols if c not in leaky]
    scaler = Standardizer.fit(train_df, feature_cols)
    logger.info("Standardiser fitted on %d cols × %d train visits",
                scaler.n_features, len(train_df))

    # Build env and policy 
    env = DiagnosticEnv(
        cohort_df=target_df, cfg=cfg,
        standardizer=scaler, env_cfg=env_cfg,
    )
    policy = RandomMaskAwarePolicy(n_actions=env.action_space.n, seed=args.seed)
    logger.info(
        "Env built: obs shape %s | %d actions (%d acquire + %d diagnose)",
        env.observation_space.shape, env.action_space.n,
        env.n_modalities, len(CLASS_LABELS),
    )

    # Run N episodes 
    episode_lengths: list[int] = []
    episode_returns: list[float] = []
    diagnoses: list[int] = []
    true_labels: list[int] = []
    modality_request_counts: Counter[str] = Counter()
    invalid_action_count = 0
    truncated_count = 0
    n_modalities_per_episode: list[int] = []

    seed_rng = np.random.default_rng(args.seed)

    for _ in range(args.n_episodes):
        obs, info = env.reset(seed=int(seed_rng.integers(0, 2**31 - 1)))
        ep_return = 0.0
        ep_len = 0
        predicted: int | None = None
        terminated = False
        truncated = False
        n_acquired = 0
        while not (terminated or truncated):
            action = policy.act(obs, info["action_mask"])
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            ep_len += 1
            if info.get("invalid_action"):
                invalid_action_count += 1
            if action < env.n_modalities:
                modality_request_counts[env.cfg.modalities[action].name] += 1
                n_acquired += 1
            elif terminated:
                predicted = action - env.n_modalities

        if truncated and not terminated:
            truncated_count += 1
        episode_lengths.append(ep_len)
        episode_returns.append(ep_return)
        diagnoses.append(predicted if predicted is not None else -1)
        true_labels.append(int(info.get("true_label", -1)))
        n_modalities_per_episode.append(n_acquired)

    # Aggregate stats
    diagnoses_arr = np.array(diagnoses)
    true_arr = np.array(true_labels)
    valid_terminations = (diagnoses_arr != -1) & (true_arr != -1)
    correct = (diagnoses_arr == true_arr) & valid_terminations
    accuracy = float(correct.sum()) / max(int(valid_terminations.sum()), 1)

    stats = {
        "n_episodes": args.n_episodes,
        "split": args.split,
        "mode": "clean" if env_cfg.exclude_leaky else "full",
        "env_cfg": {
            "lambda_cost": env_cfg.lambda_cost,
            "r_correct": env_cfg.r_correct,
            "r_wrong": env_cfg.r_wrong,
            "r_invalid": env_cfg.r_invalid,
            "max_episode_steps": env_cfg.max_episode_steps,
        },
        "episode_length": {
            "mean": float(np.mean(episode_lengths)),
            "median": float(np.median(episode_lengths)),
            "min": int(np.min(episode_lengths)),
            "max": int(np.max(episode_lengths)),
            "p95": float(np.percentile(episode_lengths, 95)),
        },
        "episode_return": {
            "mean": float(np.mean(episode_returns)),
            "std": float(np.std(episode_returns)),
            "min": float(np.min(episode_returns)),
            "max": float(np.max(episode_returns)),
        },
        "modalities_per_episode_mean": float(np.mean(n_modalities_per_episode)),
        "accuracy_random_policy": accuracy,
        "n_invalid_actions": invalid_action_count,
        "n_truncated_episodes": truncated_count,
        "modality_request_counts": dict(modality_request_counts),
        "predicted_class_distribution": {
            CLASS_LABELS[i]: int((diagnoses_arr == i).sum()) for i in range(len(CLASS_LABELS))
        },
        "true_class_distribution": {
            CLASS_LABELS[i]: int((true_arr == i).sum()) for i in range(len(CLASS_LABELS))
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "random_policy_stats.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    logger.info("Wrote %s", out_json)

    print("\n RANDOM POLICY ENV VALIDATION ")
    print(json.dumps(stats, indent=2))

    #  Sanity assertions 
    assert invalid_action_count == 0, (
        f"A mask-aware policy should never produce an invalid action, but "
        f"got {invalid_action_count}. The env's masking logic is buggy."
    )
    assert truncated_count == 0, (
        f"With proper masking the agent should always terminate by diagnosis, "
        f"but {truncated_count} episodes hit the step cap."
    )
    assert all(1 <= ln <= env_cfg.max_episode_steps for ln in episode_lengths), (
        f"Episode lengths must be in [1, {env_cfg.max_episode_steps}], got "
        f"min={min(episode_lengths)} max={max(episode_lengths)}."
    )
    # On a balanced 3-class problem chance accuracy ≈ 1/3. The cohort is
    # imbalanced (MCI ≈ 52%) so being lenient here.
    assert 0.20 <= accuracy <= 0.50, (
        f"Random policy accuracy {accuracy:.3f} is outside the chance band "
        f"[0.20, 0.50] — env or label extraction may be miswired."
    )

    print("\nAll sanity checks passed:")
    print(f"  - {invalid_action_count} invalid actions across {args.n_episodes} episodes")
    print(f"  - {truncated_count} truncated episodes")
    print(f"  - Episode lengths in [{min(episode_lengths)}, {max(episode_lengths)}]")
    print(f"  - Random-policy accuracy {accuracy:.3f} (chance ≈ 0.33)")


if __name__ == "__main__":
    main()
