from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from pathlib import Path

import pandas as pd
from gymnasium.wrappers import TimeLimit
from stable_baselines3 import DQN

from tfg_alz.data import load_feature_config
from tfg_alz.env import DiagnosticEnv, EnvConfig, Standardizer
from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.train_dqn")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-config", type=Path, default=Path("configs/cohort.yaml"))
    parser.add_argument("--env-config",    type=Path, default=Path("configs/env.yaml"))
    parser.add_argument("--root",          type=Path, default=Path("."))
    parser.add_argument("--output-dir",    type=Path, default=Path("runs/dqn"))
    parser.add_argument("--exclude-leaky", action="store_true", default=True)
    parser.add_argument("--lambda-cost",   type=float, default=1.0,
                        help="Weight of the cost term in the reward function.")
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed",          type=int, default=42)
    args = parser.parse_args()

    setup_logging()

    # ---- Config ----------------------------------------------------------
    cohort_cfg   = load_feature_config(args.cohort_config)
    base_env_cfg = EnvConfig.from_yaml(args.env_config)

    # Override lambda_cost for this run. `dataclasses.replace` works whether
    # EnvConfig is frozen or not.
    env_cfg = dataclasses.replace(base_env_cfg, lambda_cost=args.lambda_cost)
    logger.info("Training DQN with lambda_cost=%g", args.lambda_cost)

    # ---- Feature columns -------------------------------------------------
    leaky = set(cohort_cfg.all_leaky_features()) if args.exclude_leaky else set()
    feature_columns: list[str] = list(cohort_cfg.demographics)
    for modality in cohort_cfg.modalities:
        for feat in modality.features:
            if feat not in leaky:
                feature_columns.append(feat)

    # ---- Data + standardizer ---------------------------------------------
    splits_dir = args.root / cohort_cfg.paths["splits_dir"]
    train_df = pd.read_csv(splits_dir / f"{cohort_cfg.name}_train.csv")
    standardizer = Standardizer.fit(train_df, feature_columns)

    # ---- Build env -------------------------------------------------------
    env = DiagnosticEnv(
        cohort_df=train_df,
        cfg=cohort_cfg,
        standardizer=standardizer,
        env_cfg=env_cfg,
    )
    # Defensive safety net: if an early-training DQN gets stuck picking
    # invalid actions (which don't advance the env's internal step_count
    # per D-12), TimeLimit truncates after 20 total step() calls. Won't
    # affect normal play (max natural episode is 7).
    env = TimeLimit(env, max_episode_steps=20)

    # ---- Output dir ------------------------------------------------------
    lambda_tag = f"lambda_{args.lambda_cost:.3f}".replace(".", "_")
    run_dir = args.output_dir / lambda_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- Build and train DQN ---------------------------------------------
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        buffer_size=10_000,
        learning_starts=500,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.3,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [128, 128]},
        verbose=1,
        seed=args.seed,
    )
    logger.info("DQN model built. Starting training for %d timesteps...",
                args.total_timesteps)

    model.learn(total_timesteps=args.total_timesteps)

    # ---- Save model + metadata -------------------------------------------
    model_path = run_dir / "dqn_model.zip"
    model.save(model_path)
    logger.info("Saved model to %s", model_path)

    metadata = {
        "lambda_cost":     args.lambda_cost,
        "total_timesteps": args.total_timesteps,
        "learning_rate":   args.learning_rate,
        "exclude_leaky":   args.exclude_leaky,
        "n_features":      len(feature_columns),
        "feature_columns": feature_columns,
        "seed":            args.seed,
    }
    with (run_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    logger.info("Wrote metadata to %s", run_dir / "metadata.json")

    print(f"\n=== DQN TRAINED (lambda={args.lambda_cost}) ===")
    print(f"Model:  {model_path}")
    print(f"Next:   python scripts/11_evaluate_dqn.py --run-dir {run_dir}")


if __name__ == "__main__":
    main()