from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from tfg_alz.data import load_feature_config
from tfg_alz.env import DiagnosticEnv, EnvConfig, Standardizer
from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.train_bc")


# --------------------------------------------------------------------------
# Behavior Cloning model
# --------------------------------------------------------------------------

class BCPolicy(nn.Module):
    """MLP mapping observation to action logits."""

    def __init__(self, obs_dim: int, n_actions: int = 9, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    @torch.no_grad()
    def act(self, obs: np.ndarray, info: dict) -> int:
        """Pick the highest-logit action that the env mask allows."""
        was_training = self.training
        self.eval()
        try:
            obs_t = torch.from_numpy(obs).float().unsqueeze(0)
            logits = self.forward(obs_t).squeeze(0).cpu().numpy()
        finally:
            if was_training:
                self.train()
        mask = np.asarray(info["action_mask"], dtype=bool)
        logits[~mask] = -np.inf
        return int(np.argmax(logits))


# --------------------------------------------------------------------------
# Evaluation: roll out BC on every patient of an env's cohort
# --------------------------------------------------------------------------

def evaluate_bc(
    model: BCPolicy,
    env: DiagnosticEnv,
    n_patients: int,
    modality_costs: np.ndarray,
) -> dict:
    """Run BC on each patient. Track diagnosis correctness, mean cost, mean
    episode length, and the confusion matrix.
    """
    correct = 0
    total_cost = 0.0
    total_length = 0
    confusion = np.zeros((3, 3), dtype=np.int64)  # rows = true, cols = pred

    for patient_idx in range(n_patients):
        obs, info = env.reset(options={"patient_idx": patient_idx})
        episode_cost = 0.0
        episode_length = 0
        last_action = None
        last_reward = None
        done = False
        while not done:
            action = model.act(obs, info)
            next_obs, reward, terminated, truncated, info = env.step(action)
            if action < 6:
                episode_cost += float(modality_costs[action])
            episode_length += 1
            last_action = action
            last_reward = reward
            obs = next_obs
            done = terminated or truncated

        # Last action is the diagnosis. If reward is positive, it was correct.
        if last_action is not None and last_action >= 6 and last_reward is not None:
            predicted = last_action - 6
            true_label = int(env._true_label)
            confusion[true_label, predicted] += 1
            if last_reward > 0:
                correct += 1

        total_cost += episode_cost
        total_length += episode_length

    return {
        "accuracy":     correct / max(n_patients, 1),
        "mean_cost":    total_cost / max(n_patients, 1),
        "mean_length":  total_length / max(n_patients, 1),
        "confusion":    confusion.tolist(),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demonstrations", type=Path, default=Path("runs/demonstrations/transitions.npz"))
    parser.add_argument("--cohort-config",  type=Path, default=Path("configs/cohort.yaml"))
    parser.add_argument("--env-config",     type=Path, default=Path("configs/env.yaml"))
    parser.add_argument("--root",           type=Path, default=Path("."))
    parser.add_argument("--output-dir",     type=Path, default=Path("runs/bc"))
    parser.add_argument("--exclude-leaky",  action="store_true", default=True)
    parser.add_argument("--epochs",         type=int,   default=30)
    parser.add_argument("--batch-size",     type=int,   default=64)
    parser.add_argument("--lr",             type=float, default=1e-3)
    parser.add_argument("--hidden",         type=int,   default=128)
    parser.add_argument("--seed",           type=int,   default=42)
    args = parser.parse_args()

    setup_logging()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # ---- Load demonstrations ----------------------------------------------
    logger.info("Loading demonstrations from %s", args.demonstrations)
    data = np.load(args.demonstrations, allow_pickle=True)
    obs = data["obs"]              # (N, obs_dim)
    action = data["action"]        # (N,)
    logger.info("Loaded %d transitions, obs shape %s", len(obs), obs.shape)

    # Action distribution sanity check
    uniq, counts = np.unique(action, return_counts=True)
    logger.info("Action distribution in demonstrations:")
    for a, c in zip(uniq, counts):
        kind = f"acquire mod {a}" if a < 6 else f"diagnose class {a - 6}"
        logger.info("  action %d (%s): %d  (%.1f%%)", a, kind, c, 100 * c / len(action))

    # ---- Build dataloader --------------------------------------------------
    X = torch.from_numpy(obs).float()
    y = torch.from_numpy(action).long()
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # ---- Build model -------------------------------------------------------
    obs_dim = int(obs.shape[1])
    model = BCPolicy(obs_dim=obs_dim, n_actions=9, hidden=args.hidden)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    logger.info("Built BCPolicy(obs_dim=%d, hidden=%d), %d parameters",
                obs_dim, args.hidden,
                sum(p.numel() for p in model.parameters()))

    # ---- Build val env -----------------------------------------------------
    cohort_cfg = load_feature_config(args.cohort_config)
    env_cfg    = EnvConfig.from_yaml(args.env_config)

    leaky = set(cohort_cfg.all_leaky_features()) if args.exclude_leaky else set()
    feature_columns: list[str] = list(cohort_cfg.demographics)
    for modality in cohort_cfg.modalities:
        for feat in modality.features:
            if feat not in leaky:
                feature_columns.append(feat)

    splits_dir = args.root / cohort_cfg.paths["splits_dir"]
    train_df = pd.read_csv(splits_dir / f"{cohort_cfg.name}_train.csv")
    val_df   = pd.read_csv(splits_dir / f"{cohort_cfg.name}_val.csv")
    standardizer = Standardizer.fit(train_df, feature_columns)
    val_env = DiagnosticEnv(
        cohort_df=val_df,
        cfg=cohort_cfg,
        standardizer=standardizer,
        env_cfg=env_cfg,
    )
    n_val_patients = len(val_df)
    logger.info("Built val env with %d patients", n_val_patients)

    modality_costs = np.array([m.cost for m in cohort_cfg.modalities], dtype=float)

    # ---- Training loop -----------------------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_acc = -1.0

    for epoch in range(args.epochs):
        # Train
        model.train()
        total_loss = 0.0
        n_correct = 0
        n_total = 0
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(X_batch)
            n_correct += (logits.argmax(dim=1) == y_batch).sum().item()
            n_total += len(X_batch)
        train_loss = total_loss / n_total
        train_acc  = n_correct / n_total

        # Validate
        val_metrics = evaluate_bc(model, val_env, n_val_patients, modality_costs)

        history.append({
            "epoch":        epoch,
            "train_loss":   train_loss,
            "train_acc":    train_acc,
            "val_accuracy": val_metrics["accuracy"],
            "val_mean_cost": val_metrics["mean_cost"],
            "val_mean_length": val_metrics["mean_length"],
        })

        is_best = val_metrics["accuracy"] > best_val_acc
        if is_best:
            best_val_acc = val_metrics["accuracy"]
            torch.save(model.state_dict(), args.output_dir / "bc_model.pt")

        logger.info(
            "epoch %2d | train_loss %.4f train_acc %.3f | "
            "val_acc %.3f mean_cost %.1f mean_len %.2f %s",
            epoch, train_loss, train_acc,
            val_metrics["accuracy"], val_metrics["mean_cost"],
            val_metrics["mean_length"],
            "(best)" if is_best else "",
        )

    # ---- Persist outputs ---------------------------------------------------
    with (args.output_dir / "training_history.json").open("w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    summary = {
        "best_val_accuracy": best_val_acc,
        "epochs":            args.epochs,
        "batch_size":        args.batch_size,
        "lr":                args.lr,
        "hidden":            args.hidden,
        "obs_dim":           obs_dim,
        "n_train_transitions": int(len(obs)),
        "n_val_patients":    n_val_patients,
        "final_val_metrics": val_metrics,
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    print("\n=== BEHAVIOR CLONING — FINAL ===")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    print(f"Final mean episode length:  {val_metrics['mean_length']:.2f}")
    print(f"Final mean episode cost:    {val_metrics['mean_cost']:.1f}")
    print(f"Model saved at:             {args.output_dir / 'bc_model.pt'}")


if __name__ == "__main__":
    main()