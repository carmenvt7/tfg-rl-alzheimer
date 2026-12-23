from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from tfg_alz.data import load_feature_config
from tfg_alz.env import DiagnosticEnv, EnvConfig, Standardizer
from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.evaluate_bc")


# Re-declared here so this script is self-contained. Must match the
# architecture used in 08_train_bc.py.
class BCPolicy(nn.Module):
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

    def forward(self, obs):
        return self.net(obs)


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def rollout_on_test(
    model: BCPolicy,
    env: DiagnosticEnv,
    test_df: pd.DataFrame,
    modality_costs: np.ndarray,
) -> dict:
    """Run BC on every visit of `test_df`. Returns predictions, probabilities,
    true labels, RIDs, and per-episode (cost, length, modalities acquired).
    """
    model.eval()
    n = len(test_df)

    y_true   = np.zeros(n, dtype=np.int64)
    y_pred   = np.zeros(n, dtype=np.int64)
    y_proba  = np.zeros((n, 3), dtype=np.float64)
    rid_arr  = np.zeros(n, dtype=np.int64)
    cost_arr = np.zeros(n, dtype=np.float64)
    len_arr  = np.zeros(n, dtype=np.int64)
    modalities_used = np.zeros((n, 6), dtype=np.int64)

    for patient_idx in range(n):
        obs, info = env.reset(options={"patient_idx": patient_idx})
        episode_cost = 0.0
        episode_length = 0
        last_logits = None
        last_action = None
        done = False
        while not done:
            obs_t = torch.from_numpy(obs).float().unsqueeze(0)
            with torch.no_grad():
                logits = model(obs_t).squeeze(0).cpu().numpy()
            mask = np.asarray(info["action_mask"], dtype=bool)
            masked = logits.copy()
            masked[~mask] = -np.inf
            action = int(np.argmax(masked))

            if action < 6:
                episode_cost += float(modality_costs[action])
                modalities_used[patient_idx, action] += 1

            last_logits = logits
            last_action = action
            obs, _reward, terminated, truncated, info = env.step(action)
            episode_length += 1
            done = terminated or truncated

        # Last action is the diagnosis (guaranteed by env semantics).
        # Use softmax over the three diagnose logits (no mask needed: per
        # D-11, all three diagnose actions are always allowed).
        class_logits = last_logits[6:9]
        probs = softmax(class_logits)

        y_true[patient_idx]  = int(env._true_label)
        y_pred[patient_idx]  = int(last_action) - 6
        y_proba[patient_idx] = probs
        rid_arr[patient_idx] = int(test_df.iloc[patient_idx]["RID"])
        cost_arr[patient_idx]   = episode_cost
        len_arr[patient_idx]    = episode_length

    return {
        "y_true":           y_true,
        "y_pred":           y_pred,
        "y_proba":          y_proba,
        "rid":              rid_arr,
        "cost":             cost_arr,
        "length":           len_arr,
        "modalities_used":  modalities_used,
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Compute the metric suite. Mirrors what the baselines report."""
    metrics = {}
    metrics["accuracy"]          = accuracy_score(y_true, y_pred)
    metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    metrics["f1_macro"]          = f1_score(y_true, y_pred, average="macro")

    # AUC macro OvR
    try:
        metrics["auc_macro_ovr"] = roc_auc_score(
            y_true, y_proba, multi_class="ovr", average="macro",
        )
    except ValueError:
        # Will fail if a class is missing from y_true; report NaN.
        metrics["auc_macro_ovr"] = float("nan")

    # AUPRC macro (one-vs-rest)
    auprc_per_class = []
    for k in range(3):
        y_true_bin = (y_true == k).astype(int)
        if y_true_bin.sum() == 0:
            continue
        auprc_per_class.append(
            average_precision_score(y_true_bin, y_proba[:, k])
        )
    metrics["auprc_macro"] = float(np.mean(auprc_per_class)) if auprc_per_class else float("nan")

    return metrics


def bootstrap_metrics(
    rollout: dict,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """Subject-level bootstrap. Resample RIDs with replacement, recompute
    metrics, report mean and 95% CI percentiles.
    """
    rng = np.random.default_rng(seed)
    unique_rids = np.unique(rollout["rid"])

    point_estimates = compute_metrics(
        rollout["y_true"], rollout["y_pred"], rollout["y_proba"]
    )

    # Mean cost / length / accuracy resamples
    boot_metric_lists: dict[str, list] = {k: [] for k in point_estimates}
    boot_metric_lists["mean_cost"]   = []
    boot_metric_lists["mean_length"] = []

    for _ in range(n_bootstrap):
        sampled_rids = rng.choice(unique_rids, size=len(unique_rids), replace=True)
        # Build resample index by gathering all rows with these RIDs.
        idx_list = []
        for rid in sampled_rids:
            idx_list.extend(np.where(rollout["rid"] == rid)[0])
        idx = np.array(idx_list, dtype=np.int64)

        if len(idx) == 0:
            continue

        m = compute_metrics(
            rollout["y_true"][idx],
            rollout["y_pred"][idx],
            rollout["y_proba"][idx],
        )
        for k, v in m.items():
            if not np.isnan(v):
                boot_metric_lists[k].append(v)
        boot_metric_lists["mean_cost"].append(float(rollout["cost"][idx].mean()))
        boot_metric_lists["mean_length"].append(float(rollout["length"][idx].mean()))

    summary = {}
    for k, vals in boot_metric_lists.items():
        if k in point_estimates:
            point = point_estimates[k]
        elif k == "mean_cost":
            point = float(rollout["cost"].mean())
        elif k == "mean_length":
            point = float(rollout["length"].mean())
        else:
            point = float("nan")

        arr = np.array(vals, dtype=float)
        if len(arr) == 0:
            summary[k] = {"point": point, "ci_low": float("nan"), "ci_high": float("nan")}
        else:
            summary[k] = {
                "point":   point,
                "mean":    float(arr.mean()),
                "ci_low":  float(np.percentile(arr, 2.5)),
                "ci_high": float(np.percentile(arr, 97.5)),
            }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc-dir",        type=Path, default=Path("runs/bc"))
    parser.add_argument("--cohort-config", type=Path, default=Path("configs/cohort.yaml"))
    parser.add_argument("--env-config",    type=Path, default=Path("configs/env.yaml"))
    parser.add_argument("--root",          type=Path, default=Path("."))
    parser.add_argument("--exclude-leaky", action="store_true", default=True)
    parser.add_argument("--n-bootstrap",   type=int, default=1000)
    parser.add_argument("--seed",          type=int, default=42)
    args = parser.parse_args()

    setup_logging()

    # ---- Load training summary to recover model hyperparameters ----------
    with (args.bc_dir / "summary.json").open(encoding="utf-8") as fh:
        train_summary = json.load(fh)
    obs_dim = int(train_summary["obs_dim"])
    hidden  = int(train_summary["hidden"])

    # ---- Build model and load weights ------------------------------------
    model = BCPolicy(obs_dim=obs_dim, hidden=hidden)
    model.load_state_dict(torch.load(args.bc_dir / "bc_model.pt", map_location="cpu"))
    model.eval()
    logger.info("Loaded BC model with obs_dim=%d, hidden=%d", obs_dim, hidden)

    # ---- Build test env --------------------------------------------------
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
    test_df  = pd.read_csv(splits_dir / f"{cohort_cfg.name}_test.csv")
    standardizer = Standardizer.fit(train_df, feature_columns)
    test_env = DiagnosticEnv(
        cohort_df=test_df,
        cfg=cohort_cfg,
        standardizer=standardizer,
        env_cfg=env_cfg,
    )
    n_test_patients = len(test_df)
    logger.info("Built test env with %d patients", n_test_patients)

    modality_costs = np.array([m.cost for m in cohort_cfg.modalities], dtype=float)

    # ---- Roll BC over test -----------------------------------------------
    logger.info("Rolling out BC on test...")
    rollout = rollout_on_test(model, test_env, test_df, modality_costs)

    # ---- Metrics + bootstrap ---------------------------------------------
    logger.info("Computing metrics + %d bootstrap iterations...", args.n_bootstrap)
    summary = bootstrap_metrics(rollout, n_bootstrap=args.n_bootstrap, seed=args.seed)

    # Modality usage stats
    modality_use = rollout["modalities_used"].sum(axis=0)
    modality_names = [m.name for m in cohort_cfg.modalities]
    modality_usage = {
        name: int(count) for name, count in zip(modality_names, modality_use)
    }

    # ---- Persist ---------------------------------------------------------
    output = {
        "model":             "bc",
        "n_patients":        n_test_patients,
        "n_subjects":        int(np.unique(rollout["rid"]).size),
        "exclude_leaky":     args.exclude_leaky,
        "metrics":           summary,
        "modality_usage":    modality_usage,
        "modality_costs":    {n: float(c) for n, c in zip(modality_names, modality_costs)},
    }

    out_path = args.bc_dir / "test_results.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2)
    logger.info("Wrote %s", out_path)

    # ---- Console table ---------------------------------------------------
    print("\n=== BC EVALUATION ON TEST ===")
    print(f"Patients: {n_test_patients} visits, {output['n_subjects']} unique subjects")
    print(f"\n{'Metric':<22} {'Point':>8} {'95% CI':>22}")
    print("-" * 56)
    for k in ("accuracy", "balanced_accuracy", "f1_macro", "auc_macro_ovr", "auprc_macro", "mean_cost", "mean_length"):
        m = summary[k]
        if np.isnan(m["point"]):
            continue
        print(f"{k:<22} {m['point']:>8.3f} "
              f"[{m['ci_low']:>6.3f}, {m['ci_high']:>6.3f}]")

    print("\nModality usage (number of times acquired across test set):")
    for name, count in modality_usage.items():
        pct = 100.0 * count / n_test_patients
        print(f"  {name:<16} {count:>5}  ({pct:>5.1f}% of patients)")


if __name__ == "__main__":
    main()