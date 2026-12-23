from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd

from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.multi_seed_ppo")

NEW_SEEDS = [43, 44, 45, 46]
BASELINE_SEED = 42
LAMBDA = 1.0
LAMBDA_TAG = f"lambda_{LAMBDA:.3f}".replace(".", "_")  # "lambda_1_000"


def run_subprocess(cmd: list[str]) -> None:
    """Run a Python subprocess and stream its output."""
    logger.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Subprocess failed with exit code {result.returncode}: {cmd}"
        )


def train_and_evaluate_seed(seed: int, root: Path, multiseed_root: Path) -> Path:
    """Train + evaluate MaskablePPO for one seed. Returns path to test_results.json.

    Skips work if test_results.json already exists (lets you resume after
    a partial run).
    """
    seed_output_dir = multiseed_root / f"seed_{seed:02d}"
    run_dir = seed_output_dir / LAMBDA_TAG
    results_path = run_dir / "test_results.json"

    if results_path.exists():
        logger.info("Seed %d already evaluated (found %s), skipping", seed, results_path)
        return results_path

    # Train
    train_cmd = [
        sys.executable, str(root / "scripts" / "10b_train_ppo.py"),
        "--lambda-cost", str(LAMBDA),
        "--seed", str(seed),
        "--output-dir", str(seed_output_dir),
    ]
    run_subprocess(train_cmd)

    # Evaluate
    eval_cmd = [
        sys.executable, str(root / "scripts" / "11b_evaluate_ppo.py"),
        "--run-dir", str(run_dir),
    ]
    run_subprocess(eval_cmd)

    if not results_path.exists():
        raise FileNotFoundError(
            f"Expected {results_path} after eval, but it doesn't exist"
        )
    return results_path


def read_results(path: Path, seed: int) -> dict:
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    m = data["metrics"]
    return {
        "seed":         seed,
        "auc":          m["auc_macro_ovr"]["point"],
        "auc_ci_low":   m["auc_macro_ovr"]["ci_low"],
        "auc_ci_high":  m["auc_macro_ovr"]["ci_high"],
        "cost":         m["mean_cost"]["point"],
        "length":       m["mean_length"]["point"],
        "accuracy":     m["accuracy"]["point"],
        "balanced_acc": m["balanced_accuracy"]["point"],
        "f1_macro":     m["f1_macro"]["point"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--multiseed-dir", type=Path, default=Path("runs/ppo_multiseed"))
    args = parser.parse_args()

    setup_logging()

    multiseed_root = args.root / args.multiseed_dir
    multiseed_root.mkdir(parents=True, exist_ok=True)

    # ---- Train + evaluate all new seeds -------------------------------------
    new_results_paths = []
    for seed in NEW_SEEDS:
        logger.info("=== Seed %d (lambda=%.1f) ===", seed, LAMBDA)
        path = train_and_evaluate_seed(seed, args.root, multiseed_root)
        new_results_paths.append((seed, path))

    # ---- Read all results, including baseline seed=42 ----------------------
    rows = []

    baseline_path = args.root / "runs" / "ppo" / LAMBDA_TAG / "test_results.json"
    if baseline_path.exists():
        rows.append(read_results(baseline_path, BASELINE_SEED))
    else:
        logger.warning("Baseline path %s not found, summary will be %d seeds only",
                       baseline_path, len(NEW_SEEDS))

    for seed, path in new_results_paths:
        rows.append(read_results(path, seed))

    df = pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)

    # ---- Aggregate ----------------------------------------------------------
    metric_cols = ["auc", "cost", "length", "accuracy", "balanced_acc", "f1_macro"]
    agg = pd.DataFrame({
        "metric":   metric_cols,
        "mean":     [df[m].mean()       for m in metric_cols],
        "std":      [df[m].std(ddof=1)  for m in metric_cols],
        "min":      [df[m].min()        for m in metric_cols],
        "max":      [df[m].max()        for m in metric_cols],
        "n_seeds":  [len(df)] * len(metric_cols),
    })

    # ---- Persist ------------------------------------------------------------
    per_seed_csv = multiseed_root / "per_seed_results.csv"
    summary_csv = multiseed_root / "multiseed_summary.csv"
    df.to_csv(per_seed_csv, index=False)
    agg.to_csv(summary_csv, index=False)
    logger.info("Wrote %s and %s", per_seed_csv, summary_csv)

    # ---- Console tables ----------------------------------------------------
    print(f"\n=== MaskablePPO multi-seed (lambda={LAMBDA}) — per-seed results ===")
    print(df.to_string(index=False, float_format="%.4f"))

    print(f"\n=== Aggregate across {len(df)} seeds ===")
    print(agg.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()