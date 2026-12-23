from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from tfg_alz.baselines import build_baseline_specs, fit_predict_baseline
from tfg_alz.data import load_feature_config
from tfg_alz.eval import cluster_bootstrap_metrics
from tfg_alz.utils import setup_logging

logger = logging.getLogger("scripts.run_baselines")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-config", type=Path, default=Path("configs/cohort.yaml"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/baselines"))
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                        help="Multiple seeds for variance estimation across model fits.")
    parser.add_argument("--exclude-leaky", action="store_true",
                        help="Drop CDRSB and FAQ from cognitive features (recommended for "
                             "main analysis — avoids label leakage from clinical ratings).")
    args = parser.parse_args()

    setup_logging()

    cfg = load_feature_config(args.cohort_config)
    splits_dir = args.root / cfg.paths["splits_dir"]
    train_df = pd.read_csv(splits_dir / f"{cfg.name}_train.csv")
    test_df = pd.read_csv(splits_dir / f"{cfg.name}_test.csv")
    logger.info("Loaded train: %d visits | test: %d visits", len(train_df), len(test_df))
    if args.exclude_leaky:
        logger.info("EXCLUDE_LEAKY mode: dropping %s from predictor set",
                    list(cfg.all_leaky_features()))

    specs = build_baseline_specs(cfg, exclude_leaky=args.exclude_leaky)
    logger.info("Will evaluate %d baselines × %d seeds", len(specs), len(args.seeds))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    test_subjects = test_df["RID"].to_numpy()

    for spec in specs:
        logger.info("=" * 60)
        logger.info("Baseline: %s  (cost=%.1f, n_features=%d)",
                    spec.name, spec.cost, len(spec.feature_columns))

        # Average predicted probabilities across seeds (bagging-style ensemble across seeds
        # gives a single calibrated set of probabilities; we still bootstrap CI of metrics).
        proba_per_seed = []
        y_eval = None
        for seed in args.seeds:
            y_eval, proba = fit_predict_baseline(spec, train_df, test_df, seed=seed)
            proba_per_seed.append(proba)
        proba_avg = np.mean(proba_per_seed, axis=0)

        boot = cluster_bootstrap_metrics(
            y_eval, proba_avg, test_subjects,
            n_bootstrap=args.n_bootstrap, seed=42,
        )

        entry = {
            "baseline": spec.name,
            "n_features": len(spec.feature_columns),
            "modalities_used": spec.modalities_used,
            "cost": spec.cost,
            "n_seeds_averaged": len(args.seeds),
            "metrics": boot.to_dict(),
        }
        results.append(entry)

        # Pretty log
        m = boot.to_dict()
        logger.info("  AUC macro: %.3f [%.3f, %.3f]",
                    m["auc_macro"]["point"], m["auc_macro"]["ci_low"], m["auc_macro"]["ci_high"])
        logger.info("  Bal. acc.: %.3f [%.3f, %.3f]",
                    m["balanced_accuracy"]["point"],
                    m["balanced_accuracy"]["ci_low"],
                    m["balanced_accuracy"]["ci_high"])
        logger.info("  F1 macro:  %.3f [%.3f, %.3f]",
                    m["f1_macro"]["point"], m["f1_macro"]["ci_low"], m["f1_macro"]["ci_high"])

    # Save JSON
    out_json = args.output_dir / "results.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    logger.info("Wrote %s", out_json)

    # Save flat CSV for the memoria
    rows = []
    for r in results:
        row = {
            "baseline": r["baseline"],
            "cost": r["cost"],
            "n_features": r["n_features"],
            "modalities": "+".join(r["modalities_used"]) if r["modalities_used"] else "(none)",
        }
        for metric_name, val in r["metrics"].items():
            if isinstance(val, dict):
                row[f"{metric_name}_point"] = val["point"]
                row[f"{metric_name}_ci_low"] = val["ci_low"]
                row[f"{metric_name}_ci_high"] = val["ci_high"]
        rows.append(row)
    out_csv = args.output_dir / "results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    logger.info("Wrote %s", out_csv)

    # Print clean summary table
    print("\n" + "=" * 100)
    print(f"{'Baseline':<35} {'Cost':>6} {'#feats':>7} "
          f"{'AUC macro':>20} {'Bal.Acc':>20} {'F1 macro':>20}")
    print("-" * 100)
    for r in results:
        m = r["metrics"]
        auc = m["auc_macro"]
        bac = m["balanced_accuracy"]
        f1m = m["f1_macro"]
        print(
            f"{r['baseline']:<35} {r['cost']:>6.1f} {r['n_features']:>7} "
            f"{auc['point']:>5.3f} [{auc['ci_low']:.3f},{auc['ci_high']:.3f}]   "
            f"{bac['point']:>5.3f} [{bac['ci_low']:.3f},{bac['ci_high']:.3f}]   "
            f"{f1m['point']:>5.3f} [{f1m['ci_low']:.3f},{f1m['ci_high']:.3f}]"
        )
    print("=" * 100)


if __name__ == "__main__":
    main()
